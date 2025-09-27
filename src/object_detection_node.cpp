#include <memory>
#include <string>
#include <vector>
#include <limits>
#include <chrono>
#include <cmath>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "visualization_msgs/msg/marker_array.hpp"
#include "geometry_msgs/msg/point.hpp"

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/search/kdtree.h>
#include <pcl/common/centroid.h>
#include <pcl/common/common.h>

#include <pcl_conversions/pcl_conversions.h>

#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <tf2_sensor_msgs/tf2_sensor_msgs.hpp>
#include <tf2/exceptions.h>

#include "custom_msgs/msg/detected_surfaces.hpp"
#include "custom_msgs/msg/detected_objects.hpp"

using namespace std::chrono_literals;

static inline double rad2deg(double r){ return r * 180.0 / M_PI; }

class ObjectDetectionNode : public rclcpp::Node
{
public:
  ObjectDetectionNode()
  : Node("object_detection_node"),
    tf_buffer_(this->get_clock()),
    tf_listener_(tf_buffer_)
  {
    // Topics
    input_topic_           = declare_parameter<std::string>("input_topic", "/wrist_rgbd_depth_sensor/points");
    surface_markers_topic_ = declare_parameter<std::string>("surface_markers_topic", "bench_markers");
    surface_detected_topic_= declare_parameter<std::string>("surface_detected_topic", "surface_detected");
    object_markers_topic_  = declare_parameter<std::string>("object_markers_topic", "object_markers");
    object_detected_topic_ = declare_parameter<std::string>("object_detected_topic", "object_detected");

    // Frames
    target_frame_          = declare_parameter<std::string>("target_frame", "base_link");

    // Downsample (optional)
    use_voxel_             = declare_parameter<bool>("voxel.enable", true);
    voxel_leaf_            = declare_parameter<double>("voxel.leaf", 0.01); // 1cm

    // Plane window (for prefiltering points before RANSAC) in target_frame
    plane_max_x_           = declare_parameter<double>("plane.max_x_dist", 0.8);
    plane_min_z_           = declare_parameter<double>("plane.min_height", -0.8);
    plane_max_z_           = declare_parameter<double>("plane.max_height",  0.2);

    // Object band **relative to plane** (signed distance in meters)
    obj_max_x_             = declare_parameter<double>("objects.max_x_dist", 0.8);
    obj_min_h_             = declare_parameter<double>("objects.min_height", 0.00); // >= plane
    obj_max_h_             = declare_parameter<double>("objects.max_height", 1.00); // <= 1m above plane

    // Segmentation & clustering
    plane_dist_thresh_     = declare_parameter<double>("seg.plane_distance_threshold", 0.01);
    plane_ang_tol_deg_     = declare_parameter<double>("seg.plane_angle_tolerance_deg", 8.0); // how much tilt allowed from +Z
    cluster_tol_           = declare_parameter<double>("cluster.tolerance", 0.02);
    cluster_min_           = declare_parameter<int>("cluster.min_size", 1000);
    cluster_max_           = declare_parameter<int>("cluster.max_size", 500000);

    RCLCPP_INFO(get_logger(), "Subscribing: %s", input_topic_.c_str());
    RCLCPP_INFO(get_logger(), "Target TF frame: %s", target_frame_.c_str());

    auto qos = rclcpp::SensorDataQoS();
    sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      input_topic_, qos,
      std::bind(&ObjectDetectionNode::callback, this, std::placeholders::_1));

    surface_markers_pub_  = create_publisher<visualization_msgs::msg::MarkerArray>(surface_markers_topic_, 10);
    surface_detected_pub_ = create_publisher<custom_msgs::msg::DetectedSurfaces>(surface_detected_topic_, 10);
    object_markers_pub_   = create_publisher<visualization_msgs::msg::MarkerArray>(object_markers_topic_, 10);
    object_detected_pub_  = create_publisher<custom_msgs::msg::DetectedObjects>(object_detected_topic_, 10);
  }

private:
  // === Core callback ===
  void callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
  {
    try {
      // 1) Transform cloud to target_frame_ (e.g., base_link)
      const auto tf = tf_buffer_.lookupTransform(target_frame_, msg->header.frame_id, tf2::TimePointZero, 500ms);

      sensor_msgs::msg::PointCloud2 cloud_base_msg;
      tf2::doTransform(*msg, cloud_base_msg, tf);

      // 2) Convert to PCL XYZ
      pcl::PCLPointCloud2 pcl_pc2;
      pcl_conversions::toPCL(cloud_base_msg, pcl_pc2);
      pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
      pcl::fromPCLPointCloud2(pcl_pc2, *cloud);

      if (cloud->empty()) {
        RCLCPP_WARN(get_logger(), "Empty cloud after TF transform.");
        return;
      }

      // Optional downsample
        // Optional downsample (operate directly on PointCloud<PointXYZ>)
        if (use_voxel_) {
        pcl::VoxelGrid<pcl::PointXYZ> vg;
        vg.setLeafSize(voxel_leaf_, voxel_leaf_, voxel_leaf_);
        vg.setInputCloud(cloud);
        pcl::PointCloud<pcl::PointXYZ>::Ptr ds(new pcl::PointCloud<pcl::PointXYZ>());
        vg.filter(*ds);
        cloud = ds;
        }


      // 3) Prefilter a band where a horizontal plane could exist
      auto plane_roi = filterBoxXZ(cloud, plane_max_x_, plane_min_z_, plane_max_z_);

      // 4) Plane segmentation (force near-horizontal in target frame)
      pcl::PointCloud<pcl::PointXYZ>::Ptr plane_inliers_cloud(new pcl::PointCloud<pcl::PointXYZ>());
      std::vector<int> plane_inliers;
      Eigen::Vector4f plane_coeffs; // ax + by + cz + d = 0
      if (!segmentHorizontalPlane(plane_roi, plane_dist_thresh_, plane_ang_tol_deg_, plane_inliers_cloud, plane_inliers, plane_coeffs)) {
        RCLCPP_WARN(get_logger(), "No horizontal plane found.");
        return;
      }

      // Debug: plane stats
      const Eigen::Vector3f n(plane_coeffs[0], plane_coeffs[1], plane_coeffs[2]);
      const double n_norm = std::max(1e-9f, n.norm());
      const Eigen::Vector3f n_unit = n / n_norm;
      const double tilt_deg = rad2deg(std::acos(std::min(1.0f, std::max(-1.0f, n_unit.dot(Eigen::Vector3f::UnitZ())))));
      const double z_at_origin = (-plane_coeffs[3]) / std::max(1e-9f, plane_coeffs[2]); // for a≈b≈0
      RCLCPP_INFO(get_logger(), "Plane inliers: %zu", plane_inliers.size());
      RCLCPP_INFO(get_logger(), "Plane coeffs: [%.3f, %.3f, %.3f, %.3f]  | tilt=%.2f deg  | z@origin=%.3f m",
                  double(plane_coeffs[0]), double(plane_coeffs[1]), double(plane_coeffs[2]), double(plane_coeffs[3]),
                  tilt_deg, z_at_origin);

      // 5) "Bench surfaces": cluster the plane inliers to get contiguous patches
      std::vector<std::vector<int>> bench_indices;
      extractClusters(plane_inliers_cloud, cluster_tol_, cluster_min_, cluster_max_, bench_indices);

      std::vector<Eigen::Vector3f> bench_centroids, bench_dims;
      clustersStats(plane_inliers_cloud, bench_indices, bench_centroids, bench_dims);
      pubSurfaceMarkersAndMsgs(bench_centroids, bench_dims);

      // 6) Objects: select points by signed **height above plane** + max_x gate, then cluster
      auto objects_band = cropByPlaneBand(cloud, plane_coeffs, obj_min_h_, obj_max_h_, obj_max_x_);

      std::vector<std::vector<int>> obj_indices;
      extractClusters(objects_band, cluster_tol_, cluster_min_, cluster_max_, obj_indices);

      std::vector<Eigen::Vector3f> obj_centroids, obj_dims;
      clustersStats(objects_band, obj_indices, obj_centroids, obj_dims);
      pubObjectMarkersAndMsgs(obj_centroids, obj_dims);

    } catch (const tf2::TransformException &ex) {
      RCLCPP_ERROR(get_logger(), "TF lookup failed: %s", ex.what());
    } catch (const std::exception &e) {
      RCLCPP_ERROR(get_logger(), "Error in callback: %s", e.what());
    }
  }

  // === Geometry helpers ===
  static inline float signedDistanceToPlane(const Eigen::Vector4f &plane, const pcl::PointXYZ &p)
  {
    // plane: ax + by + cz + d = 0
    const float a = plane[0], b = plane[1], c = plane[2], d = plane[3];
    const float num = a*p.x + b*p.y + c*p.z + d;
    const float den = std::sqrt(std::max(1e-12f, a*a + b*b + c*c));
    return num / den; // signed
  }

  // Pre-filter by X and Z range
  pcl::PointCloud<pcl::PointXYZ>::Ptr filterBoxXZ(
      const pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud,
      double max_x, double min_z, double max_z)
  {
    auto out(new pcl::PointCloud<pcl::PointXYZ>());
    out->reserve(cloud->size());
    for (const auto &p : cloud->points) {
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
      if (p.x <= max_x && p.z >= min_z && p.z <= max_z) {
        out->points.push_back(p);
      }
    }
    out->width = static_cast<uint32_t>(out->points.size());
    out->height = 1;
    out->is_dense = false;
    return pcl::PointCloud<pcl::PointXYZ>::Ptr(out);
  }

  // Crop points by a height band above the plane + max_x gate
  pcl::PointCloud<pcl::PointXYZ>::Ptr cropByPlaneBand(
      const pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud,
      const Eigen::Vector4f &plane,
      double h_min, double h_max,
      double x_max)
  {
    auto out(new pcl::PointCloud<pcl::PointXYZ>());
    out->reserve(cloud->size());
    for (const auto &p : cloud->points) {
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
      if (p.x > x_max) continue;
      const float h = signedDistanceToPlane(plane, p);
      if (h >= h_min && h <= h_max) out->points.push_back(p);
    }
    out->width = static_cast<uint32_t>(out->points.size());
    out->height = 1;
    out->is_dense = false;
    return pcl::PointCloud<pcl::PointXYZ>::Ptr(out);
  }

  // Plane segmentation: force near-perpendicular to Z axis (horizontal plane)
  bool segmentHorizontalPlane(
      const pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud,
      double distance_threshold,
      double eps_angle_deg,
      pcl::PointCloud<pcl::PointXYZ>::Ptr &plane_cloud_out,
      std::vector<int> &inliers_out,
      Eigen::Vector4f &coeffs_out)
  {
    plane_cloud_out->clear();
    inliers_out.clear();
    coeffs_out = Eigen::Vector4f::Zero();

    if (!cloud || cloud->empty()) return false;

    pcl::SACSegmentation<pcl::PointXYZ> seg;
    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_PERPENDICULAR_PLANE); // <-- constrain to axis
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setDistanceThreshold(distance_threshold);
    seg.setAxis(Eigen::Vector3f::UnitZ());               // <-- perpendicular to Z
    seg.setEpsAngle(float(eps_angle_deg * M_PI / 180.0)); // allowable tilt

    seg.setInputCloud(cloud);

    pcl::PointIndices::Ptr inliers(new pcl::PointIndices());
    pcl::ModelCoefficients::Ptr coeffs(new pcl::ModelCoefficients());
    seg.segment(*inliers, *coeffs);

    if (inliers->indices.empty() || coeffs->values.size() < 4) return false;

    // Extract inlier plane cloud
    pcl::ExtractIndices<pcl::PointXYZ> ex;
    ex.setInputCloud(cloud);
    ex.setIndices(inliers);
    ex.setNegative(false);
    ex.filter(*plane_cloud_out);

    inliers_out = inliers->indices;
    coeffs_out = Eigen::Vector4f(coeffs->values[0], coeffs->values[1], coeffs->values[2], coeffs->values[3]);

    return true;
  }

  void extractClusters(
      const pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud,
      double tolerance,
      int min_cluster,
      int max_cluster,
      std::vector<std::vector<int>> &cluster_indices_out)
  {
    cluster_indices_out.clear();
    if (!cloud || cloud->empty()) return;

    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>());
    tree->setInputCloud(cloud);

    std::vector<pcl::PointIndices> cluster_indices;
    pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
    ec.setClusterTolerance(tolerance);
    ec.setMinClusterSize(min_cluster);
    ec.setMaxClusterSize(max_cluster);
    ec.setSearchMethod(tree);
    ec.setInputCloud(cloud);
    ec.extract(cluster_indices);

    cluster_indices_out.reserve(cluster_indices.size());
    for (const auto &ci : cluster_indices) cluster_indices_out.push_back(ci.indices);
  }

  void clustersStats(
      const pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud,
      const std::vector<std::vector<int>> &clusters,
      std::vector<Eigen::Vector3f> &centroids_out,
      std::vector<Eigen::Vector3f> &dims_out)
  {
    centroids_out.clear();
    dims_out.clear();
    centroids_out.reserve(clusters.size());
    dims_out.reserve(clusters.size());

    for (size_t k = 0; k < clusters.size(); ++k) {
      const auto &idxs = clusters[k];
      if (idxs.empty()) continue;

      Eigen::Vector4f c4;
      pcl::compute3DCentroid(*cloud, idxs, c4);
      Eigen::Vector3f c(c4[0], c4[1], c4[2]);

      Eigen::Vector4f min_v, max_v;
      pcl::getMinMax3D(*cloud, idxs, min_v, max_v);
      Eigen::Vector3f dims(max_v[0] - min_v[0],
                           max_v[1] - min_v[1],
                           max_v[2] - min_v[2]);

      centroids_out.push_back(c);
      dims_out.push_back(dims);

      RCLCPP_INFO(get_logger(),
        "Cluster %zu: N=%zu, centroid=[%.3f %.3f %.3f], dims=[%.3f %.3f %.3f]",
        k+1, idxs.size(), c.x(), c.y(), c.z(), dims.x(), dims.y(), dims.z());
    }
  }

  void pubSurfaceMarkersAndMsgs(
      const std::vector<Eigen::Vector3f> &centroids,
      const std::vector<Eigen::Vector3f> &dims)
  {
    visualization_msgs::msg::MarkerArray arr;
    const double surface_thickness = 0.05;

    for (size_t i = 0; i < centroids.size() && i < dims.size(); ++i) {
      const auto &c = centroids[i];
      const auto &d = dims[i];

      visualization_msgs::msg::Marker mk;
      mk.header.frame_id = target_frame_;
      mk.header.stamp = now();
      mk.ns = "bench_surface";
      mk.id = static_cast<int>(i);
      mk.type = visualization_msgs::msg::Marker::CUBE;
      mk.action = visualization_msgs::msg::Marker::ADD;

      mk.pose.position.x = c.x();
      mk.pose.position.y = c.y();
      mk.pose.position.z = c.z() - surface_thickness * 0.5;
      mk.pose.orientation.w = 1.0;

      mk.scale.x = d.x();
      mk.scale.y = d.y();
      mk.scale.z = surface_thickness;

      mk.color.r = 0.0f;
      mk.color.g = 1.0f;
      mk.color.b = 0.0f;
      mk.color.a = 0.5f;

      arr.markers.push_back(mk);

      custom_msgs::msg::DetectedSurfaces s;
      s.surface_id = static_cast<int32_t>(i);
      s.position.x = c.x();
      s.position.y = c.y();
      s.position.z = c.z();
      s.height = d.x();
      s.width  = d.y();
      surface_detected_pub_->publish(s);
    }

    if (!arr.markers.empty())
      RCLCPP_INFO(get_logger(), "Published %zu bench plane markers", arr.markers.size());
    else
      RCLCPP_WARN(get_logger(), "No bench plane markers to publish");

    surface_markers_pub_->publish(arr);
  }

  void pubObjectMarkersAndMsgs(
      const std::vector<Eigen::Vector3f> &centroids,
      const std::vector<Eigen::Vector3f> &dims)
  {
    visualization_msgs::msg::MarkerArray arr;
    const double offset_x = 0.05;

    for (size_t i = 0; i < centroids.size() && i < dims.size(); ++i) {
      const auto &c = centroids[i];
      const auto &d = dims[i];

      visualization_msgs::msg::Marker mk;
      mk.header.frame_id = target_frame_;
      mk.header.stamp = now();
      mk.ns = "objects_on_surface";
      mk.id = static_cast<int>(i);
      mk.type = visualization_msgs::msg::Marker::CUBE;
      mk.action = visualization_msgs::msg::Marker::ADD;

      mk.pose.position.x = c.x() + offset_x;
      mk.pose.position.y = c.y();
      mk.pose.position.z = c.z();
      mk.pose.orientation.w = 1.0;

      mk.scale.x = d.x();
      mk.scale.y = d.y();
      mk.scale.z = d.z();

      mk.color.r = 1.0f;
      mk.color.g = 0.0f;
      mk.color.b = 0.0f;
      mk.color.a = 0.5f;

      arr.markers.push_back(mk);

      custom_msgs::msg::DetectedObjects o;
      o.object_id = static_cast<int32_t>(i);
      o.position.x = c.x();
      o.position.y = c.y();
      o.position.z = c.z();
      o.height    = d.x();
      o.width     = d.y();
      o.thickness = d.z();
      object_detected_pub_->publish(o);
    }

    if (!arr.markers.empty())
      RCLCPP_INFO(get_logger(), "Published %zu objects-on-surface markers", arr.markers.size());
    else
      RCLCPP_WARN(get_logger(), "No objects-on-surface markers to publish");

    object_markers_pub_->publish(arr);
  }

private:
  // pubs / subs
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr surface_markers_pub_;
  rclcpp::Publisher<custom_msgs::msg::DetectedSurfaces>::SharedPtr surface_detected_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr object_markers_pub_;
  rclcpp::Publisher<custom_msgs::msg::DetectedObjects>::SharedPtr object_detected_pub_;

  // TF
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  // params
  std::string input_topic_;
  std::string surface_markers_topic_, surface_detected_topic_;
  std::string object_markers_topic_, object_detected_topic_;
  std::string target_frame_;

  bool   use_voxel_;
  double voxel_leaf_;

  double plane_max_x_, plane_min_z_, plane_max_z_;
  double obj_max_x_, obj_min_h_, obj_max_h_;
  double plane_dist_thresh_;
  double plane_ang_tol_deg_;
  double cluster_tol_;
  int    cluster_min_;
  int    cluster_max_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ObjectDetectionNode>());
  rclcpp::shutdown();
  return 0;
}
