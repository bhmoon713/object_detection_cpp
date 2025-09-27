#include <memory>
#include <string>
#include <vector>
#include <limits>
#include <chrono>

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

class ObjectDetectionNode : public rclcpp::Node
{
public:
  ObjectDetectionNode()
  : Node("object_detection_node"),
    tf_buffer_(this->get_clock()),
    tf_listener_(tf_buffer_)
  {
    // Parameters (defaults mirror your Python thresholds)
    input_topic_ = declare_parameter<std::string>("input_topic", "/wrist_rgbd_depth_sensor/points");
    surface_markers_topic_ = declare_parameter<std::string>("surface_markers_topic", "bench_markers");
    surface_detected_topic_ = declare_parameter<std::string>("surface_detected_topic", "surface_detected");
    object_markers_topic_ = declare_parameter<std::string>("object_markers_topic", "object_markers");
    object_detected_topic_ = declare_parameter<std::string>("object_detected_topic", "object_detected");

    target_frame_ = declare_parameter<std::string>("target_frame", "base_link");

    // Plane filter window
    plane_max_x_ = declare_parameter<double>("plane.max_x_dist", 0.8);
    plane_min_z_ = declare_parameter<double>("plane.min_height", -0.3);
    plane_max_z_ = declare_parameter<double>("plane.max_height", 0.0);

    // Objects filter window
    obj_max_x_ = declare_parameter<double>("objects.max_x_dist", 0.8);
    obj_min_z_ = declare_parameter<double>("objects.min_height", 0.0);
    obj_max_z_ = declare_parameter<double>("objects.max_height", 1.0);

    // Segmentation & clustering params
    plane_dist_thresh_ = declare_parameter<double>("seg.plane_distance_threshold", 0.01);
    cluster_tol_ = declare_parameter<double>("cluster.tolerance", 0.02);
    cluster_min_ = declare_parameter<int>("cluster.min_size", 1000);
    cluster_max_ = declare_parameter<int>("cluster.max_size", 500000);

    RCLCPP_INFO(get_logger(), "Subscribing: %s", input_topic_.c_str());
    RCLCPP_INFO(get_logger(), "Publishing : %s, %s, %s, %s",
                surface_markers_topic_.c_str(),
                surface_detected_topic_.c_str(),
                object_markers_topic_.c_str(),
                object_detected_topic_.c_str());
    RCLCPP_INFO(get_logger(), "Target TF frame: %s", target_frame_.c_str());

    auto qos = rclcpp::SensorDataQoS();
    sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      input_topic_, qos,
      std::bind(&ObjectDetectionNode::callback, this, std::placeholders::_1));

    surface_markers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(surface_markers_topic_, 10);
    surface_detected_pub_ = create_publisher<custom_msgs::msg::DetectedSurfaces>(surface_detected_topic_, 10);
    object_markers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(object_markers_topic_, 10);
    object_detected_pub_ = create_publisher<custom_msgs::msg::DetectedObjects>(object_detected_topic_, 10);
  }

private:
  // === Core callback ===
  void callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
  {
    try {
      // 1) Transform cloud to target_frame_ (base_link)
      geometry_msgs::msg::TransformStamped tf;
      tf = tf_buffer_.lookupTransform(
        target_frame_,
        msg->header.frame_id,
        tf2::TimePointZero,
        1s);

      sensor_msgs::msg::PointCloud2 cloud_base;
      tf2::doTransform(*msg, cloud_base, tf);

      // 2) Convert to PCL (XYZ)
      pcl::PCLPointCloud2 pcl_pc2;
      pcl_conversions::toPCL(cloud_base, pcl_pc2);
      pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_xyz(new pcl::PointCloud<pcl::PointXYZ>());
      pcl::fromPCLPointCloud2(pcl_pc2, *cloud_xyz);

      if (cloud_xyz->empty()) {
        RCLCPP_WARN(get_logger(), "Input cloud is empty after TF transform.");
        return;
      }

      // 3) Filter for plane vs objects
      auto plane_cloud = filterCloud(cloud_xyz, plane_max_x_, plane_min_z_, plane_max_z_);
      auto object_cloud = filterCloud(cloud_xyz, obj_max_x_, obj_min_z_, obj_max_z_);

      // 4) Plane segmentation on plane_cloud
      pcl::PointCloud<pcl::PointXYZ>::Ptr inlier_plane(new pcl::PointCloud<pcl::PointXYZ>());
      std::vector<int> plane_inliers;
      Eigen::VectorXf plane_coeffs;
      segmentPlane(plane_cloud, plane_dist_thresh_, inlier_plane, plane_inliers, plane_coeffs);

      RCLCPP_INFO(get_logger(), "Plane inliers: %zu", plane_inliers.size());
      if (plane_coeffs.size() == 4) {
        RCLCPP_INFO(get_logger(), "Plane coeffs: [%.3f, %.3f, %.3f, %.3f]",
                    plane_coeffs[0], plane_coeffs[1], plane_coeffs[2], plane_coeffs[3]);
      }

      // 5) Clustering: bench surfaces from plane inliers; objects from object_cloud
      std::vector<std::vector<int>> bench_indices;
      extractClusters(inlier_plane, cluster_tol_, cluster_min_, cluster_max_, bench_indices);

      std::vector<std::vector<int>> object_indices;
      extractClusters(object_cloud, cluster_tol_, cluster_min_, cluster_max_, object_indices);

      // 6) Compute centroids & dimensions
      std::vector<Eigen::Vector3f> bench_centroids, bench_dims;
      clustersStats(inlier_plane, bench_indices, bench_centroids, bench_dims);

      std::vector<Eigen::Vector3f> object_centroids, object_dims;
      clustersStats(object_cloud, object_indices, object_centroids, object_dims);

      // 7) Publish markers & custom messages
      pubSurfaceMarkersAndMsgs(bench_centroids, bench_dims);
      pubObjectMarkersAndMsgs(object_centroids, object_dims);

    } catch (const tf2::TransformException &ex) {
      RCLCPP_ERROR(get_logger(), "TF lookup failed: %s", ex.what());
    } catch (const std::exception &e) {
      RCLCPP_ERROR(get_logger(), "Error in callback: %s", e.what());
    }
  }

  // === Helpers ===
  pcl::PointCloud<pcl::PointXYZ>::Ptr filterCloud(
      const pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud,
      double max_x, double min_z, double max_z)
  {
    auto out(new pcl::PointCloud<pcl::PointXYZ>());
    out->reserve(cloud->size());
    for (const auto &p : cloud->points) {
      if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
        if (p.x <= max_x && p.z >= min_z && p.z <= max_z) {
          out->points.push_back(p);
        }
      }
    }
    out->width = static_cast<uint32_t>(out->points.size());
    out->height = 1;
    out->is_dense = false;
    return pcl::PointCloud<pcl::PointXYZ>::Ptr(out);
  }

  void segmentPlane(
      const pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud,
      double distance_threshold,
      pcl::PointCloud<pcl::PointXYZ>::Ptr &plane_cloud_out,
      std::vector<int> &inliers_out,
      Eigen::VectorXf &coeffs_out)
  {
    plane_cloud_out->clear();
    inliers_out.clear();
    coeffs_out.resize(0);

    if (!cloud || cloud->empty()) {
      return;
    }

    pcl::SACSegmentation<pcl::PointXYZ> seg;
    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_PLANE);
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setDistanceThreshold(distance_threshold);
    seg.setInputCloud(cloud);

    pcl::PointIndices::Ptr inliers(new pcl::PointIndices());
    pcl::ModelCoefficients::Ptr coeffs(new pcl::ModelCoefficients());
    seg.segment(*inliers, *coeffs);

    if (inliers->indices.empty()) {
      return;
    }

    // Extract inlier plane cloud
    pcl::ExtractIndices<pcl::PointXYZ> ex;
    ex.setInputCloud(cloud);
    ex.setIndices(inliers);
    ex.setNegative(false);
    ex.filter(*plane_cloud_out);

    inliers_out = inliers->indices;
    coeffs_out.resize(coeffs->values.size());
    for (size_t i = 0; i < coeffs->values.size(); ++i) coeffs_out[i] = coeffs->values[i];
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
    for (const auto &ci : cluster_indices) {
      cluster_indices_out.push_back(ci.indices);
    }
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

        // centroid
        Eigen::Vector4f c4;
        pcl::compute3DCentroid(*cloud, idxs, c4);
        Eigen::Vector3f c(c4[0], c4[1], c4[2]);

        // min/max with indices -> MUST use Eigen::Vector4f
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

      // custom_msgs/DetectedSurfaces
      custom_msgs::msg::DetectedSurfaces s;
      s.surface_id = static_cast<int32_t>(i);
      s.position.x = c.x();
      s.position.y = c.y();
      s.position.z = c.z();
      s.height = d.x();  // match Python: height <- dimension[0]
      s.width  = d.y();  // match Python: width  <- dimension[1]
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

      // custom_msgs/DetectedObjects
      custom_msgs::msg::DetectedObjects o;
      o.object_id = static_cast<int32_t>(i);
      o.position.x = c.x();
      o.position.y = c.y();
      o.position.z = c.z();
      o.height    = d.x();  // match Python mapping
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

  // params & settings
  std::string input_topic_;
  std::string surface_markers_topic_, surface_detected_topic_;
  std::string object_markers_topic_, object_detected_topic_;
  std::string target_frame_;

  double plane_max_x_, plane_min_z_, plane_max_z_;
  double obj_max_x_, obj_min_z_, obj_max_z_;
  double plane_dist_thresh_;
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
