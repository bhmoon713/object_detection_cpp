#ifndef OBJECT_DETECTION_CPP__OBJECT_DETECTION_NODE_HPP_
#define OBJECT_DETECTION_CPP__OBJECT_DETECTION_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/create_timer_ros.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2_sensor_msgs/tf2_sensor_msgs.hpp>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl_conversions/pcl_conversions.h>
#include <custom_msgs/msg/detected_surfaces.hpp>
#include <custom_msgs/msg/detected_objects.hpp>

#include <memory>
#include <vector>
#include <string>

namespace object_detection_cpp
{

class ObjectDetectionNode : public rclcpp::Node
{
public:
  ObjectDetectionNode();

private:
  void pointcloud_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
  bool transform_pointcloud_to_base(const sensor_msgs::msg::PointCloud2 &input,
                                    pcl::PointCloud<pcl::PointXYZ>::Ptr &output);
  pcl::PointCloud<pcl::PointXYZ>::Ptr filter_cloud(const pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud,
                                                   float max_x, float min_z, float max_z);
  std::tuple<pcl::PointIndices::Ptr, pcl::ModelCoefficients::Ptr, pcl::PointCloud<pcl::PointXYZ>::Ptr>
  extract_plane(const pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud);
  void extract_clusters(const pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud,
                        std::string cluster_type);

  void publish_surface_markers();
  void publish_object_markers();
  void publish_surface_msgs();
  void publish_object_msgs();

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr pc_sub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr surface_pub_;
  rclcpp::Publisher<custom_msgs::msg::DetectedSurfaces>::SharedPtr surface_msg_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr object_pub_;
  rclcpp::Publisher<custom_msgs::msg::DetectedObjects>::SharedPtr object_msg_pub_;

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  std::vector<geometry_msgs::msg::Point> surface_centroids_;
  std::vector<geometry_msgs::msg::Point> object_centroids_;
  std::vector<std::array<float, 3>> surface_dimensions_;
  std::vector<std::array<float, 3>> object_dimensions_;
};

}  // namespace object_detection_cpp

#endif  // OBJECT_DETECTION_CPP__OBJECT_DETECTION_NODE_HPP_