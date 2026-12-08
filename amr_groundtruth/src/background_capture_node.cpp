#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl_conversions/pcl_conversions.h>

#include <string>
#include <vector>
#include <cmath>
#include <limits>

class BackgroundCaptureNode : public rclcpp::Node
{
public:
  BackgroundCaptureNode()
  : Node("background_capture_node")
  {
    topic_ = declare_parameter<std::string>(
      "pointcloud_topic", "/livox/lidar");

    output_file_ = declare_parameter<std::string>(
      "output_file", "~/amr_ws/background.pcd");

    if (output_file_.rfind("~/", 0) == 0) {
      const char * home = std::getenv("HOME");
      if (home == nullptr) {
        throw std::runtime_error("HOME environment variable is not set");
      }
      output_file_ = std::string(home) + output_file_.substr(1);
    }

    required_scans_ = declare_parameter<int>(
      "scan_count", 50);

    voxel_size_ = declare_parameter<double>("voxel_size", 0.03);
    min_range_ = declare_parameter<double>("min_range", 0.1);

    if (required_scans_ < 1) {
      throw std::runtime_error("scan_count must be greater than zero");
    }

    subscription_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      topic_,
      rclcpp::SensorDataQoS(),
      std::bind(
        &BackgroundCaptureNode::pointcloudCallback,
        this,
        std::placeholders::_1));

    RCLCPP_INFO(
      get_logger(),
      "Waiting for %d scans on %s",
      required_scans_,
      topic_.c_str());
  }

private:
  // The Livox scan pattern is non-repetitive: point i is a different ray in
  // every frame, so scans are merged spatially instead of averaged by index.
  void pointcloudCallback(
    const sensor_msgs::msg::PointCloud2::SharedPtr msg)
  {
    if (saved_) {
      return;
    }

    pcl::PointCloud<pcl::PointXYZI> cloud;
    pcl::fromROSMsg(*msg, cloud);

    if (cloud.empty()) {
      RCLCPP_WARN(get_logger(), "Received an empty point cloud");
      return;
    }

    if (scan_count_ == 0) {
      frame_id_ = msg->header.frame_id;
    } else if (msg->header.frame_id != frame_id_) {
      RCLCPP_WARN(get_logger(), "Frame changed. Ignoring scan.");
      return;
    }

    for (const auto & point : cloud.points) {
      if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
          !std::isfinite(point.z))
      {
        continue;
      }
      if (std::sqrt(point.x * point.x + point.y * point.y + point.z * point.z) <
          min_range_)
      {
        continue;  // invalid / no-return points
      }
      merged_.push_back(point);
    }

    scan_count_++;

    RCLCPP_INFO(
      get_logger(), "Captured scan %d/%d (%zu points)",
      scan_count_, required_scans_, merged_.size());

    if (scan_count_ >= required_scans_) {
      saveBackground();
    }
  }

  void saveBackground()
  {
    pcl::PointCloud<pcl::PointXYZI>::Ptr merged(
      new pcl::PointCloud<pcl::PointXYZI>(merged_));
    pcl::PointCloud<pcl::PointXYZI> background;

    pcl::VoxelGrid<pcl::PointXYZI> grid;
    grid.setInputCloud(merged);
    grid.setLeafSize(voxel_size_, voxel_size_, voxel_size_);
    grid.filter(background);

    const int result = pcl::io::savePCDFileBinary(output_file_, background);

    if (result == 0) {
      saved_ = true;
      RCLCPP_INFO(
        get_logger(),
        "Background saved: %s | Frame: %s | Points: %zu (from %zu) | Scans: %d",
        output_file_.c_str(), frame_id_.c_str(), background.size(),
        merged_.size(), scan_count_);
    } else {
      RCLCPP_ERROR(get_logger(), "Failed to save background point cloud");
    }
  }

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr
    subscription_;

  std::string topic_;
  std::string output_file_;
  std::string frame_id_;

  int required_scans_;
  int scan_count_ = 0;

  bool saved_ = false;
  double voxel_size_ = 0.03;
  double min_range_ = 0.1;
  pcl::PointCloud<pcl::PointXYZI> merged_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  auto node = std::make_shared<BackgroundCaptureNode>();

  rclcpp::spin(node);

  rclcpp::shutdown();

  return 0;
}