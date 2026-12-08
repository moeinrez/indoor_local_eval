#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl_conversions/pcl_conversions.h>

#include <pcl/kdtree/kdtree_flann.h>

#include <cmath>
#include <deque>
#include <vector>
#include <memory>
#include <string>

class BackgroundSubtractionNode : public rclcpp::Node
{
public:
  BackgroundSubtractionNode()
  : Node("background_subtraction_node")
  {
    input_topic_ = declare_parameter<std::string>(
      "input_topic", "/gz_lidar/points");

    output_topic_ = declare_parameter<std::string>(
      "output_topic", "/gz_lidar/obstacles");

    background_file_ = declare_parameter<std::string>(
      "background_file", "~/amr_ws/background.pcd");

    distance_threshold_ = declare_parameter<double>(
      "distance_threshold", 0.10);

    min_range_ = declare_parameter<double>("min_range", 0.1);
    accumulate_frames_ = declare_parameter<int>("accumulate_frames", 3);

    if (accumulate_frames_ < 1) {
      throw std::runtime_error("accumulate_frames must be at least 1");
    }

    if (background_file_.empty() || distance_threshold_ <= 0.0) {
      throw std::runtime_error("Invalid background file or distance threshold");
    }

    if (background_file_.rfind("~/", 0) == 0) {
      const char * home = std::getenv("HOME");
      if (home == nullptr) {
        throw std::runtime_error("HOME environment variable is not set");
      }
      background_file_ = std::string(home) + background_file_.substr(1);
    }

    background_.reset(new pcl::PointCloud<pcl::PointXYZI>);

    if (pcl::io::loadPCDFile<pcl::PointXYZI>(
        background_file_, *background_) != 0)
    {
      throw std::runtime_error("Failed to load background PCD file");
    }

    if (background_->empty()) {
      throw std::runtime_error("Background point cloud is empty");
    }

    // Drop NaNs and build the search tree.
    pcl::PointCloud<pcl::PointXYZI>::Ptr clean(new pcl::PointCloud<pcl::PointXYZI>);
    for (const auto & p : background_->points) {
      if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
        clean->push_back(p);
      }
    }
    background_ = clean;
    if (background_->empty()) {
      throw std::runtime_error("Background point cloud has no finite points");
    }
    tree_.setInputCloud(background_);

    subscription_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      input_topic_,
      rclcpp::SensorDataQoS(),
      std::bind(
        &BackgroundSubtractionNode::pointcloudCallback,
        this,
        std::placeholders::_1));

    publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>(
      output_topic_,
      rclcpp::SensorDataQoS());

    RCLCPP_INFO(
      get_logger(),
      "Loaded background: %zu points",
      background_->size());

    RCLCPP_INFO(
      get_logger(),
      "Distance threshold: %.3f m",
      distance_threshold_);

    RCLCPP_INFO(
      get_logger(),
      "Subscribing to %s and publishing to %s",
      input_topic_.c_str(),
      output_topic_.c_str());
  }

private:
  // Spatial subtraction: the Livox scan pattern is non-repetitive, so points
  // cannot be matched to the background by index. A live point is an obstacle
  // when no background point lies within distance_threshold of it.
  void pointcloudCallback(
    const sensor_msgs::msg::PointCloud2::SharedPtr msg)
  {
    pcl::PointCloud<pcl::PointXYZI> input;
    pcl::fromROSMsg(*msg, input);

    pcl::PointCloud<pcl::PointXYZI> obstacles;
    std::vector<int> index(1);
    std::vector<float> sq_dist(1);
    const float limit = static_cast<float>(distance_threshold_ * distance_threshold_);

    for (const auto & current : input.points) {
      if (!std::isfinite(current.x) || !std::isfinite(current.y) ||
          !std::isfinite(current.z))
      {
        continue;
      }
      if (std::sqrt(
          current.x * current.x + current.y * current.y + current.z * current.z) <
        min_range_)
      {
        continue;  // no-return points
      }
      if (tree_.nearestKSearch(current, 1, index, sq_dist) > 0 &&
          sq_dist[0] <= limit)
      {
        continue;  // explained by the background
      }
      obstacles.points.push_back(current);
    }

    // Accumulate a few frames: one Livox frame is too sparse to cluster.
    history_.push_back(std::move(obstacles));
    while (static_cast<int>(history_.size()) > accumulate_frames_) {
      history_.pop_front();
    }

    pcl::PointCloud<pcl::PointXYZI> merged;
    for (const auto & cloud : history_) {
      merged += cloud;
    }
    merged.width = static_cast<uint32_t>(merged.size());
    merged.height = 1;
    merged.is_dense = true;

    sensor_msgs::msg::PointCloud2 output;
    pcl::toROSMsg(merged, output);
    output.header = msg->header;

    publisher_->publish(output);

    RCLCPP_INFO_THROTTLE(
      get_logger(), *get_clock(), 2000,
      "Input: %zu points | Remaining: %zu points (%d frames)",
      input.size(), merged.size(), accumulate_frames_);
  }

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr
    subscription_;

  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr
    publisher_;

  pcl::PointCloud<pcl::PointXYZI>::Ptr background_;

  std::string input_topic_;
  std::string output_topic_;
  std::string background_file_;

  double distance_threshold_;
  double min_range_;
  int accumulate_frames_;
  pcl::KdTreeFLANN<pcl::PointXYZI> tree_;
  std::deque<pcl::PointCloud<pcl::PointXYZI>> history_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  try {
    auto node = std::make_shared<BackgroundSubtractionNode>();
    rclcpp::spin(node);
  } catch (const std::exception & exception) {
    RCLCPP_ERROR(
      rclcpp::get_logger("background_subtraction_node"),
      "%s",
      exception.what());
  }

  rclcpp::shutdown();
  return 0;
}