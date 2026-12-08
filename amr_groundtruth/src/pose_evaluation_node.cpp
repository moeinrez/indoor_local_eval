#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "amr_groundtruth/landmark_localizer.hpp"

using geometry_msgs::msg::PoseWithCovarianceStamped;
using geometry_msgs::msg::TransformStamped;
using geometry_msgs::msg::Vector3Stamped;

namespace
{

struct PlanarPose
{
  double t;
  double x;
  double y;
  double yaw;
};

double yawFromQuaternion(const geometry_msgs::msg::Quaternion & q)
{
  return std::atan2(
    2.0 * (q.w * q.z + q.x * q.y),
    1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

}  // namespace

// Compares the estimated pose with the Gazebo ground truth at the time stamp of
// each estimate.
class PoseEvaluationNode : public rclcpp::Node
{
public:
  PoseEvaluationNode()
  : Node("pose_evaluation_node")
  {
    const auto estimate_topic = declare_parameter<std::string>(
      "estimate_topic", "/gz_lidar/amr_pose");
    const auto truth_topic = declare_parameter<std::string>(
      "ground_truth_topic", "/robot/ground_truth");
    const auto error_topic = declare_parameter<std::string>(
      "error_topic", "/gz_lidar/pose_error");
    auto csv_file = declare_parameter<std::string>("csv_file", "");
    max_gap_ = declare_parameter<double>("max_ground_truth_gap", 0.10);

    if (csv_file.rfind("~/", 0) == 0) {
      const char * home = std::getenv("HOME");
      if (home != nullptr) {
        csv_file = std::string(home) + csv_file.substr(1);
      }
    }

    if (!csv_file.empty()) {
      csv_.open(csv_file);
      if (!csv_) {
        throw std::runtime_error("Cannot write " + csv_file);
      }
      csv_ << "time,est_x,est_y,est_yaw,true_x,true_y,true_yaw,"
        "error_x,error_y,error_position,error_yaw,std_x,std_y,std_yaw\n";
      RCLCPP_INFO(get_logger(), "Writing samples to %s", csv_file.c_str());
    }

    error_publisher_ = create_publisher<Vector3Stamped>(error_topic, 10);

    truth_subscription_ = create_subscription<TransformStamped>(
      truth_topic, rclcpp::QoS(200),
      [this](const TransformStamped::SharedPtr msg) {truthCallback(*msg);});

    estimate_subscription_ = create_subscription<PoseWithCovarianceStamped>(
      estimate_topic, rclcpp::QoS(50),
      [this](const PoseWithCovarianceStamped::SharedPtr msg) {
        pending_.push_back(*msg);
        process();
      });

    summary_timer_ = create_wall_timer(
      std::chrono::seconds(5), [this]() {printSummary();});

    RCLCPP_INFO(
      get_logger(), "Evaluating %s against %s",
      estimate_topic.c_str(), truth_topic.c_str());
  }

  void printSummary()
  {
    if (position_errors_.empty()) {
      return;
    }

    RCLCPP_INFO(
      get_logger(),
      "N=%zu | position RMSE %.1f mm, 95%% %.1f mm, max %.1f mm | "
      "bias x %.1f y %.1f mm | yaw RMSE %.2f deg, 95%% %.2f deg, max %.2f deg",
      position_errors_.size(),
      1000.0 * rms(position_errors_), 1000.0 * percentile(position_errors_, 0.95),
      1000.0 * percentile(position_errors_, 1.0),
      1000.0 * sum_x_ / position_errors_.size(),
      1000.0 * sum_y_ / position_errors_.size(),
      degrees(rms(yaw_errors_)), degrees(percentile(yaw_errors_, 0.95)),
      degrees(percentile(yaw_errors_, 1.0)));
  }

private:
  static double degrees(double radians) {return radians * 180.0 / M_PI;}

  static double rms(const std::vector<double> & values)
  {
    double sum = 0.0;
    for (const double value : values) {
      sum += value * value;
    }
    return std::sqrt(sum / values.size());
  }

  static double percentile(std::vector<double> values, double fraction)
  {
    const size_t index = static_cast<size_t>(fraction * (values.size() - 1) + 0.5);
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
  }

  void truthCallback(const TransformStamped & msg)
  {
    const PlanarPose sample{
      rclcpp::Time(msg.header.stamp).seconds(),
      msg.transform.translation.x,
      msg.transform.translation.y,
      yawFromQuaternion(msg.transform.rotation)};

    // The simulation was restarted or reset.
    if (!truth_.empty() && sample.t < truth_.back().t) {
      truth_.clear();
      pending_.clear();
    }

    truth_.push_back(sample);
    while (truth_.back().t - truth_.front().t > 10.0) {
      truth_.pop_front();
    }

    process();
  }

  void process()
  {
    while (!pending_.empty() && !truth_.empty()) {
      const auto & estimate = pending_.front();
      const double t = rclcpp::Time(estimate.header.stamp).seconds();

      if (t > truth_.back().t) {
        if (pending_.size() > 100) {
          pending_.pop_front();
          continue;
        }
        return;  // wait for newer ground truth
      }

      const auto after = std::lower_bound(
        truth_.begin(), truth_.end(), t,
        [](const PlanarPose & pose, double time) {return pose.t < time;});

      if (after == truth_.begin()) {
        if (after->t - t < 1e-6) {
          evaluate(estimate, *after);
        }
      } else {
        const auto before = after - 1;
        // Never interpolate across a teleport (set_pose, GUI drag, reset).
        const bool jumped =
          std::hypot(after->x - before->x, after->y - before->y) > 0.05 ||
          std::abs(amr_groundtruth::normalizeAngle(after->yaw - before->yaw)) > 0.1;
        if (after->t - before->t <= max_gap_ && !jumped) {
          const double s = (t - before->t) / (after->t - before->t);
          evaluate(
            estimate,
            {t,
              before->x + s * (after->x - before->x),
              before->y + s * (after->y - before->y),
              before->yaw + s * amr_groundtruth::normalizeAngle(after->yaw - before->yaw)});
        }
      }

      pending_.pop_front();
    }
  }

  void evaluate(const PoseWithCovarianceStamped & estimate, const PlanarPose & truth)
  {
    const double x = estimate.pose.pose.position.x;
    const double y = estimate.pose.pose.position.y;
    const double yaw = yawFromQuaternion(estimate.pose.pose.orientation);

    const double error_x = x - truth.x;
    const double error_y = y - truth.y;
    const double error_position = std::hypot(error_x, error_y);
    const double error_yaw = amr_groundtruth::normalizeAngle(yaw - truth.yaw);

    sum_x_ += error_x;
    sum_y_ += error_y;
    position_errors_.push_back(error_position);
    yaw_errors_.push_back(std::abs(error_yaw));

    Vector3Stamped message;
    message.header = estimate.header;
    message.vector.x = error_x;
    message.vector.y = error_y;
    message.vector.z = error_yaw;  // rad
    error_publisher_->publish(message);

    if (csv_) {
      csv_.precision(10);
      csv_ << truth.t << ',' << x << ',' << y << ',' << yaw << ','
           << truth.x << ',' << truth.y << ',' << truth.yaw << ','
           << error_x << ',' << error_y << ',' << error_position << ',' << error_yaw << ','
           << std::sqrt(estimate.pose.covariance[0]) << ','
           << std::sqrt(estimate.pose.covariance[7]) << ','
           << std::sqrt(estimate.pose.covariance[35]) << '\n';
      csv_.flush();
    }
  }

  double max_gap_;
  double sum_x_ = 0.0;
  double sum_y_ = 0.0;

  std::deque<PlanarPose> truth_;
  std::deque<PoseWithCovarianceStamped> pending_;
  std::vector<double> position_errors_;
  std::vector<double> yaw_errors_;
  std::ofstream csv_;

  rclcpp::Subscription<TransformStamped>::SharedPtr truth_subscription_;
  rclcpp::Subscription<PoseWithCovarianceStamped>::SharedPtr estimate_subscription_;
  rclcpp::Publisher<Vector3Stamped>::SharedPtr error_publisher_;
  rclcpp::TimerBase::SharedPtr summary_timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  try {
    auto node = std::make_shared<PoseEvaluationNode>();
    rclcpp::spin(node);
  } catch (const std::exception & exception) {
    RCLCPP_ERROR(
      rclcpp::get_logger("pose_evaluation_node"), "%s", exception.what());
  }

  rclcpp::shutdown();
  return 0;
}
