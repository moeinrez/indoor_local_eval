#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <std_msgs/msg/float64.hpp>

#include <tf2/exceptions.h>
#include <tf2/time.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>

#include <Eigen/Geometry>

#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <unordered_set>
#include <string>
#include <vector>

#include "amr_groundtruth/depth_image_detector.hpp"
#include "amr_groundtruth/geometric_detector.hpp"
#include "amr_groundtruth/landmark_localizer.hpp"
#include "amr_groundtruth/pose_kalman.hpp"

using amr_groundtruth::DepthImageDetector;
using amr_groundtruth::GeometricDetector;
using amr_groundtruth::ImageParams;
using amr_groundtruth::PoseKalman;
using amr_groundtruth::LandmarkObservation;
using amr_groundtruth::LocalizationResult;
using amr_groundtruth::LocalizerParams;

class CylinderDetectionNode : public rclcpp::Node
{
public:
    CylinderDetectionNode()
        : Node("cylinder_detection_node")
    {
        input_topic_ = declare_parameter<std::string>(
            "input_topic", "/gz_lidar/obstacles");

        world_frame_ = declare_parameter<std::string>(
            "world_frame", "world");

        params_ = declareLocalizerParams();

        detector_name_ = declare_parameter<std::string>("detector", "image");  // image | geometric
        use_image_ = detector_name_ == "image";
        ImageParams image;
        image.resolution_deg = declare_parameter<double>("image_resolution_deg", image.resolution_deg);
        image.depth_margin = declare_parameter<double>("image_depth_margin", image.depth_margin);
        image.size_tolerance = declare_parameter<double>("image_size_tolerance", image.size_tolerance);
        image.min_fill = declare_parameter<double>("image_min_fill", image.min_fill);
        image.close_height_px = declare_parameter<int>("image_close_height_px", image.close_height_px);
        image.open_height_px = declare_parameter<int>("image_open_height_px", image.open_height_px);
        image.base_tolerance = declare_parameter<double>("image_base_tolerance", image.base_tolerance);
        image.pair_tolerance = declare_parameter<double>("image_pair_tolerance", image.pair_tolerance);
        image.refine_margin = declare_parameter<double>("image_refine_margin", image.refine_margin);
        image.plate_tolerance = declare_parameter<double>("image_plate_tolerance", image.plate_tolerance);
        image.plate_radius = declare_parameter<double>("image_plate_radius", image.plate_radius);
        image.track_reach = declare_parameter<double>("image_track_reach", image.track_reach);
        image.track_max_shift = declare_parameter<double>("image_track_max_shift", image.track_max_shift);
        image.plate_min_points = declare_parameter<int>("image_plate_min_points", image.plate_min_points);
        image_detector_ = std::make_unique<DepthImageDetector>(params_, image);
        detector_ = std::make_unique<GeometricDetector>(params_);
        track_window_ = declare_parameter<double>("track_window", 1.2);  // m around the predicted pose
        min_range_ = declare_parameter<double>("min_range", 0.5);        // m

        kalman_.accel_sigma = declare_parameter<double>("kalman_accel_sigma", 1.0);
        kalman_.yaw_accel_sigma = declare_parameter<double>("kalman_yaw_accel_sigma", 2.0);
        accumulate_frames_ = declare_parameter<int>("accumulate_frames", 5);
        track_frames_ = declare_parameter<int>("track_accumulate_frames", 2);
        max_range_ = declare_parameter<double>("max_range", 8.0);    // m from the sensor
        voxel_ = declare_parameter<double>("voxel_size", 0.015);     // m
        gate_ = declare_parameter<double>("tracking_gate", 16.0);  // chi-square, 3 dof
        coast_time_ = declare_parameter<double>("coast_time", 0.5);  // s
        max_rejects_ = declare_parameter<int>("max_rejected_measurements", 10);

        tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

        cloud_a_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
            "/gz_lidar/landmark_a", 10);

        cloud_b_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
            "/gz_lidar/landmark_b", 10);

        center_a_pub_ = create_publisher<geometry_msgs::msg::PointStamped>(
            "/gz_lidar/landmark_a_center", 10);

        center_b_pub_ = create_publisher<geometry_msgs::msg::PointStamped>(
            "/gz_lidar/landmark_b_center", 10);

        yaw_pub_ = create_publisher<std_msgs::msg::Float64>(
            "/gz_lidar/amr_yaw", 10);

        pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
            "/gz_lidar/amr_pose", 10);

        subscription_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            input_topic_,
            rclcpp::SensorDataQoS(),
            std::bind(
                &CylinderDetectionNode::cloudCallback,
                this,
                std::placeholders::_1));

        RCLCPP_INFO(
            get_logger(),
            "Cylinder detector started. Input: %s | World frame: %s",
            input_topic_.c_str(),
            world_frame_.c_str());
    }

private:
    LocalizerParams declareLocalizerParams()
    {
        LocalizerParams p;

        const auto number = [this](const char *name, double &value) {
            value = declare_parameter<double>(name, value);
        };

        number("landmark_a_radius", p.landmark_a.radius);
        number("landmark_a_length", p.landmark_a.length);
        number("landmark_a_x", p.landmark_a.position.x());
        number("landmark_a_y", p.landmark_a.position.y());
        number("landmark_b_radius", p.landmark_b.radius);
        number("landmark_b_length", p.landmark_b.length);
        number("landmark_b_x", p.landmark_b.position.x());
        number("landmark_b_y", p.landmark_b.position.y());
        number("mount_height", p.mount_height);
        number("base_height", p.base_height);
        number("range_noise", p.range_noise);
        number("azimuth_resolution", p.azimuth_resolution);
        number("lateral_sigma", p.lateral_sigma);
        number("floor_margin", p.floor_margin);
        number("cluster_tolerance", p.cluster_tolerance);
        number("separation_tolerance", p.separation_tolerance);
        number("max_fit_rms", p.max_fit_rms);
        number("max_position_std", p.max_position_std);
        number("max_yaw_std", p.max_yaw_std);
        p.min_points = declare_parameter<int>("min_points", p.min_points);

        if (p.landmark_a.radius <= 0.0 || p.landmark_b.radius <= 0.0 ||
            p.landmark_b.length == p.landmark_a.length ||
            p.range_noise <= 0.0 || p.lateral_sigma <= 0.0 || p.min_points < 3)
        {
            throw std::runtime_error(
                "Invalid landmark parameters (the two landmarks must differ in length)");
        }

        return p;
    }

    bool lookupSensorPose(const std::string &frame, Eigen::Isometry3d &pose)
    {
        try {
            // The LiDAR is stationary, so the latest transform is always valid.
            const auto transform = tf_buffer_->lookupTransform(
                world_frame_, frame, tf2::TimePointZero);

            const auto &t = transform.transform.translation;
            const auto &q = transform.transform.rotation;

            pose = Eigen::Translation3d(t.x, t.y, t.z) *
                Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized();
            return true;
        } catch (const tf2::TransformException &exception) {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 3000,
                "Sensor pose unavailable (%s -> %s): %s",
                world_frame_.c_str(), frame.c_str(), exception.what());
            return false;
        }
    }

    void publishLandmark(
        const LandmarkObservation &observation,
        double length,
        const std::vector<Eigen::Vector3d> &world_points,
        const Eigen::Isometry3d &sensor_pose,
        const std_msgs::msg::Header &header,
        const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &cloud_pub,
        const rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr &center_pub)
    {
        pcl::PointCloud<pcl::PointXYZI> cloud;

        const Eigen::Isometry3d inverse = sensor_pose.inverse();
        for (const int index : observation.indices) {
            const Eigen::Vector3d local = inverse * world_points[index];
            pcl::PointXYZI point;
            point.x = local.x();
            point.y = local.y();
            point.z = local.z();
            point.intensity = 0.0f;
            cloud.push_back(point);
        }

        sensor_msgs::msg::PointCloud2 cloud_msg;
        pcl::toROSMsg(cloud, cloud_msg);
        cloud_msg.header = header;
        cloud_pub->publish(cloud_msg);

        // Mid-height point on the cylinder axis, expressed in the sensor frame.
        const LocalizerParams &p = params_;
        const Eigen::Vector3d world(
            observation.center.x(),
            observation.center.y(),
            p.base_height + p.mount_height + 0.5 * length);
        const Eigen::Vector3d local = sensor_pose.inverse() * world;

        geometry_msgs::msg::PointStamped center_msg;
        center_msg.header = header;
        center_msg.point.x = local.x();
        center_msg.point.y = local.y();
        center_msg.point.z = local.z();
        center_pub->publish(center_msg);
    }

    void publishPose(
        const LocalizationResult &result,
        const std_msgs::msg::Header &header)
    {
        const double yaw = result.pose.z();

        geometry_msgs::msg::PoseWithCovarianceStamped msg;
        msg.header.stamp = header.stamp;
        msg.header.frame_id = world_frame_;
        msg.pose.pose.position.x = result.pose.x();
        msg.pose.pose.position.y = result.pose.y();
        msg.pose.pose.position.z = params_.base_height;
        msg.pose.pose.orientation.z = std::sin(0.5 * yaw);
        msg.pose.pose.orientation.w = std::cos(0.5 * yaw);

        // ROS order is x, y, z, roll, pitch, yaw.
        const int slot[3] = {0, 1, 5};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                msg.pose.covariance[6 * slot[r] + slot[c]] = result.covariance(r, c);
            }
        }
        // z, roll and pitch are assumed (flat floor), not measured.
        msg.pose.covariance[14] = 1e-4;
        msg.pose.covariance[21] = 1e-4;
        msg.pose.covariance[28] = 1e-4;

        pose_pub_->publish(msg);

        std_msgs::msg::Float64 yaw_msg;
        yaw_msg.data = yaw;
        yaw_pub_->publish(yaw_msg);
    }

    void cloudCallback(
        const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        Eigen::Isometry3d sensor_pose;

        if (!lookupSensorPose(msg->header.frame_id, sensor_pose)) {
            return;
        }

        pcl::PointCloud<pcl::PointXYZI> input;
        pcl::fromROSMsg(*msg, input);

        // The Livox scan pattern is non-repetitive and one frame is sparse, so
        // the last few frames are merged before detection.
        std::vector<Eigen::Vector3d> frame;
        frame.reserve(input.size());
        std::unordered_set<unsigned long long> occupied;

        // While a track exists, only the neighbourhood of the predicted pose is
        // processed: far fewer points and no clutter to confuse the detector.
        const double now = rclcpp::Time(msg->header.stamp).seconds();
        const bool tracking = kalman_.initialized() && now - last_update_ <= coast_time_;
        if (tracking != was_tracking_) {
            history_.clear();
            was_tracking_ = tracking;
        }
        Eigen::Vector2d window_center = Eigen::Vector2d::Zero();
        if (tracking) {
            window_center = kalman_.pose().head<2>() +
                kalman_.velocity().head<2>() * std::max(0.0, now - last_stamp_);
        }

        for (size_t i = 0; i < input.size(); ++i) {
            const auto &point = input[i];

            if (!std::isfinite(point.x) ||
                !std::isfinite(point.y) ||
                !std::isfinite(point.z))
            {
                continue;
            }

            const double range =
                std::sqrt(point.x * point.x + point.y * point.y + point.z * point.z);
            if (range < min_range_ || range > max_range_) {
                continue;  // no-return points / outside the working range
            }
            const Eigen::Vector3d world = sensor_pose * Eigen::Vector3d(point.x, point.y, point.z);
            if (tracking && (world.head<2>() - window_center).norm() > track_window_) {
                continue;
            }
            // One point per voxel keeps the merged cloud small.
            const auto cell = [this](double v) {
                return static_cast<unsigned long long>(
                    static_cast<long long>(std::floor(v / voxel_)) + (1LL << 20)) & 0x1FFFFF;
            };
            const unsigned long long key =
                (cell(world.x()) << 42) | (cell(world.y()) << 21) | cell(world.z());
            if (!occupied.insert(key).second) {
                continue;
            }
            frame.push_back(world);
        }

        history_.push_back(std::move(frame));
        // Locked on: use the newest frames only, so a moving robot is not smeared
        // over half a second. Searching: merge more frames for density.
        const int keep = tracking ? track_frames_ : accumulate_frames_;
        while (static_cast<int>(history_.size()) > keep) {
            history_.pop_front();
        }
        std::vector<Eigen::Vector3d> points;
        for (const auto &old : history_) {
            points.insert(points.end(), old.begin(), old.end());
        }

        const auto t0 = std::chrono::steady_clock::now();
        LocalizationResult result;
        bool tracked_fit = false;
        if (use_image_ && tracking && std::isfinite(plate_z_)) {
            // Locked: fit both cylinders at the predicted positions.
            result = image_detector_->track(
                points, sensor_pose.translation(), kalman_.pose(), plate_z_);
            tracked_fit = result.valid;
        }
        if (!tracked_fit) {
            result = use_image_ ? image_detector_->detect(points, sensor_pose.translation()) :
                detector_->detect(points, sensor_pose.translation());
            if (result.valid && std::isfinite(result.plate_z)) {
                plate_z_ = result.plate_z;
            }
        }
        const double detect_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        ++frames_;

        const double stamp = rclcpp::Time(msg->header.stamp).seconds();
        if (kalman_.initialized()) {
            kalman_.predict(stamp - last_stamp_);
        }
        last_stamp_ = stamp;

        bool accepted = false;
        if (result.valid) {
            const Eigen::Matrix3d R =
                result.covariance + 1e-6 * Eigen::Matrix3d::Identity();
            if (!kalman_.initialized() || stamp - last_update_ > coast_time_) {
                kalman_.reset(result.pose, R);
                accepted = true;
            } else if (kalman_.mahalanobis2(result.pose, R) <= gate_) {
                kalman_.update(result.pose, R);
                accepted = true;
            } else if (++rejects_ >= max_rejects_) {
                // The track disagrees with repeated detections: restart it.
                kalman_.reset(result.pose, R);
                accepted = true;
            }
            if (accepted) {
                rejects_ = 0;
                last_update_ = stamp;
            }
        }

        LocalizationResult tracked = result;
        if (accepted) {
            ++solved_;
            publishLandmark(
                result.a, params_.landmark_a.length,
                points, sensor_pose, msg->header,
                cloud_a_pub_, center_a_pub_);
            publishLandmark(
                result.b, params_.landmark_b.length,
                points, sensor_pose, msg->header,
                cloud_b_pub_, center_b_pub_);
        } else if (kalman_.initialized() && stamp - last_update_ <= coast_time_) {
            tracked.reason = "coasting";  // no detection: publish the prediction
        } else {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 3000,
                "No pose: %s (%lu of %lu frames solved)",
                result.reason.c_str(), solved_, frames_);
            return;
        }

        tracked.pose = kalman_.pose();
        tracked.covariance = kalman_.poseCovariance();
        publishPose(tracked, msg->header);

        RCLCPP_INFO_THROTTLE(
            get_logger(), *get_clock(), 1000,
            "AMR x: %.3f m | y: %.3f m | yaw: %.2f deg | "
            "points A/B: %zu/%zu | rms A/B: %.1f/%.1f mm | solved %lu/%lu | detect %.0f ms (%zu pts)%s",
            tracked.pose.x(), tracked.pose.y(), tracked.pose.z() * 180.0 / M_PI,
            result.a.indices.size(), result.b.indices.size(),
            result.a.rms * 1000.0, result.b.rms * 1000.0,
            solved_, frames_, detect_ms, points.size(),
            accepted ? "" : " | coasting (Kalman prediction)");
    }

    std::string input_topic_;
    std::string world_frame_;

    unsigned long frames_ = 0;
    unsigned long solved_ = 0;

    LocalizerParams params_;
    std::string detector_name_;
    bool use_image_ = true;
    double track_window_ = 1.2;
    double min_range_ = 0.5;
    bool was_tracking_ = false;
    double plate_z_ = std::numeric_limits<double>::quiet_NaN();
    std::unique_ptr<DepthImageDetector> image_detector_;
    std::unique_ptr<GeometricDetector> detector_;
    PoseKalman kalman_;
    int accumulate_frames_ = 5;
    int track_frames_ = 2;
    double max_range_ = 8.0;
    double voxel_ = 0.015;
    std::deque<std::vector<Eigen::Vector3d>> history_;
    double gate_ = 16.0;
    double coast_time_ = 0.5;
    int max_rejects_ = 5;
    int rejects_ = 0;
    double last_stamp_ = 0.0;
    double last_update_ = 0.0;
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr
        subscription_;

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr
        cloud_a_pub_;

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr
        cloud_b_pub_;

    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr
        center_a_pub_;

    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr
        center_b_pub_;

    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr
        yaw_pub_;

    rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr
        pose_pub_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);

    try {
        auto node = std::make_shared<CylinderDetectionNode>();
        rclcpp::spin(node);
    } catch (const std::exception &exception) {
        RCLCPP_ERROR(
            rclcpp::get_logger("cylinder_detection_node"),
            "%s",
            exception.what());
    }

    rclcpp::shutdown();

    return 0;
}
