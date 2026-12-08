#include <algorithm>
#include <cmath>
#include <deque>
#include <fstream>
#include <memory>
#include <string>
#include <filesystem>
#include <iomanip>

#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "std_srvs/srv/trigger.hpp"
#include "builtin_interfaces/msg/time.hpp"


class DataCollectorNode : public rclcpp::Node
{
public:

    DataCollectorNode(
        const rclcpp::NodeOptions &options = rclcpp::NodeOptions())
    : Node("data_collector_node", options),
      recording_(false),
      scenario_id_(0),
      sample_count_(0),
      initial_pose_set_(false),
      initial_timestamp_(0.0)
    {

        ground_truth_topic_ = this->declare_parameter<std::string>(
            "ground_truth_topic", "/robot/ground_truth");

        odometry_topic_ = this->declare_parameter<std::string>(
            "odometry_topic", "/yaw_ekf/odom");

        sync_tolerance_ = this->declare_parameter<double>(
            "sync_tolerance", 0.02);

        output_file_ = this->declare_parameter<std::string>(
            "output_file",
            "src/amr_production/odom_eval/dataset/yaw_ekf_eval.csv");


        // --------------------------------------------------------
        // Clock
        // --------------------------------------------------------

        RCLCPP_INFO(
            this->get_logger(),
            "Using ROS time (use_sim_time: %s)",
            this->get_parameter("use_sim_time").as_bool()
                ? "true"
                : "false");


        // --------------------------------------------------------
        // Subscribers
        // --------------------------------------------------------

        ground_truth_sub_ =
            this->create_subscription<geometry_msgs::msg::TransformStamped>(
                ground_truth_topic_,
                100,
                std::bind(
                    &DataCollectorNode::groundTruthCallback,
                    this,
                    std::placeholders::_1));

        odometry_sub_ =
            this->create_subscription<nav_msgs::msg::Odometry>(
                odometry_topic_,
                100,
                std::bind(
                    &DataCollectorNode::odometryCallback,
                    this,
                    std::placeholders::_1));


        // --------------------------------------------------------
        // Services
        // --------------------------------------------------------

        start_service_ =
            this->create_service<std_srvs::srv::Trigger>(
                "/odom_eval/start_recording",
                std::bind(
                    &DataCollectorNode::startRecording,
                    this,
                    std::placeholders::_1,
                    std::placeholders::_2));

        stop_service_ =
            this->create_service<std_srvs::srv::Trigger>(
                "/odom_eval/stop_recording",
                std::bind(
                    &DataCollectorNode::stopRecording,
                    this,
                    std::placeholders::_1,
                    std::placeholders::_2));


        // --------------------------------------------------------
        // Initialize scenario ID
        // --------------------------------------------------------

        scenario_id_ = getLastScenarioID();


        // --------------------------------------------------------
        // Logging
        // --------------------------------------------------------

        RCLCPP_INFO(
            this->get_logger(),
            "Data collector initialized.");

        RCLCPP_INFO(
            this->get_logger(),
            "Ground truth topic: %s",
            ground_truth_topic_.c_str());

        RCLCPP_INFO(
            this->get_logger(),
            "Odometry topic: %s",
            odometry_topic_.c_str());

        RCLCPP_INFO(
            this->get_logger(),
            "Synchronization tolerance: %.6f seconds",
            sync_tolerance_);

        RCLCPP_INFO(
            this->get_logger(),
            "Output file: %s",
            output_file_.c_str());
    }


private:

    // ============================================================
    // Data structures
    // ============================================================

    struct Pose
    {
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;

        double qx = 0.0;
        double qy = 0.0;
        double qz = 0.0;
        double qw = 1.0;
    };


    struct GroundTruthSample
    {
        double timestamp = 0.0;
        Pose pose;
    };


    struct OdometrySample
    {
        double timestamp = 0.0;
        Pose pose;

        double linear_x = 0.0;
        double linear_y = 0.0;
        double linear_z = 0.0;

        double angular_x = 0.0;
        double angular_y = 0.0;
        double angular_z = 0.0;
    };


    // ============================================================
    // Parameters
    // ============================================================

    std::string ground_truth_topic_;
    std::string odometry_topic_;
    std::string output_file_;

    double sync_tolerance_;


    // ============================================================
    // ROS interfaces
    // ============================================================

    rclcpp::Subscription<
        geometry_msgs::msg::TransformStamped>::SharedPtr
        ground_truth_sub_;

    rclcpp::Subscription<
        nav_msgs::msg::Odometry>::SharedPtr
        odometry_sub_;

    rclcpp::Service<
        std_srvs::srv::Trigger>::SharedPtr
        start_service_;

    rclcpp::Service<
        std_srvs::srv::Trigger>::SharedPtr
        stop_service_;


    // ============================================================
    // State
    // ============================================================

    bool recording_;

    int scenario_id_;
    int sample_count_;

    bool initial_pose_set_;

    double initial_timestamp_;

    Pose initial_ground_truth_;
    Pose initial_odometry_;

    std::deque<GroundTruthSample> ground_truth_buffer_;
    std::deque<OdometrySample> odometry_buffer_;


    // ============================================================
    // Quaternion functions
    // ============================================================

    Pose normalizeQuaternion(Pose pose)
    {
        double norm = std::sqrt(
            pose.qx * pose.qx +
            pose.qy * pose.qy +
            pose.qz * pose.qz +
            pose.qw * pose.qw);

        if (norm > 1e-12)
        {
            pose.qx /= norm;
            pose.qy /= norm;
            pose.qz /= norm;
            pose.qw /= norm;
        }

        return pose;
    }


    Pose quaternionInverse(const Pose &q)
    {
        Pose result;

        result.qx = -q.qx;
        result.qy = -q.qy;
        result.qz = -q.qz;
        result.qw = q.qw;

        return result;
    }


    Pose quaternionMultiply(const Pose &a, const Pose &b)
    {
        Pose result;

        result.qw =
            a.qw * b.qw -
            a.qx * b.qx -
            a.qy * b.qy -
            a.z * 0.0 -
            a.qz * b.qz;

        result.qx =
            a.qw * b.qx +
            a.qx * b.qw +
            a.qy * b.qz -
            a.qz * b.qy;

        result.qy =
            a.qw * b.qy -
            a.qx * b.qz +
            a.qy * b.qw +
            a.qz * b.qx;

        result.qz =
            a.qw * b.qz +
            a.qx * b.qy -
            a.qy * b.qx +
            a.qz * b.qw;

        return result;
    }


    void rotateVector(
        const Pose &q,
        double x,
        double y,
        double z,
        double &rx,
        double &ry,
        double &rz)
    {
        Pose vector;

        vector.qx = x;
        vector.qy = y;
        vector.qz = z;
        vector.qw = 0.0;

        Pose q_inverse = quaternionInverse(q);

        Pose result = quaternionMultiply(
            quaternionMultiply(q, vector),
            q_inverse);

        rx = result.qx;
        ry = result.qy;
        rz = result.qz;
    }


    // ============================================================
    // Relative pose calculation
    // ============================================================

    Pose calculateRelativePose(
        const Pose &initial_pose,
        const Pose &current_pose)
    {
        Pose relative_pose;

        Pose q_initial = normalizeQuaternion(initial_pose);
        Pose q_current = normalizeQuaternion(current_pose);

        double dx = current_pose.x - initial_pose.x;
        double dy = current_pose.y - initial_pose.y;
        double dz = current_pose.z - initial_pose.z;

        Pose q_initial_inverse = quaternionInverse(q_initial);

        rotateVector(
            q_initial_inverse,
            dx,
            dy,
            dz,
            relative_pose.x,
            relative_pose.y,
            relative_pose.z);

        Pose q_relative = quaternionMultiply(
            q_initial_inverse,
            q_current);

        q_relative = normalizeQuaternion(q_relative);

        relative_pose.qx = q_relative.qx;
        relative_pose.qy = q_relative.qy;
        relative_pose.qz = q_relative.qz;
        relative_pose.qw = q_relative.qw;

        return relative_pose;
    }


    // ============================================================
    // Timestamp conversion
    // ============================================================

    double getTimestamp(
        const builtin_interfaces::msg::Time &stamp)
    {
        return static_cast<double>(stamp.sec) +
               static_cast<double>(stamp.nanosec) * 1e-9;
    }


    // ============================================================
    // Ground truth callback
    // ============================================================

    void groundTruthCallback(
        const geometry_msgs::msg::TransformStamped::SharedPtr msg)
    {
        if (!recording_)
        {
            return;
        }

        GroundTruthSample sample;

        sample.timestamp = getTimestamp(msg->header.stamp);

        sample.pose.x = msg->transform.translation.x;
        sample.pose.y = msg->transform.translation.y;
        sample.pose.z = msg->transform.translation.z;

        sample.pose.qx = msg->transform.rotation.x;
        sample.pose.qy = msg->transform.rotation.y;
        sample.pose.qz = msg->transform.rotation.z;
        sample.pose.qw = msg->transform.rotation.w;

        ground_truth_buffer_.push_back(sample);

        processBuffers();
    }


    // ============================================================
    // Odometry callback
    // ============================================================

    void odometryCallback(
        const nav_msgs::msg::Odometry::SharedPtr msg)
    {
        if (!recording_)
        {
            return;
        }

        OdometrySample sample;

        sample.timestamp = getTimestamp(msg->header.stamp);

        sample.pose.x = msg->pose.pose.position.x;
        sample.pose.y = msg->pose.pose.position.y;
        sample.pose.z = msg->pose.pose.position.z;

        sample.pose.qx = msg->pose.pose.orientation.x;
        sample.pose.qy = msg->pose.pose.orientation.y;
        sample.pose.qz = msg->pose.pose.orientation.z;
        sample.pose.qw = msg->pose.pose.orientation.w;

        sample.linear_x = msg->twist.twist.linear.x;
        sample.linear_y = msg->twist.twist.linear.y;
        sample.linear_z = msg->twist.twist.linear.z;

        sample.angular_x = msg->twist.twist.angular.x;
        sample.angular_y = msg->twist.twist.angular.y;
        sample.angular_z = msg->twist.twist.angular.z;

        odometry_buffer_.push_back(sample);

        processBuffers();
    }


    // ============================================================
    // Synchronization
    // ============================================================

    void processBuffers()
    {
        while (
            !ground_truth_buffer_.empty() &&
            !odometry_buffer_.empty())
        {
            double gt_time =
                ground_truth_buffer_.front().timestamp;

            double odom_time =
                odometry_buffer_.front().timestamp;

            double time_difference =
                gt_time - odom_time;

            if (std::abs(time_difference) <= sync_tolerance_)
            {
                GroundTruthSample gt_sample =
                    ground_truth_buffer_.front();

                OdometrySample odom_sample =
                    odometry_buffer_.front();

                ground_truth_buffer_.pop_front();
                odometry_buffer_.pop_front();

                saveSample(gt_sample, odom_sample);
            }
            else if (time_difference < 0.0)
            {
                ground_truth_buffer_.pop_front();
            }
            else
            {
                odometry_buffer_.pop_front();
            }
        }

        while (ground_truth_buffer_.size() > 500)
        {
            ground_truth_buffer_.pop_front();
        }

        while (odometry_buffer_.size() > 500)
        {
            odometry_buffer_.pop_front();
        }
    }


    // ============================================================
    // Save synchronized sample
    // ============================================================

    void saveSample(
        const GroundTruthSample &gt_sample,
        const OdometrySample &odom_sample)
    {
        double time_difference =
            gt_sample.timestamp - odom_sample.timestamp;

        double timestamp =
            0.5 * (gt_sample.timestamp + odom_sample.timestamp);

        if (!initial_pose_set_)
        {
            initial_ground_truth_ = gt_sample.pose;
            initial_odometry_ = odom_sample.pose;

            initial_timestamp_ = timestamp;
            initial_pose_set_ = true;

            RCLCPP_INFO(
                this->get_logger(),
                "Initial poses captured. Scenario %d",
                scenario_id_);
        }

        double relative_time =
            timestamp - initial_timestamp_;

        Pose gt_relative = calculateRelativePose(
            initial_ground_truth_,
            gt_sample.pose);

        Pose odom_relative = calculateRelativePose(
            initial_odometry_,
            odom_sample.pose);

        std::ofstream file(output_file_, std::ios::app);

        if (!file.is_open())
        {
            RCLCPP_ERROR(
                this->get_logger(),
                "Failed to open CSV file: %s",
                output_file_.c_str());

            return;
        }

        file << std::setprecision(15);

        // Exact requested column order

        file << scenario_id_ << ","
             << timestamp << ","
             << relative_time << ","
             << gt_sample.timestamp << ","
             << odom_sample.timestamp << ","
             << time_difference << ","

             << gt_sample.pose.x << ","
             << gt_sample.pose.y << ","
             << gt_sample.pose.z << ","
             << gt_sample.pose.qx << ","
             << gt_sample.pose.qy << ","
             << gt_sample.pose.qz << ","
             << gt_sample.pose.qw << ","

             << gt_relative.x << ","
             << gt_relative.y << ","
             << gt_relative.z << ","
             << gt_relative.qx << ","
             << gt_relative.qy << ","
             << gt_relative.qz << ","
             << gt_relative.qw << ","

             << odom_sample.pose.x << ","
             << odom_sample.pose.y << ","
             << odom_sample.pose.z << ","
             << odom_sample.pose.qx << ","
             << odom_sample.pose.qy << ","
             << odom_sample.pose.qz << ","
             << odom_sample.pose.qw << ","

             << odom_relative.x << ","
             << odom_relative.y << ","
             << odom_relative.z << ","
             << odom_relative.qx << ","
             << odom_relative.qy << ","
             << odom_relative.qz << ","
             << odom_relative.qw << ","

             << odom_sample.linear_x << ","
             << odom_sample.linear_y << ","
             << odom_sample.linear_z << ","
             << odom_sample.angular_x << ","
             << odom_sample.angular_y << ","
             << odom_sample.angular_z
             << "\n";

        file.flush();
        file.close();

        sample_count_++;
    }


    // ============================================================
    // CSV initialization
    // ============================================================

    void initializeCSV()
    {
        std::filesystem::path path(output_file_);

        if (path.has_parent_path())
        {
            std::filesystem::create_directories(
                path.parent_path());
        }

        bool write_header = true;

        if (std::filesystem::exists(path))
        {
            if (std::filesystem::file_size(path) > 0)
            {
                write_header = false;
            }
        }

        if (write_header)
        {
            std::ofstream file(output_file_);

            if (!file.is_open())
            {
                RCLCPP_ERROR(
                    this->get_logger(),
                    "Cannot create CSV file: %s",
                    output_file_.c_str());

                return;
            }

            file <<
                "scenario_id,"
                "timestamp,"
                "relative_time,"
                "ground_truth_timestamp,"
                "wheel_odometry_timestamp,"
                "time_difference,"
                "gt_x,"
                "gt_y,"
                "gt_z,"
                "gt_qx,"
                "gt_qy,"
                "gt_qz,"
                "gt_qw,"
                "gt_relative_x,"
                "gt_relative_y,"
                "gt_relative_z,"
                "gt_relative_qx,"
                "gt_relative_qy,"
                "gt_relative_qz,"
                "gt_relative_qw,"
                "odom_x,"
                "odom_y,"
                "odom_z,"
                "odom_qx,"
                "odom_qy,"
                "odom_qz,"
                "odom_qw,"
                "odom_relative_x,"
                "odom_relative_y,"
                "odom_relative_z,"
                "odom_relative_qx,"
                "odom_relative_qy,"
                "odom_relative_qz,"
                "odom_relative_qw,"
                "linear_x,"
                "linear_y,"
                "linear_z,"
                "angular_x,"
                "angular_y,"
                "angular_z\n";

            file.close();
        }
    }


    // ============================================================
    // Find last scenario ID in existing CSV
    // ============================================================

    int getLastScenarioID()
    {
        std::ifstream file(output_file_);

        if (!file.is_open())
        {
            return 0;
        }

        std::string line;
        int last_id = 0;

        std::getline(file, line);

        while (std::getline(file, line))
        {
            if (line.empty())
            {
                continue;
            }

            size_t comma_position = line.find(',');

            if (comma_position == std::string::npos)
            {
                continue;
            }

            try
            {
                int id = std::stoi(
                    line.substr(0, comma_position));

                last_id = std::max(last_id, id);
            }
            catch (...)
            {
                continue;
            }
        }

        return last_id;
    }


    // ============================================================
    // Start recording service
    // ============================================================

    void startRecording(
        const std::shared_ptr<std_srvs::srv::Trigger::Request>,
        std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
        if (recording_)
        {
            response->success = false;
            response->message = "Already recording.";
            return;
        }

        initializeCSV();

        scenario_id_++;
        sample_count_ = 0;

        initial_pose_set_ = false;
        initial_timestamp_ = 0.0;

        ground_truth_buffer_.clear();
        odometry_buffer_.clear();

        recording_ = true;

        response->success = true;
        response->message =
            "Recording started. Scenario ID: " +
            std::to_string(scenario_id_);

        RCLCPP_INFO(
            this->get_logger(),
            "Recording started. Scenario ID: %d",
            scenario_id_);
    }


    // ============================================================
    // Stop recording service
    // ============================================================

    void stopRecording(
        const std::shared_ptr<std_srvs::srv::Trigger::Request>,
        std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
        if (!recording_)
        {
            response->success = false;
            response->message = "Not recording.";
            return;
        }

        recording_ = false;

        ground_truth_buffer_.clear();
        odometry_buffer_.clear();

        response->success = true;
        response->message =
            "Recording stopped. Samples collected: " +
            std::to_string(sample_count_);

        RCLCPP_INFO(
            this->get_logger(),
            "Recording stopped. Scenario %d collected %d samples.",
            scenario_id_,
            sample_count_);
    }
};


// ================================================================
// Main
// ================================================================

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);

    rclcpp::NodeOptions options;

    options.parameter_overrides({
        rclcpp::Parameter("use_sim_time", true)
    });

    auto node = std::make_shared<DataCollectorNode>(options);

    rclcpp::spin(node);

    rclcpp::shutdown();

    return 0;
}