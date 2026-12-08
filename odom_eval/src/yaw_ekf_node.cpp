#include <cmath>
#include <functional>
#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"

#include "sensor_msgs/msg/imu.hpp"
#include "nav_msgs/msg/odometry.hpp"

#include "tf2/LinearMath/Quaternion.h"
#include "tf2/LinearMath/Matrix3x3.h"

class YawEKFNode : public rclcpp::Node
{
public:
    YawEKFNode()
    : Node("yaw_ekf_node")
    {
        // Parameters
        initial_yaw_ =
            declare_parameter<double>("initial_yaw", 0.0);

        initial_yaw_variance_ =
            declare_parameter<double>("initial_yaw_variance", 0.1);

        encoder_yaw_process_noise_ =
            declare_parameter<double>(
                "encoder_yaw_process_noise", 0.001);

        gyro_noise_variance_ =
            declare_parameter<double>("gyro_noise_variance", 0.001);

        initial_imu_yaw_variance_ =
            declare_parameter<double>(
                "initial_imu_yaw_variance", 0.01);

        position_variance_ =
            declare_parameter<double>("position_variance", 0.01);

        max_encoder_dt_ =
            declare_parameter<double>("max_encoder_dt", 0.2);

        imu_topic_ =
            declare_parameter<std::string>(
                "imu_topic", "/zed/zed_node/imu/data_raw");

        encoder_odom_topic_ =
            declare_parameter<std::string>(
                "encoder_odom_topic", "/wheel_encoder_odom");

        output_topic_ =
            declare_parameter<std::string>(
                "output_topic", "/yaw_ekf/odom");

        // Initialize state
        yaw_ = normalize_angle(initial_yaw_);
        yaw_variance_ = initial_yaw_variance_;

        x_ = 0.0;
        y_ = 0.0;

        imu_yaw_ = yaw_;
        imu_yaw_variance_ = initial_imu_yaw_variance_;

        gyro_z_ = 0.0;

        encoder_x_ = 0.0;
        encoder_y_ = 0.0;
        encoder_yaw_ = 0.0;

        encoder_linear_velocity_ = 0.0;
        encoder_angular_velocity_ = 0.0;

        last_imu_time_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
        last_encoder_time_ = rclcpp::Time(0, 0, RCL_ROS_TIME);

        last_imu_time_initialized_ = false;
        last_encoder_time_initialized_ = false;

        // Publisher
        odom_publisher_ =
            create_publisher<nav_msgs::msg::Odometry>(
                output_topic_, 10);

        // IMU subscriber
        imu_subscriber_ =
            create_subscription<sensor_msgs::msg::Imu>(
                imu_topic_,
                10,
                std::bind(
                    &YawEKFNode::imu_callback,
                    this,
                    std::placeholders::_1));

        // Encoder odometry subscriber
        encoder_odom_subscriber_ =
            create_subscription<nav_msgs::msg::Odometry>(
                encoder_odom_topic_,
                10,
                std::bind(
                    &YawEKFNode::encoder_odom_callback,
                    this,
                    std::placeholders::_1));

        RCLCPP_INFO(get_logger(), "Yaw estimator started.");
        RCLCPP_INFO(get_logger(), "Encoder is the motion model.");
        RCLCPP_INFO(get_logger(), "IMU gyro is the measurement.");
    }

private:

    // Normalize angle to [-pi, pi]
    double normalize_angle(double angle)
    {
        return std::atan2(
            std::sin(angle),
            std::cos(angle));
    }

    // Extract yaw from quaternion
    double quaternion_to_yaw(
        const geometry_msgs::msg::Quaternion & quaternion)
    {
        tf2::Quaternion q(
            quaternion.x,
            quaternion.y,
            quaternion.z,
            quaternion.w);

        tf2::Matrix3x3 rotation_matrix(q);

        double roll;
        double pitch;
        double yaw;

        rotation_matrix.getRPY(roll, pitch, yaw);

        return normalize_angle(yaw);
    }

    // Predict yaw and position using encoder odometry
    void encoder_odom_callback(
        const nav_msgs::msg::Odometry::SharedPtr msg)
    {
        const rclcpp::Time current_time(
            msg->header.stamp,
            get_clock()->get_clock_type());

        const double current_x =
            msg->pose.pose.position.x;

        const double current_y =
            msg->pose.pose.position.y;

        const double current_encoder_yaw =
            quaternion_to_yaw(
                msg->pose.pose.orientation);

        encoder_linear_velocity_ =
            msg->twist.twist.linear.x;

        encoder_angular_velocity_ =
            msg->twist.twist.angular.z;

        // Initialize encoder state
        if (!last_encoder_time_initialized_)
        {
            encoder_x_ = current_x;
            encoder_y_ = current_y;
            encoder_yaw_ = current_encoder_yaw;

            last_encoder_time_ = current_time;
            last_encoder_time_initialized_ = true;

            publish_odometry(current_time);
            return;
        }

        // Calculate encoder time difference
        const double dt =
            (current_time - last_encoder_time_).seconds();

        if (dt <= 0.0)
        {
            RCLCPP_WARN_THROTTLE(
                get_logger(),
                *get_clock(),
                2000,
                "Invalid encoder timestamp.");

            return;
        }

        // Calculate encoder pose increments
        const double delta_x_world =
            current_x - encoder_x_;

        const double delta_y_world =
            current_y - encoder_y_;

        const double delta_encoder_yaw =
            normalize_angle(
                current_encoder_yaw - encoder_yaw_);

        // Convert world displacement to robot-local displacement
        const double cos_encoder_yaw =
            std::cos(encoder_yaw_);

        const double sin_encoder_yaw =
            std::sin(encoder_yaw_);

        const double delta_x_local =
            cos_encoder_yaw * delta_x_world
            +
            sin_encoder_yaw * delta_y_world;

        const double delta_y_local =
            -sin_encoder_yaw * delta_x_world
            +
            cos_encoder_yaw * delta_y_world;

        // Save previous fused yaw
        const double previous_yaw = yaw_;

        // Encoder motion model predicts yaw
        yaw_ += delta_encoder_yaw;

        yaw_ = normalize_angle(yaw_);

        // Predict yaw covariance
        yaw_variance_ +=
            encoder_yaw_process_noise_ * dt;

        // Integrate position using fused yaw
        if (dt <= max_encoder_dt_)
        {
            const double midpoint_yaw =
                normalize_angle(
                    previous_yaw
                    +
                    0.5 * delta_encoder_yaw);

            const double cos_midpoint =
                std::cos(midpoint_yaw);

            const double sin_midpoint =
                std::sin(midpoint_yaw);

            x_ +=
                cos_midpoint * delta_x_local
                -
                sin_midpoint * delta_y_local;

            y_ +=
                sin_midpoint * delta_x_local
                +
                cos_midpoint * delta_y_local;
        }
        else
        {
            RCLCPP_WARN(
                get_logger(),
                "Encoder dt %.3f exceeds limit. "
                "Skipping position integration.",
                dt);
        }

        // Update previous encoder pose
        encoder_x_ = current_x;
        encoder_y_ = current_y;
        encoder_yaw_ = current_encoder_yaw;

        last_encoder_time_ = current_time;

        // Publish predicted state
        publish_odometry(current_time);
    }

    // Correct encoder-predicted yaw using IMU
    void imu_callback(
        const sensor_msgs::msg::Imu::SharedPtr msg)
    {
        const rclcpp::Time current_time(
            msg->header.stamp,
            get_clock()->get_clock_type());

        gyro_z_ = msg->angular_velocity.z;

        // Initialize IMU integration
        if (!last_imu_time_initialized_)
        {
            imu_yaw_ = yaw_;

            imu_yaw_variance_ =
                initial_imu_yaw_variance_;

            last_imu_time_ = current_time;
            last_imu_time_initialized_ = true;

            publish_odometry(current_time);
            return;
        }

        // Calculate IMU time difference
        const double dt =
            (current_time - last_imu_time_).seconds();

        if (dt <= 0.0)
        {
            RCLCPP_WARN_THROTTLE(
                get_logger(),
                *get_clock(),
                2000,
                "Invalid IMU timestamp.");

            return;
        }

        last_imu_time_ = current_time;

        // Integrate gyro to obtain yaw measurement
        imu_yaw_ += gyro_z_ * dt;

        imu_yaw_ = normalize_angle(imu_yaw_);

        // Propagate IMU yaw uncertainty
        imu_yaw_variance_ +=
            gyro_noise_variance_ * dt * dt;

        // Measurement update
        const double innovation =
            normalize_angle(imu_yaw_ - yaw_);

        const double innovation_variance =
            yaw_variance_ + imu_yaw_variance_;

        const double kalman_gain =
            yaw_variance_ / innovation_variance;

        yaw_ += kalman_gain * innovation;

        yaw_ = normalize_angle(yaw_);

        // Update covariance
        yaw_variance_ *= (1.0 - kalman_gain);

        // Publish corrected state
        publish_odometry(current_time);
    }

    // Publish estimated odometry
    void publish_odometry(
        const rclcpp::Time & event_time)
    {
        nav_msgs::msg::Odometry odom_msg;

        odom_msg.header.stamp = event_time;
        odom_msg.header.frame_id = "odom";
        odom_msg.child_frame_id = "base_link";

        // Position
        odom_msg.pose.pose.position.x = x_;
        odom_msg.pose.pose.position.y = y_;
        odom_msg.pose.pose.position.z = 0.0;

        // Orientation
        tf2::Quaternion quaternion;

        quaternion.setRPY(
            0.0,
            0.0,
            yaw_);

        odom_msg.pose.pose.orientation.x =
            quaternion.x();

        odom_msg.pose.pose.orientation.y =
            quaternion.y();

        odom_msg.pose.pose.orientation.z =
            quaternion.z();

        odom_msg.pose.pose.orientation.w =
            quaternion.w();

        // Velocity
        odom_msg.twist.twist.linear.x =
            encoder_linear_velocity_;

        odom_msg.twist.twist.angular.z =
            encoder_angular_velocity_;

        // Pose covariance
        odom_msg.pose.covariance[0] =
            position_variance_;

        odom_msg.pose.covariance[7] =
            position_variance_;

        odom_msg.pose.covariance[14] = 1e6;
        odom_msg.pose.covariance[21] = 1e6;
        odom_msg.pose.covariance[28] = 1e6;

        odom_msg.pose.covariance[35] =
            yaw_variance_;

        // Twist covariance
        odom_msg.twist.covariance[0] = 0.01;
        odom_msg.twist.covariance[7] = 1e6;
        odom_msg.twist.covariance[14] = 1e6;
        odom_msg.twist.covariance[21] = 1e6;
        odom_msg.twist.covariance[28] = 1e6;
        odom_msg.twist.covariance[35] = 0.01;

        odom_publisher_->publish(odom_msg);
    }

    // Parameters
    double initial_yaw_;
    double initial_yaw_variance_;

    double encoder_yaw_process_noise_;
    double gyro_noise_variance_;
    double initial_imu_yaw_variance_;

    double position_variance_;
    double max_encoder_dt_;

    std::string imu_topic_;
    std::string encoder_odom_topic_;
    std::string output_topic_;

    // Estimated state
    double yaw_;
    double yaw_variance_;

    // Integrated position
    double x_;
    double y_;

    // IMU integration
    double imu_yaw_;
    double imu_yaw_variance_;
    double gyro_z_;

    rclcpp::Time last_imu_time_;
    bool last_imu_time_initialized_;

    // Encoder pose
    double encoder_x_;
    double encoder_y_;
    double encoder_yaw_;

    double encoder_linear_velocity_;
    double encoder_angular_velocity_;

    rclcpp::Time last_encoder_time_;
    bool last_encoder_time_initialized_;

    // ROS interfaces
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr
        imu_subscriber_;

    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr
        encoder_odom_subscriber_;

    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr
        odom_publisher_;
};

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);

    rclcpp::spin(
        std::make_shared<YawEKFNode>());

    rclcpp::shutdown();

    return 0;
}