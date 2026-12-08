
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include "rclcpp/rclcpp.hpp"

#include "sensor_msgs/msg/joint_state.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "std_srvs/srv/trigger.hpp"

#include "tf2/LinearMath/Quaternion.h"
#include "tf2_ros/transform_broadcaster.h"


class WheelOdometryNode : public rclcpp::Node
{
public:

    WheelOdometryNode()
    : Node(
        "wheel_odometry_node",
        rclcpp::NodeOptions().parameter_overrides(
            {rclcpp::Parameter("use_sim_time", true)}))
    {
        // --------------------------------------------------
        // Parameters
        // --------------------------------------------------

        wheel_radius_left_ =
            declare_parameter("wheel_radius_left", 0.09952846);

        wheel_radius_right_ =
            declare_parameter("wheel_radius_right", 0.09946077);

        wheel_separation_ =
            declare_parameter("wheel_separation", 0.46429912);

        odom_publish_rate_ =
            declare_parameter("odom_publish_rate", 100.0);

        left_joint_name_ =
            declare_parameter(
                "left_joint_name",
                "drivewhl_l_joint");

        right_joint_name_ =
            declare_parameter(
                "right_joint_name",
                "drivewhl_r_joint");

        odom_topic_ =
            declare_parameter(
                "odom_topic",
                "/wheel_encoder_odom");

        joint_states_topic_ =
            declare_parameter(
                "joint_states_topic",
                "/joint_states");

        odom_frame_ =
            declare_parameter(
                "odom_frame",
                "odom_encoder");

        base_frame_ =
            declare_parameter(
                "base_frame",
                "base_link");

        reset_service_name_ =
            declare_parameter(
                "reset_service_name",
                "/odom_eval/reset_odometry");


        // --------------------------------------------------
        // Validate parameters
        // --------------------------------------------------

        if (wheel_radius_left_ <= 0.0 ||
            wheel_radius_right_ <= 0.0 ||
            wheel_separation_ <= 0.0)
        {
            throw std::invalid_argument(
                "Wheel radii and wheel separation must be positive.");
        }

        if (!std::isfinite(odom_publish_rate_) ||
            odom_publish_rate_ <= 0.0)
        {
            throw std::invalid_argument(
                "Odometry publish rate must be positive and finite.");
        }


        // --------------------------------------------------
        // Odometry publisher
        // --------------------------------------------------

        odom_publisher_ =
            create_publisher<nav_msgs::msg::Odometry>(
                odom_topic_,
                10);


        // --------------------------------------------------
        // TF broadcaster
        // --------------------------------------------------

        tf_broadcaster_ =
            std::make_unique<tf2_ros::TransformBroadcaster>(*this);


        // --------------------------------------------------
        // Joint states subscriber
        // --------------------------------------------------

        joint_states_subscriber_ =
            create_subscription<sensor_msgs::msg::JointState>(
                joint_states_topic_,
                10,
                std::bind(
                    &WheelOdometryNode::jointStatesCallback,
                    this,
                    std::placeholders::_1));


        // --------------------------------------------------
        // Odometry reset service
        // --------------------------------------------------

        reset_service_ =
            create_service<std_srvs::srv::Trigger>(
                reset_service_name_,
                std::bind(
                    &WheelOdometryNode::resetOdometry,
                    this,
                    std::placeholders::_1,
                    std::placeholders::_2));


        // --------------------------------------------------
        // Odometry publishing timer
        // --------------------------------------------------

        const auto publish_period =
            std::chrono::duration<double>(
                1.0 / odom_publish_rate_);

        odom_timer_ =
            create_wall_timer(
                std::chrono::duration_cast<
                    std::chrono::nanoseconds>(
                        publish_period),
                std::bind(
                    &WheelOdometryNode::publishOdometryTimer,
                    this));


        // --------------------------------------------------
        // Initialization logs
        // --------------------------------------------------

        RCLCPP_INFO(
            get_logger(),
            "Wheel odometry node initialized.");

        RCLCPP_INFO(
            get_logger(),
            "Wheel radii: left=%.6f m, right=%.6f m",
            wheel_radius_left_,
            wheel_radius_right_);

        RCLCPP_INFO(
            get_logger(),
            "Wheel separation: %.6f m",
            wheel_separation_);

        RCLCPP_INFO(
            get_logger(),
            "Odometry publishing rate: %.2f Hz",
            odom_publish_rate_);

        RCLCPP_INFO(
            get_logger(),
            "Subscribing to: %s",
            joint_states_topic_.c_str());

        RCLCPP_INFO(
            get_logger(),
            "Publishing odometry to: %s",
            odom_topic_.c_str());

        RCLCPP_INFO(
            get_logger(),
            "Publishing TF: %s -> %s",
            odom_frame_.c_str(),
            base_frame_.c_str());

        RCLCPP_INFO(
            get_logger(),
            "Reset service available: %s",
            reset_service_name_.c_str());
    }


private:

    // ==================================================
    // Joint states callback
    // ==================================================

    void jointStatesCallback(
        const sensor_msgs::msg::JointState::SharedPtr msg)
    {
        // --------------------------------------------------
        // Find wheel joints by name
        // --------------------------------------------------

        int left_index = -1;
        int right_index = -1;

        for (size_t i = 0; i < msg->name.size(); ++i)
        {
            if (msg->name[i] == left_joint_name_)
            {
                left_index = static_cast<int>(i);
            }

            if (msg->name[i] == right_joint_name_)
            {
                right_index = static_cast<int>(i);
            }
        }

        if (left_index < 0 || right_index < 0)
        {
            RCLCPP_WARN_THROTTLE(
                get_logger(),
                *get_clock(),
                5000,
                "Wheel joints not found in JointState message.");

            return;
        }


        // --------------------------------------------------
        // Validate position array
        // --------------------------------------------------

        if (static_cast<size_t>(left_index) >=
                msg->position.size() ||
            static_cast<size_t>(right_index) >=
                msg->position.size())
        {
            RCLCPP_WARN_THROTTLE(
                get_logger(),
                *get_clock(),
                5000,
                "JointState position array is incomplete.");

            return;
        }


        // --------------------------------------------------
        // Read encoder positions
        // --------------------------------------------------

        const double left_position =
            msg->position[left_index];

        const double right_position =
            msg->position[right_index];

        if (!std::isfinite(left_position) ||
            !std::isfinite(right_position))
        {
            RCLCPP_WARN_THROTTLE(
                get_logger(),
                *get_clock(),
                5000,
                "Invalid wheel position measurement.");

            return;
        }


        // --------------------------------------------------
        // Get message timestamp
        // --------------------------------------------------

        rclcpp::Time current_time(
            0,
            0,
            get_clock()->get_clock_type());

        if (msg->header.stamp.sec != 0 ||
            msg->header.stamp.nanosec != 0)
        {
            current_time =
                rclcpp::Time(
                    msg->header.stamp,
                    get_clock()->get_clock_type());
        }
        else
        {
            current_time = get_clock()->now();
        }


        // --------------------------------------------------
        // Store latest valid encoder measurements
        // --------------------------------------------------

        latest_left_position_ = left_position;
        latest_right_position_ = right_position;

        latest_joint_state_time_ = current_time;

        have_joint_state_ = true;


        // --------------------------------------------------
        // Initialize encoder references
        // --------------------------------------------------

        if (!initialized_)
        {
            previous_left_position_ = left_position;
            previous_right_position_ = right_position;

            previous_time_ = current_time;

            initialized_ = true;

            latest_linear_velocity_ = 0.0;
            latest_angular_velocity_ = 0.0;

            RCLCPP_INFO(
                get_logger(),
                "Encoder odometry initialized.");

            return;
        }


        // --------------------------------------------------
        // Calculate elapsed time
        // --------------------------------------------------

        const double dt =
            (current_time - previous_time_).seconds();

        if (dt <= 0.0)
        {
            return;
        }


        // --------------------------------------------------
        // Calculate encoder increments
        // --------------------------------------------------

        const double delta_left =
            left_position - previous_left_position_;

        const double delta_right =
            right_position - previous_right_position_;


        // --------------------------------------------------
        // Convert wheel rotation into linear distance
        // --------------------------------------------------

        const double distance_left =
            wheel_radius_left_ * delta_left;

        const double distance_right =
            wheel_radius_right_ * delta_right;


        // --------------------------------------------------
        // Differential-drive kinematics
        // --------------------------------------------------

        const double delta_distance =
            (distance_left + distance_right) / 2.0;

        const double delta_yaw =
            (distance_right - distance_left) /
            wheel_separation_;


        // --------------------------------------------------
        // Midpoint integration
        // --------------------------------------------------

        const double midpoint_yaw =
            yaw_ + delta_yaw / 2.0;

        x_ += delta_distance * std::cos(midpoint_yaw);

        y_ += delta_distance * std::sin(midpoint_yaw);

        yaw_ += delta_yaw;


        // --------------------------------------------------
        // Calculate velocities
        // --------------------------------------------------

        latest_linear_velocity_ =
            delta_distance / dt;

        latest_angular_velocity_ =
            delta_yaw / dt;


        // --------------------------------------------------
        // Update previous encoder measurements
        // --------------------------------------------------

        previous_left_position_ = left_position;
        previous_right_position_ = right_position;

        previous_time_ = current_time;


        // --------------------------------------------------
        // IMPORTANT:
        // Do NOT publish here.
        //
        // The publishing timer publishes at 100 Hz.
        // Encoder integration still runs at the incoming
        // JointState frequency.
        // --------------------------------------------------
    }


    // ==================================================
    // Odometry publishing timer
    // ==================================================

    void publishOdometryTimer()
    {
        if (!initialized_)
        {
            return;
        }

        // Use the node clock for the publication timestamp.
        const rclcpp::Time publish_time =
            get_clock()->now();

        publishOdometry(
            publish_time,
            latest_linear_velocity_,
            latest_angular_velocity_);
    }


    // ==================================================
    // Odometry reset service
    // ==================================================

    void resetOdometry(
        const std::shared_ptr<
            std_srvs::srv::Trigger::Request> request,
        std::shared_ptr<
            std_srvs::srv::Trigger::Response> response)
    {
        (void)request;


        // --------------------------------------------------
        // Require valid encoder measurements
        // --------------------------------------------------

        if (!have_joint_state_)
        {
            response->success = false;

            response->message =
                "Reset failed: no valid JointState received yet.";

            RCLCPP_WARN(
                get_logger(),
                "%s",
                response->message.c_str());

            return;
        }


        // --------------------------------------------------
        // Reset estimated robot pose
        // --------------------------------------------------

        x_ = 0.0;
        y_ = 0.0;
        yaw_ = 0.0;


        // --------------------------------------------------
        // Reinitialize encoder references
        // --------------------------------------------------

        previous_left_position_ =
            latest_left_position_;

        previous_right_position_ =
            latest_right_position_;

        previous_time_ =
            latest_joint_state_time_;

        initialized_ = true;


        // --------------------------------------------------
        // Reset velocities
        // --------------------------------------------------

        latest_linear_velocity_ = 0.0;
        latest_angular_velocity_ = 0.0;


        // --------------------------------------------------
        // Publish reset state immediately
        // --------------------------------------------------

        publishOdometry(
            get_clock()->now(),
            0.0,
            0.0);


        // --------------------------------------------------
        // Service response
        // --------------------------------------------------

        response->success = true;

        response->message =
            "Wheel odometry successfully reset to zero.";

        RCLCPP_INFO(
            get_logger(),
            "Odometry reset completed: x=0, y=0, yaw=0.");
    }


    // ==================================================
    // Odometry and TF publisher
    // ==================================================

    void publishOdometry(
        const rclcpp::Time & stamp,
        const double linear_velocity,
        const double angular_velocity)
    {
        nav_msgs::msg::Odometry odom;

        odom.header.stamp = stamp;
        odom.header.frame_id = odom_frame_;
        odom.child_frame_id = base_frame_;


        // --------------------------------------------------
        // Position
        // --------------------------------------------------

        odom.pose.pose.position.x = x_;
        odom.pose.pose.position.y = y_;
        odom.pose.pose.position.z = 0.0;


        // --------------------------------------------------
        // Orientation
        // --------------------------------------------------

        tf2::Quaternion quaternion;

        quaternion.setRPY(
            0.0,
            0.0,
            yaw_);

        odom.pose.pose.orientation.x =
            quaternion.x();

        odom.pose.pose.orientation.y =
            quaternion.y();

        odom.pose.pose.orientation.z =
            quaternion.z();

        odom.pose.pose.orientation.w =
            quaternion.w();


        // --------------------------------------------------
        // Velocity
        // --------------------------------------------------

        odom.twist.twist.linear.x =
            linear_velocity;

        odom.twist.twist.linear.y =
            0.0;

        odom.twist.twist.linear.z =
            0.0;

        odom.twist.twist.angular.x =
            0.0;

        odom.twist.twist.angular.y =
            0.0;

        odom.twist.twist.angular.z =
            angular_velocity;


        // --------------------------------------------------
        // Pose covariance
        // --------------------------------------------------

        odom.pose.covariance[0] = 0.01;   // X
        odom.pose.covariance[7] = 0.01;   // Y
        odom.pose.covariance[35] = 0.02;  // Yaw


        // --------------------------------------------------
        // Twist covariance
        // --------------------------------------------------

        odom.twist.covariance[0] = 0.02;   // Linear X
        odom.twist.covariance[35] = 0.02;  // Angular Z


        // --------------------------------------------------
        // Publish odometry
        // --------------------------------------------------

        odom_publisher_->publish(odom);


        // --------------------------------------------------
        // Publish TF: odom_encoder -> base_link
        // --------------------------------------------------

        geometry_msgs::msg::TransformStamped transform;

        transform.header.stamp = stamp;

        transform.header.frame_id =
            odom_frame_;

        transform.child_frame_id =
            base_frame_;


        // Translation
        transform.transform.translation.x = x_;
        transform.transform.translation.y = y_;
        transform.transform.translation.z = 0.0;


        // Rotation
        transform.transform.rotation.x =
            quaternion.x();

        transform.transform.rotation.y =
            quaternion.y();

        transform.transform.rotation.z =
            quaternion.z();

        transform.transform.rotation.w =
            quaternion.w();


        // Broadcast TF
        tf_broadcaster_->sendTransform(transform);
    }


    // ==================================================
    // Parameters
    // ==================================================

    double wheel_radius_left_;
    double wheel_radius_right_;
    double wheel_separation_;

    double odom_publish_rate_;

    std::string left_joint_name_;
    std::string right_joint_name_;

    std::string odom_topic_;
    std::string joint_states_topic_;

    std::string odom_frame_;
    std::string base_frame_;

    std::string reset_service_name_;


    // ==================================================
    // ROS interfaces
    // ==================================================

    rclcpp::Subscription<
        sensor_msgs::msg::JointState>::SharedPtr
        joint_states_subscriber_;

    rclcpp::Publisher<
        nav_msgs::msg::Odometry>::SharedPtr
        odom_publisher_;

    rclcpp::Service<
        std_srvs::srv::Trigger>::SharedPtr
        reset_service_;

    rclcpp::TimerBase::SharedPtr
        odom_timer_;

    std::unique_ptr<
        tf2_ros::TransformBroadcaster>
        tf_broadcaster_;


    // ==================================================
    // Robot pose
    // ==================================================

    double x_ = 0.0;
    double y_ = 0.0;
    double yaw_ = 0.0;


    // ==================================================
    // Latest velocities
    // ==================================================

    double latest_linear_velocity_ = 0.0;
    double latest_angular_velocity_ = 0.0;


    // ==================================================
    // Previous encoder measurements
    // ==================================================

    double previous_left_position_ = 0.0;
    double previous_right_position_ = 0.0;

    rclcpp::Time previous_time_{
        0,
        0,
        RCL_ROS_TIME};


    // ==================================================
    // Latest encoder measurements
    // ==================================================

    double latest_left_position_ = 0.0;
    double latest_right_position_ = 0.0;

    rclcpp::Time latest_joint_state_time_{
        0,
        0,
        RCL_ROS_TIME};


    // ==================================================
    // State flags
    // ==================================================

    bool have_joint_state_ = false;
    bool initialized_ = false;
};


// ==================================================
// Main
// ==================================================

int main(int argc, char ** argv)
{
    rclcpp::init(argc, argv);

    rclcpp::spin(
        std::make_shared<WheelOdometryNode>());

    rclcpp::shutdown();

    return 0;
}
