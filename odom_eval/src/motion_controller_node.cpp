#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include "rclcpp/rclcpp.hpp"

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"

#include "std_srvs/srv/trigger.hpp"


class MotionControllerNode : public rclcpp::Node
{
public:

    MotionControllerNode()
    : Node("motion_controller_node")
    {
        // Parameters

        ground_truth_topic_ =
            declare_parameter("ground_truth_topic", "/robot/ground_truth");

        cmd_vel_topic_ =
            declare_parameter("cmd_vel_topic", "/cmd_vel_out");

        control_frequency_ =
            declare_parameter("control_frequency", 20.0);

        position_tolerance_ =
            declare_parameter("position_tolerance", 0.03);

        angle_tolerance_ =
            declare_parameter("angle_tolerance", 0.03);

        sensor_timeout_ =
            declare_parameter("sensor_timeout", 0.5);

        max_execution_time_ =
            declare_parameter("max_execution_time", 120.0);


        // Motion parameters

        declare_parameter("scenario_type", "straight");
        declare_parameter("distance", 1.0);
        declare_parameter("angle", 1.570796);
        declare_parameter("linear_velocity", 0.15);
        declare_parameter("angular_velocity", 0.3);
        declare_parameter("radius", 1.0);
        declare_parameter("direction", "left");


        // Validate controller parameters

        if (!std::isfinite(control_frequency_) ||
            !std::isfinite(position_tolerance_) ||
            !std::isfinite(angle_tolerance_) ||
            !std::isfinite(sensor_timeout_) ||
            !std::isfinite(max_execution_time_) ||
            control_frequency_ <= 0.0 ||
            position_tolerance_ <= 0.0 ||
            angle_tolerance_ <= 0.0 ||
            sensor_timeout_ <= 0.0 ||
            max_execution_time_ <= 0.0)
        {
            throw std::invalid_argument(
                "Invalid motion controller parameters.");
        }


        // Publisher

        cmd_vel_publisher_ =
            create_publisher<geometry_msgs::msg::Twist>(
                cmd_vel_topic_, 10);


        // Ground truth subscriber

        ground_truth_subscriber_ =
            create_subscription<geometry_msgs::msg::TransformStamped>(
                ground_truth_topic_,
                rclcpp::SensorDataQoS(),
                std::bind(
                    &MotionControllerNode::groundTruthCallback,
                    this,
                    std::placeholders::_1));


        // Start motion service

        start_service_ =
            create_service<std_srvs::srv::Trigger>(
                "/odom_eval/start_motion",
                std::bind(
                    &MotionControllerNode::startMotion,
                    this,
                    std::placeholders::_1,
                    std::placeholders::_2));


        // Stop motion service

        stop_service_ =
            create_service<std_srvs::srv::Trigger>(
                "/odom_eval/stop_motion",
                std::bind(
                    &MotionControllerNode::stopMotion,
                    this,
                    std::placeholders::_1,
                    std::placeholders::_2));


        // Motion status service

        status_service_ =
            create_service<std_srvs::srv::Trigger>(
                "/odom_eval/motion_status",
                std::bind(
                    &MotionControllerNode::motionStatus,
                    this,
                    std::placeholders::_1,
                    std::placeholders::_2));


        // Control timer

        const auto period = std::chrono::duration<double>(
            1.0 / control_frequency_);

        control_timer_ = create_wall_timer(
            std::chrono::duration_cast<std::chrono::nanoseconds>(period),
            std::bind(
                &MotionControllerNode::controlLoop,
                this));


        RCLCPP_INFO(get_logger(), "Motion controller initialized.");

        RCLCPP_INFO(
            get_logger(),
            "Ground truth topic: %s",
            ground_truth_topic_.c_str());

        RCLCPP_INFO(
            get_logger(),
            "Command topic: %s",
            cmd_vel_topic_.c_str());
    }


private:

    // --------------------------------------------------
    // Ground truth callback
    // --------------------------------------------------

    void groundTruthCallback(
        const geometry_msgs::msg::TransformStamped::SharedPtr msg)
    {
        current_x_ = msg->transform.translation.x;
        current_y_ = msg->transform.translation.y;

        const auto & q = msg->transform.rotation;

        current_yaw_ = std::atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z));

        last_ground_truth_time_ = now();

        have_ground_truth_ = true;
    }


    // --------------------------------------------------
    // Start motion service
    // --------------------------------------------------

    void startMotion(
        const std::shared_ptr<std_srvs::srv::Trigger::Request>,
        std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
        if (motion_active_) {
            response->success = false;
            response->message = "A motion is already active.";
            return;
        }

        if (!have_ground_truth_) {
            response->success = false;
            response->message = "No ground truth received yet.";
            return;
        }

        if ((now() - last_ground_truth_time_).seconds() > sensor_timeout_) {
            response->success = false;
            response->message = "Ground truth data is outdated.";
            return;
        }


        // Read motion parameters

        motion_type_ = get_parameter("scenario_type").as_string();

        target_distance_ = get_parameter("distance").as_double();
        target_angle_ = get_parameter("angle").as_double();

        linear_velocity_ =
            get_parameter("linear_velocity").as_double();

        angular_velocity_ =
            get_parameter("angular_velocity").as_double();

        radius_ = get_parameter("radius").as_double();

        direction_ = get_parameter("direction").as_string();


        // Validate motion type

        if (motion_type_ != "straight" &&
            motion_type_ != "rotation" &&
            motion_type_ != "circular")
        {
            response->success = false;
            response->message = "Unsupported motion type.";
            return;
        }


        // Validate numerical parameters

        if (!std::isfinite(target_distance_) ||
            !std::isfinite(target_angle_) ||
            !std::isfinite(linear_velocity_) ||
            !std::isfinite(angular_velocity_) ||
            !std::isfinite(radius_))
        {
            response->success = false;
            response->message = "Motion parameters must be finite.";
            return;
        }


        // Validate straight motion

        if (motion_type_ == "straight" &&
            (target_distance_ == 0.0 ||
             linear_velocity_ <= 0.0))
        {
            response->success = false;
            response->message = "Invalid straight motion parameters.";
            return;
        }


        // Validate rotation

        if (motion_type_ == "rotation" &&
            (target_angle_ == 0.0 ||
             angular_velocity_ <= 0.0))
        {
            response->success = false;
            response->message = "Invalid rotation parameters.";
            return;
        }


        // Validate circular motion

        if (motion_type_ == "circular" &&
            (target_angle_ == 0.0 ||
             radius_ <= 0.0 ||
             linear_velocity_ <= 0.0 ||
             (direction_ != "left" && direction_ != "right")))
        {
            response->success = false;
            response->message = "Invalid circular motion parameters.";
            return;
        }


        // Capture initial pose

        initial_x_ = current_x_;
        initial_y_ = current_y_;
        initial_yaw_ = current_yaw_;

        previous_yaw_ = current_yaw_;

        accumulated_angle_ = 0.0;
        wrong_direction_time_ = 0.0;

        last_progress_log_time_ = now();

        motion_start_time_ = now();
        last_control_time_ = now();

        motion_active_ = true;
        motion_status_ = "running";

        response->success = true;
        response->message = "Motion started.";

        RCLCPP_INFO(
            get_logger(),
            "Starting %s motion.",
            motion_type_.c_str());


        // Circular motion diagnostics

        if (motion_type_ == "circular") {

            const double expected_angular_velocity =
                linear_velocity_ / radius_;

            const double expected_duration =
                std::abs(target_angle_) /
                expected_angular_velocity;

            RCLCPP_INFO(
                get_logger(),
                "Circular motion: radius=%.3f m, "
                "v=%.3f m/s, expected |w|=%.3f rad/s, "
                "target angle=%.3f rad, "
                "estimated duration=%.2f s, timeout=%.2f s",
                radius_,
                linear_velocity_,
                expected_angular_velocity,
                std::abs(target_angle_),
                expected_duration,
                max_execution_time_);
        }
    }


    // --------------------------------------------------
    // Stop motion service
    // --------------------------------------------------

    void stopMotion(
        const std::shared_ptr<std_srvs::srv::Trigger::Request>,
        std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
        if (!motion_active_) {
            response->success = false;
            response->message = "No active motion.";
            return;
        }

        finishMotion(
            "Motion stopped manually.",
            "stopped");

        response->success = true;
        response->message = "Motion stopped.";
    }


    // --------------------------------------------------
    // Motion status service
    // --------------------------------------------------

    void motionStatus(
        const std::shared_ptr<std_srvs::srv::Trigger::Request>,
        std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
        response->success = motion_active_;
        response->message = motion_status_;
    }


    // --------------------------------------------------
    // Control loop
    // --------------------------------------------------

    void controlLoop()
    {
        if (!motion_active_) {
            return;
        }

        const rclcpp::Time current_time = now();


        // Sensor timeout check

        if ((current_time - last_ground_truth_time_).seconds() >
            sensor_timeout_)
        {
            finishMotion(
                "Failed: ground truth timeout.",
                "failed");

            return;
        }


        // Execution timeout check

        const double elapsed_time =
            (current_time - motion_start_time_).seconds();

        if (elapsed_time > max_execution_time_) {

            finishMotion(
                "Failed: maximum execution time exceeded.",
                "failed");

            return;
        }


        const double dt =
            std::max(
                0.0,
                (current_time - last_control_time_).seconds());

        last_control_time_ = current_time;

        geometry_msgs::msg::Twist cmd;


        // --------------------------------------------------
        // Straight motion
        // --------------------------------------------------

        if (motion_type_ == "straight") {

            const double dx = current_x_ - initial_x_;
            const double dy = current_y_ - initial_y_;

            const double traveled_distance =
                dx * std::cos(initial_yaw_) +
                dy * std::sin(initial_yaw_);

            if ((target_distance_ > 0.0 &&
                 traveled_distance >=
                 target_distance_ - position_tolerance_) ||

                (target_distance_ < 0.0 &&
                 traveled_distance <=
                 target_distance_ + position_tolerance_))
            {
                finishMotion(
                    "Straight motion completed.",
                    "completed");

                return;
            }

            cmd.linear.x =
                std::copysign(linear_velocity_, target_distance_);
        }


        // --------------------------------------------------
        // Rotation and circular motion
        // --------------------------------------------------

        else if (motion_type_ == "rotation" ||
                 motion_type_ == "circular") {

            const double yaw_difference =
                normalizeAngle(current_yaw_ - previous_yaw_);

            previous_yaw_ = current_yaw_;

            accumulated_angle_ += yaw_difference;


            // --------------------------------------------------
            // Rotation
            // --------------------------------------------------

            if (motion_type_ == "rotation") {

                if ((target_angle_ > 0.0 &&
                     accumulated_angle_ >=
                     target_angle_ - angle_tolerance_) ||

                    (target_angle_ < 0.0 &&
                     accumulated_angle_ <=
                     target_angle_ + angle_tolerance_))
                {
                    finishMotion(
                        "Rotation completed.",
                        "completed");

                    return;
                }

                cmd.angular.z =
                    std::copysign(
                        angular_velocity_,
                        target_angle_);
            }


            // --------------------------------------------------
            // Circular motion
            // --------------------------------------------------

            else {

                const double direction_sign =
                    (direction_ == "left") ? 1.0 : -1.0;

                const double directed_angle =
                    direction_sign * accumulated_angle_;

                const double target =
                    std::abs(target_angle_);


                // Detect wrong rotation direction

                if (directed_angle < -angle_tolerance_) {
                    wrong_direction_time_ += dt;
                }
                else {
                    wrong_direction_time_ = 0.0;
                }

                if (wrong_direction_time_ >
                    wrong_direction_timeout_)
                {
                    finishMotion(
                        "Failed: robot is rotating in the wrong direction.",
                        "failed");

                    return;
                }


                // Check circular motion completion

                if (directed_angle >= target - angle_tolerance_) {

                    finishMotion(
                        "Circular motion completed.",
                        "completed");

                    return;
                }


                // Log angular progress periodically

                if ((current_time - last_progress_log_time_).seconds()
                    >= progress_log_period_)
                {
                    last_progress_log_time_ = current_time;

                    RCLCPP_INFO(
                        get_logger(),
                        "Circular progress: %.3f / %.3f rad "
                        "(%.1f%%), elapsed=%.1f s",
                        directed_angle,
                        target,
                        100.0 * std::clamp(
                            directed_angle / target,
                            0.0,
                            1.0),
                        elapsed_time);
                }


                // Circular velocity command

                cmd.linear.x = linear_velocity_;

                cmd.angular.z =
                    direction_sign * linear_velocity_ / radius_;
            }
        }


        cmd_vel_publisher_->publish(cmd);
    }


    // --------------------------------------------------
    // Finish motion
    // --------------------------------------------------

    void finishMotion(
        const std::string & message,
        const std::string & status)
    {
        motion_active_ = false;
        motion_status_ = status;

        publishZeroVelocity();

        const double dx = current_x_ - initial_x_;
        const double dy = current_y_ - initial_y_;

        const double displacement =
            std::hypot(dx, dy);

        RCLCPP_INFO(
            get_logger(),
            "%s",
            message.c_str());

        RCLCPP_INFO(
            get_logger(),
            "Final relative position: dx=%.3f m, "
            "dy=%.3f m, displacement=%.3f m",
            dx,
            dy,
            displacement);

        RCLCPP_INFO(
            get_logger(),
            "Accumulated yaw change: %.3f rad (%.2f deg)",
            accumulated_angle_,
            accumulated_angle_ * 180.0 / 3.14159265358979323846);

        RCLCPP_INFO(
            get_logger(),
            "Elapsed time: %.2f s",
            (now() - motion_start_time_).seconds());
    }


    // --------------------------------------------------
    // Publish zero velocity
    // --------------------------------------------------

    void publishZeroVelocity()
    {
        geometry_msgs::msg::Twist cmd;

        cmd_vel_publisher_->publish(cmd);
    }


    // --------------------------------------------------
    // Normalize angle
    // --------------------------------------------------

    double normalizeAngle(double angle)
    {
        constexpr double PI = 3.14159265358979323846;

        while (angle > PI) {
            angle -= 2.0 * PI;
        }

        while (angle < -PI) {
            angle += 2.0 * PI;
        }

        return angle;
    }


    // --------------------------------------------------
    // Parameters
    // --------------------------------------------------

    std::string ground_truth_topic_;
    std::string cmd_vel_topic_;

    std::string motion_type_;
    std::string direction_;

    double control_frequency_;
    double position_tolerance_;
    double angle_tolerance_;
    double sensor_timeout_;
    double max_execution_time_;

    double target_distance_ = 0.0;
    double target_angle_ = 0.0;

    double linear_velocity_ = 0.0;
    double angular_velocity_ = 0.0;

    double radius_ = 0.0;

    // Wrong direction detection

    double wrong_direction_timeout_ = 1.0;
    double wrong_direction_time_ = 0.0;

    // Diagnostic logging

    double progress_log_period_ = 2.0;


    // --------------------------------------------------
    // Robot pose
    // --------------------------------------------------

    double current_x_ = 0.0;
    double current_y_ = 0.0;
    double current_yaw_ = 0.0;

    double initial_x_ = 0.0;
    double initial_y_ = 0.0;
    double initial_yaw_ = 0.0;

    double previous_yaw_ = 0.0;
    double accumulated_angle_ = 0.0;


    // --------------------------------------------------
    // State
    // --------------------------------------------------

    bool have_ground_truth_ = false;
    bool motion_active_ = false;

    std::string motion_status_ = "idle";

    rclcpp::Time last_ground_truth_time_{0, 0, RCL_ROS_TIME};
    rclcpp::Time motion_start_time_{0, 0, RCL_ROS_TIME};
    rclcpp::Time last_control_time_{0, 0, RCL_ROS_TIME};
    rclcpp::Time last_progress_log_time_{0, 0, RCL_ROS_TIME};


    // --------------------------------------------------
    // ROS interfaces
    // --------------------------------------------------

    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr
        cmd_vel_publisher_;

    rclcpp::Subscription<
        geometry_msgs::msg::TransformStamped>::SharedPtr
        ground_truth_subscriber_;

    rclcpp::Service<
        std_srvs::srv::Trigger>::SharedPtr start_service_;

    rclcpp::Service<
        std_srvs::srv::Trigger>::SharedPtr stop_service_;

    rclcpp::Service<
        std_srvs::srv::Trigger>::SharedPtr status_service_;

    rclcpp::TimerBase::SharedPtr control_timer_;
};


int main(int argc, char ** argv)
{
    rclcpp::init(argc, argv);

    rclcpp::spin(
        std::make_shared<MotionControllerNode>());

    rclcpp::shutdown();

    return 0;
}