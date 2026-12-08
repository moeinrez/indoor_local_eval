#include <chrono>
#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "rclcpp/parameter_client.hpp"

#include "std_srvs/srv/trigger.hpp"
#include "rcl_interfaces/msg/set_parameters_result.hpp"

#include "ament_index_cpp/get_package_share_directory.hpp"

#include "yaml-cpp/yaml.h"

using namespace std::chrono_literals;

class ScenarioManagerNode : public rclcpp::Node
{
public:
    ScenarioManagerNode()
    : Node("scenario_manager_node")
    {
        config_file_ =
            ament_index_cpp::get_package_share_directory("odom_eval") +
            "/config/evaluation.yaml";

        loadConfiguration();

        parameter_client_ =
            std::make_shared<rclcpp::AsyncParametersClient>(
                this, "motion_controller_node");

        start_recording_client_ =
            create_client<std_srvs::srv::Trigger>(
                "/odom_eval/start_recording");

        stop_recording_client_ =
            create_client<std_srvs::srv::Trigger>(
                "/odom_eval/stop_recording");

        start_motion_client_ =
            create_client<std_srvs::srv::Trigger>(
                "/odom_eval/start_motion");

        stop_motion_client_ =
            create_client<std_srvs::srv::Trigger>(
                "/odom_eval/stop_motion");

        motion_status_client_ =
            create_client<std_srvs::srv::Trigger>(
                "/odom_eval/motion_status");

        timer_ = create_wall_timer(
            100ms,
            std::bind(&ScenarioManagerNode::timerCallback, this));

        RCLCPP_INFO(
            get_logger(),
            "Scenario Manager initialized.");

        RCLCPP_INFO(
            get_logger(),
            "Configuration: %s",
            config_file_.c_str());

        RCLCPP_INFO(
            get_logger(),
            "Total scenarios: %zu",
            scenarios_.size());

        RCLCPP_INFO(
            get_logger(),
            "Repetitions: %d",
            repetitions_);
    }

private:

    // ---------------------------------------------------------
    // Scenario structure
    // ---------------------------------------------------------

    struct Scenario
    {
        std::string name;
        std::string type;

        double distance = 0.0;
        double angle = 0.0;
        double radius = 1.0;

        double linear_velocity = 0.15;
        double angular_velocity = 0.3;

        std::string direction = "left";
    };

    // ---------------------------------------------------------
    // Manager states
    // ---------------------------------------------------------

    enum class State
    {
        WAIT_FOR_SERVICES,
        CONFIGURE_SCENARIO,
        WAIT_FOR_PARAMETERS,
        START_RECORDING,
        WAIT_FOR_RECORDING,
        BASELINE_WAIT,
        START_MOTION,
        WAIT_FOR_MOTION_START,
        MONITOR_MOTION,
        WAIT_FOR_MOTION_STATUS,
        STOP_RECORDING,
        WAIT_FOR_RECORDING_STOP,
        SETTLING,
        FINISHED,
        ERROR
    };

    State state_ = State::WAIT_FOR_SERVICES;

    // ---------------------------------------------------------
    // Configuration
    // ---------------------------------------------------------

    void loadConfiguration()
    {
        try
        {
            YAML::Node root = YAML::LoadFile(config_file_);

            YAML::Node evaluation = root["evaluation"];

            if (!evaluation)
            {
                throw std::runtime_error(
                    "Missing evaluation section in YAML.");
            }

            repetitions_ =
                evaluation["repetitions"].as<int>(1);

            if (repetitions_ < 1)
            {
                throw std::runtime_error(
                    "Repetitions must be at least 1.");
            }

            YAML::Node settings = evaluation["settings"];

            if (settings)
            {
                control_frequency_ =
                    settings["control_frequency"].as<double>(20.0);

                position_tolerance_ =
                    settings["position_tolerance"].as<double>(0.03);

                angle_tolerance_ =
                    settings["angle_tolerance"].as<double>(0.03);

                settling_time_ =
                    settings["settling_time"].as<double>(2.0);

                sensor_timeout_ =
                    settings["sensor_timeout"].as<double>(0.5);

                max_execution_time_ =
                    settings["max_execution_time"].as<double>(60.0);

                baseline_wait_time_ =
                    settings["baseline_wait_time"].as<double>(1.0);
            }

            if (control_frequency_ <= 0.0 ||
                position_tolerance_ <= 0.0 ||
                angle_tolerance_ <= 0.0 ||
                settling_time_ < 0.0 ||
                sensor_timeout_ <= 0.0 ||
                max_execution_time_ <= 0.0 ||
                baseline_wait_time_ < 0.0)
            {
                throw std::runtime_error(
                    "Invalid evaluation settings in YAML.");
            }

            YAML::Node scenario_list = evaluation["scenarios"];

            if (!scenario_list || !scenario_list.IsSequence())
            {
                throw std::runtime_error(
                    "Invalid or missing scenarios list.");
            }

            for (const auto & item : scenario_list)
            {
                Scenario scenario;

                scenario.name =
                    item["name"].as<std::string>();

                scenario.type =
                    item["type"].as<std::string>();

                scenario.distance =
                    item["distance"].as<double>(0.0);

                scenario.angle =
                    item["angle"].as<double>(0.0);

                scenario.radius =
                    item["radius"].as<double>(1.0);

                scenario.linear_velocity =
                    item["linear_velocity"].as<double>(0.15);

                scenario.angular_velocity =
                    item["angular_velocity"].as<double>(0.3);

                scenario.direction =
                    item["direction"].as<std::string>("left");

                if (scenario.name.empty())
                {
                    throw std::runtime_error(
                        "Scenario name cannot be empty.");
                }

                if (scenario.type != "straight" &&
                    scenario.type != "rotation" &&
                    scenario.type != "circular")
                {
                    throw std::runtime_error(
                        "Unsupported scenario type: " +
                        scenario.type);
                }

                if (scenario.linear_velocity <= 0.0 ||
                    scenario.angular_velocity <= 0.0)
                {
                    throw std::runtime_error(
                        "Scenario velocities must be positive.");
                }

                if (scenario.type == "straight" &&
                    scenario.distance == 0.0)
                {
                    throw std::runtime_error(
                        "Straight scenario distance cannot be zero.");
                }

                if (scenario.type == "rotation" &&
                    scenario.angle == 0.0)
                {
                    throw std::runtime_error(
                        "Rotation scenario angle cannot be zero.");
                }

                if (scenario.type == "circular")
                {
                    if (scenario.radius <= 0.0 ||
                        scenario.angle == 0.0)
                    {
                        throw std::runtime_error(
                            "Circular scenario requires a positive radius "
                            "and a non-zero angle.");
                    }

                    if (scenario.direction != "left" &&
                        scenario.direction != "right")
                    {
                        throw std::runtime_error(
                            "Circular direction must be left or right.");
                    }
                }

                scenarios_.push_back(scenario);
            }

            if (scenarios_.empty())
            {
                throw std::runtime_error(
                    "No scenarios found in configuration.");
            }
        }
        catch (const std::exception & e)
        {
            RCLCPP_FATAL(
                get_logger(),
                "Configuration error: %s",
                e.what());

            throw;
        }
    }

    // ---------------------------------------------------------
    // Check service availability
    // ---------------------------------------------------------

    bool servicesReady()
    {
        return
            parameter_client_->service_is_ready() &&
            start_recording_client_->service_is_ready() &&
            stop_recording_client_->service_is_ready() &&
            start_motion_client_->service_is_ready() &&
            stop_motion_client_->service_is_ready() &&
            motion_status_client_->service_is_ready();
    }

    // ---------------------------------------------------------
    // Configure motion controller parameters
    // ---------------------------------------------------------

    void configureScenario()
    {
        const Scenario & scenario = scenarios_[scenario_index_];

        std::vector<rclcpp::Parameter> parameters;

        parameters.emplace_back("scenario_type", scenario.type);

        parameters.emplace_back(
            "control_frequency", control_frequency_);

        parameters.emplace_back(
            "position_tolerance", position_tolerance_);

        parameters.emplace_back(
            "angle_tolerance", angle_tolerance_);

        parameters.emplace_back(
            "sensor_timeout", sensor_timeout_);

        parameters.emplace_back(
            "max_execution_time", max_execution_time_);

        if (scenario.type == "straight")
        {
            parameters.emplace_back(
                "distance", scenario.distance);

            parameters.emplace_back(
                "linear_velocity", scenario.linear_velocity);
        }
        else if (scenario.type == "rotation")
        {
            parameters.emplace_back(
                "angle", scenario.angle);

            parameters.emplace_back(
                "angular_velocity", scenario.angular_velocity);
        }
        else if (scenario.type == "circular")
        {
            parameters.emplace_back(
                "radius", scenario.radius);

            parameters.emplace_back(
                "angle", scenario.angle);

            parameters.emplace_back(
                "linear_velocity", scenario.linear_velocity);

            parameters.emplace_back(
                "direction", scenario.direction);
        }

        parameter_future_ =
            parameter_client_->set_parameters(parameters);

        RCLCPP_INFO(
            get_logger(),
            "Configuring scenario %s (%s)",
            scenario.name.c_str(),
            scenario.type.c_str());

        state_ = State::WAIT_FOR_PARAMETERS;
    }

    // ---------------------------------------------------------
    // Start and stop service requests
    // ---------------------------------------------------------

    void startRecording()
    {
        auto request =
            std::make_shared<std_srvs::srv::Trigger::Request>();

        recording_future_ =
            start_recording_client_->async_send_request(request).future.share();

        state_ = State::WAIT_FOR_RECORDING;
    }

    void startMotion()
    {
        auto request =
            std::make_shared<std_srvs::srv::Trigger::Request>();

        motion_future_ =
            start_motion_client_->async_send_request(request).future.share();

        state_ = State::WAIT_FOR_MOTION_START;
    }

    void stopRecording()
    {
        auto request =
            std::make_shared<std_srvs::srv::Trigger::Request>();

        stop_recording_future_ =
            stop_recording_client_->async_send_request(request).future.share();

        state_ = State::WAIT_FOR_RECORDING_STOP;
    }

    // ---------------------------------------------------------
    // Monitor motion status
    // ---------------------------------------------------------

    void checkMotionStatus()
    {
        auto request =
            std::make_shared<std_srvs::srv::Trigger::Request>();

        status_future_ =
            motion_status_client_->async_send_request(request).future.share();

        state_ = State::WAIT_FOR_MOTION_STATUS;
    }

    // ---------------------------------------------------------
    // Handle errors
    // ---------------------------------------------------------

    void handleError(const std::string & message)
    {
        RCLCPP_ERROR(
            get_logger(),
            "Experiment failed: %s",
            message.c_str());

        // Stop the motion controller if a motion may be active.
        if (motion_started_ && stop_motion_client_->service_is_ready())
        {
            auto request =
                std::make_shared<std_srvs::srv::Trigger::Request>();

            stop_motion_client_->async_send_request(request);
        }

        // Stop recording if it was started.
        if (recording_active_ && stop_recording_client_->service_is_ready())
        {
            auto request =
                std::make_shared<std_srvs::srv::Trigger::Request>();

            stop_recording_client_->async_send_request(request);
        }

        recording_active_ = false;
        motion_started_ = false;

        state_ = State::ERROR;
    }

    // ---------------------------------------------------------
    // Move to next scenario or repetition
    // ---------------------------------------------------------

    void advanceScenario()
    {
        scenario_index_++;

        if (scenario_index_ >= scenarios_.size())
        {
            scenario_index_ = 0;
            repetition_index_++;
        }

        if (repetition_index_ >= repetitions_)
        {
            state_ = State::FINISHED;

            RCLCPP_INFO(
                get_logger(),
                "All experiments completed successfully.");

            return;
        }

        state_ = State::CONFIGURE_SCENARIO;
    }

    // ---------------------------------------------------------
    // Main state machine
    // ---------------------------------------------------------

    void timerCallback()
    {
        switch (state_)
        {
            case State::WAIT_FOR_SERVICES:
            {
                if (servicesReady())
                {
                    RCLCPP_INFO(
                        get_logger(),
                        "All required services are available.");

                    state_ = State::CONFIGURE_SCENARIO;
                }

                break;
            }

            case State::CONFIGURE_SCENARIO:
            {
                const Scenario & scenario =
                    scenarios_[scenario_index_];

                RCLCPP_INFO(
                    get_logger(),
                    "Starting scenario %zu/%zu, repetition %d/%d: %s",
                    scenario_index_ + 1,
                    scenarios_.size(),
                    repetition_index_ + 1,
                    repetitions_,
                    scenario.name.c_str());

                configureScenario();

                break;
            }

            case State::WAIT_FOR_PARAMETERS:
            {
                if (parameter_future_.wait_for(0s) ==
                    std::future_status::ready)
                {
                    auto results = parameter_future_.get();

                    for (const auto & result : results)
                    {
                        if (!result.successful)
                        {
                            handleError(
                                "Failed to configure motion controller "
                                "parameters: " + result.reason);

                            return;
                        }
                    }

                    state_ = State::START_RECORDING;
                }

                break;
            }

            case State::START_RECORDING:
            {
                startRecording();
                break;
            }

            case State::WAIT_FOR_RECORDING:
            {
                if (recording_future_.wait_for(0s) ==
                    std::future_status::ready)
                {
                    auto response = recording_future_.get();

                    if (!response || !response->success)
                    {
                        handleError(
                            response ?
                            "Could not start data recording: " +
                            response->message :
                            "Empty response from start recording service.");

                        return;
                    }

                    recording_active_ = true;

                    RCLCPP_INFO(
                        get_logger(),
                        "Recording started. Waiting for baseline.");

                    deadline_ =
                        std::chrono::steady_clock::now() +
                        std::chrono::duration_cast<
                            std::chrono::steady_clock::duration>(
                                std::chrono::duration<double>(
                                    baseline_wait_time_));

                    state_ = State::BASELINE_WAIT;
                }

                break;
            }

            case State::BASELINE_WAIT:
            {
                if (std::chrono::steady_clock::now() >= deadline_)
                {
                    state_ = State::START_MOTION;
                }

                break;
            }

            case State::START_MOTION:
            {
                startMotion();
                break;
            }

            case State::WAIT_FOR_MOTION_START:
            {
                if (motion_future_.wait_for(0s) ==
                    std::future_status::ready)
                {
                    auto response = motion_future_.get();

                    if (!response || !response->success)
                    {
                        handleError(
                            response ?
                            "Could not start motion: " +
                            response->message :
                            "Empty response from start motion service.");

                        return;
                    }

                    motion_started_ = true;

                    deadline_ =
                        std::chrono::steady_clock::now() +
                        std::chrono::duration_cast<
                            std::chrono::steady_clock::duration>(
                                std::chrono::duration<double>(
                                    max_execution_time_ + 2.0));

                    RCLCPP_INFO(
                        get_logger(),
                        "Motion started.");

                    state_ = State::MONITOR_MOTION;
                }

                break;
            }

            case State::MONITOR_MOTION:
            {
                if (std::chrono::steady_clock::now() >= deadline_)
                {
                    handleError(
                        "Motion monitoring timeout.");

                    return;
                }

                checkMotionStatus();

                break;
            }

            case State::WAIT_FOR_MOTION_STATUS:
            {
                if (status_future_.wait_for(0s) ==
                    std::future_status::ready)
                {
                    auto response = status_future_.get();

                    if (!response)
                    {
                        handleError(
                            "Empty response from motion status service.");

                        return;
                    }

                    const std::string & status = response->message;

                    if (status == "running")
                    {
                        state_ = State::MONITOR_MOTION;
                    }
                    else if (status == "completed")
                    {
                        RCLCPP_INFO(
                            get_logger(),
                            "Motion completed successfully.");

                        motion_started_ = false;

                        state_ = State::STOP_RECORDING;
                    }
                    else
                    {
                        handleError(
                            "Motion ended with status: " + status);

                        return;
                    }
                }

                break;
            }

            case State::STOP_RECORDING:
            {
                stopRecording();
                break;
            }

            case State::WAIT_FOR_RECORDING_STOP:
            {
                if (stop_recording_future_.wait_for(0s) ==
                    std::future_status::ready)
                {
                    auto response = stop_recording_future_.get();

                    if (!response || !response->success)
                    {
                        handleError(
                            response ?
                            "Could not stop recording: " +
                            response->message :
                            "Empty response from stop recording service.");

                        return;
                    }

                    recording_active_ = false;

                    RCLCPP_INFO(
                        get_logger(),
                        "Recording stopped successfully.");

                    deadline_ =
                        std::chrono::steady_clock::now() +
                        std::chrono::duration_cast<
                            std::chrono::steady_clock::duration>(
                                std::chrono::duration<double>(
                                    settling_time_));

                    state_ = State::SETTLING;
                }

                break;
            }

            case State::SETTLING:
            {
                if (std::chrono::steady_clock::now() >= deadline_)
                {
                    advanceScenario();
                }

                break;
            }

            case State::FINISHED:
            {
                break;
            }

            case State::ERROR:
            {
                break;
            }
        }
    }

    // ---------------------------------------------------------
    // Members
    // ---------------------------------------------------------

    std::string config_file_;

    std::vector<Scenario> scenarios_;

    int repetitions_ = 1;

    std::size_t scenario_index_ = 0;
    int repetition_index_ = 0;

    double control_frequency_ = 20.0;
    double position_tolerance_ = 0.03;
    double angle_tolerance_ = 0.03;
    double settling_time_ = 2.0;
    double sensor_timeout_ = 0.5;
    double max_execution_time_ = 120.0;
    double baseline_wait_time_ = 1.0;

    bool recording_active_ = false;
    bool motion_started_ = false;

    std::chrono::steady_clock::time_point deadline_;

    rclcpp::TimerBase::SharedPtr timer_;

    std::shared_ptr<rclcpp::AsyncParametersClient>
        parameter_client_;

    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr
        start_recording_client_;

    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr
        stop_recording_client_;

    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr
        start_motion_client_;

    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr
        stop_motion_client_;

    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr
        motion_status_client_;

    std::shared_future<
        std::vector<rcl_interfaces::msg::SetParametersResult>>
        parameter_future_;

    rclcpp::Client<std_srvs::srv::Trigger>::SharedFuture
        recording_future_;

    rclcpp::Client<std_srvs::srv::Trigger>::SharedFuture
        motion_future_;

    rclcpp::Client<std_srvs::srv::Trigger>::SharedFuture
        status_future_;

    rclcpp::Client<std_srvs::srv::Trigger>::SharedFuture
        stop_recording_future_;
};

// -------------------------------------------------------------
// Main
// -------------------------------------------------------------

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);

    try
    {
        auto node =
            std::make_shared<ScenarioManagerNode>();

        rclcpp::spin(node);
    }
    catch (const std::exception & e)
    {
        RCLCPP_FATAL(
            rclcpp::get_logger("scenario_manager_node"),
            "Scenario Manager terminated: %s",
            e.what());
    }

    rclcpp::shutdown();

    return 0;
}
