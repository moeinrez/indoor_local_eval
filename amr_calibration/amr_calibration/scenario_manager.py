#!/usr/bin/env python3

import os
import subprocess
import time

import yaml
import rclpy

from rclpy.node import Node
from std_srvs.srv import Trigger


class ScenarioManager(Node):

    def __init__(self):
        super().__init__('scenario_manager')

        # --------------------------------------------------
        # Parameters
        # --------------------------------------------------

        default_config = os.path.expanduser(
            '~/amr_ws/src/amr_production/'
            'amr_calibration/config/scenarios.yaml'
        )

        self.declare_parameter('config_file', default_config)

        self.config_file = os.path.expanduser(
            self.get_parameter('config_file').value
        )

        # --------------------------------------------------
        # Load configuration
        # --------------------------------------------------

        with open(self.config_file, 'r') as file:
            config = yaml.safe_load(file)

        self.calibration_config = config['calibration']

        self.repetitions = int(
            self.calibration_config['repetitions']
        )

        self.scenarios = self.calibration_config['scenarios']

        self.settings = self.calibration_config['settings']

        self.cmd_vel_topic = self.calibration_config[
            'cmd_vel_topic'
        ]

        self.ground_truth_topic = self.calibration_config[
            'ground_truth_topic'
        ]

        # --------------------------------------------------
        # Service clients
        # --------------------------------------------------

        self.start_client = self.create_client(
            Trigger,
            '/amr_calibration/start_recording'
        )

        self.status_client = self.create_client(
            Trigger,
            '/amr_calibration/recording_status'
        )

        self.stop_client = self.create_client(
            Trigger,
            '/amr_calibration/stop_recording'
        )

        self.get_logger().info(
            'Scenario manager initialized.'
        )

        self.get_logger().info(
            f'Configuration: {self.config_file}'
        )

        self.get_logger().info(
            f'Repetitions: {self.repetitions}'
        )

        self.get_logger().info(
            f'Number of scenarios: {len(self.scenarios)}'
        )

    # ======================================================
    # Call ROS service
    # ======================================================

    def call_service(self, client, service_name):

        if not client.wait_for_service(timeout_sec=5.0):

            raise RuntimeError(
                f'Service unavailable: {service_name}'
            )

        request = Trigger.Request()

        future = client.call_async(request)

        rclpy.spin_until_future_complete(
            self,
            future,
            timeout_sec=5.0
        )

        if not future.done():

            raise RuntimeError(
                f'Service call timed out: {service_name}'
            )

        response = future.result()

        if response is None:

            raise RuntimeError(
                f'No response from: {service_name}'
            )

        return response

    # ======================================================
    # Wait for collector baseline
    # ======================================================

    def wait_for_recording_ready(self, timeout=10.0):

        self.get_logger().info(
            'Waiting for synchronized sensor baseline...'
        )

        start_time = time.monotonic()

        while time.monotonic() - start_time < timeout:

            response = self.call_service(
                self.status_client,
                '/amr_calibration/recording_status'
            )

            if response.success:

                self.get_logger().info(
                    response.message
                )

                return True

            if response.message == 'No active recording session.':

                raise RuntimeError(
                    'Collector recording session was lost.'
                )

            time.sleep(0.2)

        raise RuntimeError(
            'Timed out waiting for collector baseline.'
        )

    # ======================================================
    # Start recording
    # ======================================================

    def start_recording(self):

        response = self.call_service(
            self.start_client,
            '/amr_calibration/start_recording'
        )

        if not response.success:

            raise RuntimeError(response.message)

        self.get_logger().info(response.message)

        self.wait_for_recording_ready()

    # ======================================================
    # Stop recording
    # ======================================================

    def stop_recording(self):

        response = self.call_service(
            self.stop_client,
            '/amr_calibration/stop_recording'
        )

        if not response.success:

            raise RuntimeError(response.message)

        self.get_logger().info(response.message)

    # ======================================================
    # Build motion controller command
    # ======================================================

    def build_motion_command(self, scenario):

        parameters = {
            'scenario_type': scenario['type'],

            'cmd_vel_topic': self.cmd_vel_topic,

            'ground_truth_topic': self.ground_truth_topic,

            'control_frequency':
                self.settings['control_frequency'],

            'position_tolerance':
                self.settings['position_tolerance'],

            'angle_tolerance':
                self.settings['angle_tolerance'],

            'sensor_timeout':
                self.settings['sensor_timeout'],

            'max_execution_time':
                self.settings['max_execution_time'],
        }

        # Scenario-specific parameters
        for key in [
            'distance',
            'angle',
            'radius',
            'linear_velocity',
            'angular_velocity',
            'direction'
        ]:

            if key in scenario:
                parameters[key] = scenario[key]

        command = [
            'ros2',
            'run',
            'amr_calibration',
            'motion_controller',
            '--ros-args'
        ]

        for key, value in parameters.items():

            command.extend([
                '-p',
                f'{key}:={value}'
            ])

        return command

    # ======================================================
    # Execute one scenario
    # ======================================================

    def execute_scenario(self, scenario, repetition):

        name = scenario['name']

        self.get_logger().info(
            '----------------------------------------'
        )

        self.get_logger().info(
            f'Starting scenario: {name}'
        )

        self.get_logger().info(
            f'Repetition: {repetition}/{self.repetitions}'
        )

        recording_started = False

        try:

            # Start collector
            self.start_recording()

            recording_started = True

            # Build motion command
            command = self.build_motion_command(scenario)

            self.get_logger().info(
                'Starting motion controller...'
            )

            self.get_logger().info(
                ' '.join(command)
            )

            # Execute motion controller
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )

            try:

                output, _ = process.communicate(
                    timeout=float(
                        self.settings['max_execution_time']
                    ) + 15.0
                )

            except subprocess.TimeoutExpired:

                process.kill()
                output, _ = process.communicate()

                raise RuntimeError(
                    f'Motion controller timed out: {name}'
                )

            # Display controller output
            if output:

                for line in output.splitlines():

                    self.get_logger().info(
                        f'[MotionController] {line}'
                    )

            if process.returncode != 0:

                raise RuntimeError(
                    f'Motion controller exited with code '
                    f'{process.returncode}'
                )

            # Check controller completion message
            if 'SCENARIO COMPLETED' not in output:

                raise RuntimeError(
                    'Motion controller exited without '
                    'confirming successful scenario completion.'
                )

            self.get_logger().info(
                f'Scenario {name} completed successfully.'
            )

            # Allow robot to settle before stopping recording
            settling_time = float(
                self.settings.get('settling_time', 0.0)
            )

            if settling_time > 0:

                self.get_logger().info(
                    f'Waiting {settling_time:.1f} seconds '
                    'for robot to settle...'
                )

                time.sleep(settling_time)

        finally:

            if recording_started:

                self.stop_recording()

    # ======================================================
    # Execute complete calibration
    # ======================================================

    def run_calibration(self):

        total = self.repetitions * len(self.scenarios)

        completed = 0

        self.get_logger().info(
            '========================================'
        )

        self.get_logger().info(
            'STARTING CALIBRATION EXPERIMENTS'
        )

        self.get_logger().info(
            f'Total experiments: {total}'
        )

        self.get_logger().info(
            '========================================'
        )

        try:

            for repetition in range(1, self.repetitions + 1):

                for scenario in self.scenarios:

                    self.execute_scenario(
                        scenario,
                        repetition
                    )

                    completed += 1

                    self.get_logger().info(
                        f'Progress: {completed}/{total}'
                    )

            self.get_logger().info(
                '========================================'
            )

            self.get_logger().info(
                'ALL CALIBRATION EXPERIMENTS COMPLETED'
            )

            self.get_logger().info(
                f'Completed experiments: {completed}/{total}'
            )

            self.get_logger().info(
                '========================================'
            )

        except Exception as error:

            self.get_logger().error(
                f'CALIBRATION ABORTED: {error}'
            )

            raise


def main(args=None):

    rclpy.init(args=args)

    node = ScenarioManager()

    try:

        node.run_calibration()

    except KeyboardInterrupt:

        node.get_logger().warning(
            'Calibration interrupted by user.'
        )

    except Exception as error:

        node.get_logger().error(
            str(error)
        )

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':

    main()