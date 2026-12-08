#!/usr/bin/env python3

import csv
import math
import os
from collections import deque

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import JointState
from geometry_msgs.msg import TransformStamped
from std_srvs.srv import Trigger


class CalibrationDataCollector(Node):

    def __init__(self):
        super().__init__('calibration_data_collector')

        # --------------------------------------------------
        # Parameters
        # --------------------------------------------------

        self.declare_parameter('joint_states_topic', '/joint_states')
        self.declare_parameter('ground_truth_topic', '/robot/ground_truth')
        self.declare_parameter('sync_tolerance', 0.02)
        self.declare_parameter(
            'output_file',
            os.path.expanduser('~/amr_ws/calibration_data.csv')
        )

        self.joint_topic = self.get_parameter(
            'joint_states_topic'
        ).value

        self.gt_topic = self.get_parameter(
            'ground_truth_topic'
        ).value

        self.sync_tolerance = float(
            self.get_parameter('sync_tolerance').value
        )

        output_file = os.path.expanduser(
            self.get_parameter('output_file').value
        )

        # --------------------------------------------------
        # Joint names
        # --------------------------------------------------

        self.left_joint = 'drivewhl_l_joint'
        self.right_joint = 'drivewhl_r_joint'

        # --------------------------------------------------
        # Message buffers
        # --------------------------------------------------

        self.joint_buffer = deque(maxlen=1000)
        self.gt_buffer = deque(maxlen=1000)

        # --------------------------------------------------
        # Recording state
        # --------------------------------------------------

        self.recording = False
        self.baseline_initialized = False

        self.scenario_id = 0
        self.scenario_sample_count = 0
        self.total_sample_count = 0

        # --------------------------------------------------
        # Initial pose baseline
        # --------------------------------------------------

        self.initial_x = 0.0
        self.initial_y = 0.0
        self.initial_z = 0.0
        self.initial_yaw = 0.0

        # Wheel position baselines
        self.initial_left_position = 0.0
        self.initial_right_position = 0.0

        self.baseline_timestamp = None

        # Relative yaw tracking
        self.previous_yaw = None
        self.relative_yaw = 0.0

        # --------------------------------------------------
        # CSV file
        # --------------------------------------------------

        os.makedirs(
            os.path.dirname(output_file) or '.',
            exist_ok=True
        )

        self.csv_file = open(output_file, 'w', newline='')
        self.csv_writer = csv.writer(self.csv_file)

        self.csv_writer.writerow([
            'scenario_id',
            'timestamp',
            'relative_time',
            'joint_timestamp',
            'ground_truth_timestamp',
            'time_difference',
            'left_position',
            'right_position',
            'left_velocity',
            'right_velocity',
            'gt_x',
            'gt_y',
            'gt_z',
            'gt_yaw',
            'gt_qx',
            'gt_qy',
            'gt_qz',
            'gt_qw'
        ])

        # --------------------------------------------------
        # Subscribers
        # --------------------------------------------------

        self.joint_sub = self.create_subscription(
            JointState,
            self.joint_topic,
            self.joint_callback,
            10
        )

        self.gt_sub = self.create_subscription(
            TransformStamped,
            self.gt_topic,
            self.gt_callback,
            10
        )

        # --------------------------------------------------
        # Services
        # --------------------------------------------------

        self.start_service = self.create_service(
            Trigger,
            '/amr_calibration/start_recording',
            self.start_recording_callback
        )

        self.stop_service = self.create_service(
            Trigger,
            '/amr_calibration/stop_recording',
            self.stop_recording_callback
        )

        self.status_service = self.create_service(
            Trigger,
            '/amr_calibration/recording_status',
            self.recording_status_callback
        )

        # --------------------------------------------------
        # Statistics
        # --------------------------------------------------

        self.get_logger().info(
            'Calibration data collector initialized.'
        )

        self.get_logger().info(
            f'Joint states: {self.joint_topic}'
        )

        self.get_logger().info(
            f'Ground truth: {self.gt_topic}'
        )

        self.get_logger().info(
            f'Output: {output_file}'
        )

        self.get_logger().info(
            'Waiting for start_recording service call.'
        )

    # ======================================================
    # Timestamp
    # ======================================================

    @staticmethod
    def get_timestamp(header):

        return (
            header.stamp.sec
            + header.stamp.nanosec * 1e-9
        )

    # ======================================================
    # Angle normalization
    # ======================================================

    @staticmethod
    def normalize_angle(angle):

        return math.atan2(
            math.sin(angle),
            math.cos(angle)
        )

    # ======================================================
    # Quaternion to yaw
    # ======================================================

    @staticmethod
    def quaternion_to_yaw(qx, qy, qz, qw):

        return math.atan2(
            2.0 * (qw * qz + qx * qy),
            1.0 - 2.0 * (qy * qy + qz * qz)
        )

    # ======================================================
    # Start recording service
    # ======================================================

    def start_recording_callback(self, request, response):

        if self.recording:

            response.success = False
            response.message = 'A recording session is already active.'

            return response

        self.scenario_id += 1
        self.scenario_sample_count = 0

        # Clear previous scenario data
        self.joint_buffer.clear()
        self.gt_buffer.clear()

        # Reset pose baseline
        self.baseline_initialized = False

        self.initial_x = 0.0
        self.initial_y = 0.0
        self.initial_z = 0.0
        self.initial_yaw = 0.0

        # Reset wheel baselines
        self.initial_left_position = 0.0
        self.initial_right_position = 0.0

        self.baseline_timestamp = None

        # Reset yaw tracking
        self.previous_yaw = None
        self.relative_yaw = 0.0

        self.recording = True

        response.success = True
        response.message = (
            f'Scenario {self.scenario_id} recording armed. '
            'Waiting for the first synchronized sensor sample.'
        )

        self.get_logger().info(response.message)

        return response

    # ======================================================
    # Recording status service
    # ======================================================

    def recording_status_callback(self, request, response):

        response.success = (
            self.recording and self.baseline_initialized
        )

        if not self.recording:

            response.message = 'No active recording session.'

        elif not self.baseline_initialized:

            response.message = 'Waiting for initial synchronized sample.'

        else:

            response.message = (
                f'Scenario {self.scenario_id} is recording.'
            )

        return response

    # ======================================================
    # Stop recording service
    # ======================================================

    def stop_recording_callback(self, request, response):

        if not self.recording:

            response.success = False
            response.message = 'No active recording session.'

            return response

        self.recording = False

        # Remove unmatched samples
        self.joint_buffer.clear()
        self.gt_buffer.clear()

        self.csv_file.flush()

        response.success = True
        response.message = (
            f'Scenario {self.scenario_id} stopped. '
            f'Samples collected: {self.scenario_sample_count}'
        )

        self.get_logger().info(response.message)

        return response

    # ======================================================
    # Joint-state callback
    # ======================================================

    def joint_callback(self, msg):

        if not self.recording:
            return

        timestamp = self.get_timestamp(msg.header)

        self.joint_buffer.append((timestamp, msg))

        self.synchronize_data()

    # ======================================================
    # Ground-truth callback
    # ======================================================

    def gt_callback(self, msg):

        if not self.recording:
            return

        timestamp = self.get_timestamp(msg.header)

        self.gt_buffer.append((timestamp, msg))

        self.synchronize_data()

    # ======================================================
    # Synchronize sensor messages
    # ======================================================

    def synchronize_data(self):

        while self.joint_buffer and self.gt_buffer:

            joint_time, joint_msg = self.joint_buffer[0]
            gt_time, gt_msg = self.gt_buffer[0]

            dt = abs(joint_time - gt_time)

            if dt <= self.sync_tolerance:

                self.joint_buffer.popleft()
                self.gt_buffer.popleft()

                self.save_sample(
                    joint_time,
                    gt_time,
                    joint_msg,
                    gt_msg
                )

            elif joint_time < gt_time:

                self.joint_buffer.popleft()

            else:

                self.gt_buffer.popleft()

    # ======================================================
    # Save synchronized sample
    # ======================================================

    def save_sample(
        self,
        joint_time,
        gt_time,
        joint_msg,
        gt_msg
    ):

        try:

            left_idx = joint_msg.name.index(self.left_joint)
            right_idx = joint_msg.name.index(self.right_joint)

            left_position = joint_msg.position[left_idx]
            right_position = joint_msg.position[right_idx]

            left_velocity = (
                joint_msg.velocity[left_idx]
                if len(joint_msg.velocity) > left_idx
                else 0.0
            )

            right_velocity = (
                joint_msg.velocity[right_idx]
                if len(joint_msg.velocity) > right_idx
                else 0.0
            )

        except (ValueError, IndexError):

            self.get_logger().warning(
                'Wheel joint data is missing.'
            )

            return

        # --------------------------------------------------
        # Extract ground-truth pose
        # --------------------------------------------------

        transform = gt_msg.transform

        x = transform.translation.x
        y = transform.translation.y
        z = transform.translation.z

        qx = transform.rotation.x
        qy = transform.rotation.y
        qz = transform.rotation.z
        qw = transform.rotation.w

        # Convert quaternion to yaw
        yaw = self.quaternion_to_yaw(
            qx, qy, qz, qw
        )

        timestamp = (joint_time + gt_time) / 2.0

        # --------------------------------------------------
        # Capture initial baseline
        # --------------------------------------------------

        if not self.baseline_initialized:

            self.initial_x = x
            self.initial_y = y
            self.initial_z = z

            self.initial_yaw = yaw

            self.initial_left_position = left_position
            self.initial_right_position = right_position

            self.baseline_timestamp = timestamp

            self.previous_yaw = yaw
            self.relative_yaw = 0.0

            self.baseline_initialized = True

            self.get_logger().info(
                f'Scenario {self.scenario_id}: '
                'Initial pose and wheel baselines captured.'
            )

            self.get_logger().info(
                f'Initial position: '
                f'x={self.initial_x:.4f}, '
                f'y={self.initial_y:.4f}, '
                f'z={self.initial_z:.4f}'
            )

            self.get_logger().info(
                f'Initial yaw: {self.initial_yaw:.4f} rad'
            )

        else:

            # Accumulate yaw changes without +/- pi discontinuity
            yaw_difference = self.normalize_angle(
                yaw - self.previous_yaw
            )

            self.relative_yaw += yaw_difference

            self.previous_yaw = yaw

        # --------------------------------------------------
        # Calculate relative time
        # --------------------------------------------------

        relative_time = timestamp - self.baseline_timestamp

        # --------------------------------------------------
        # Transform position into initial robot frame
        # --------------------------------------------------

        dx = x - self.initial_x
        dy = y - self.initial_y

        cos_initial_yaw = math.cos(self.initial_yaw)
        sin_initial_yaw = math.sin(self.initial_yaw)

        relative_x = (
            cos_initial_yaw * dx
            + sin_initial_yaw * dy
        )

        relative_y = (
            -sin_initial_yaw * dx
            + cos_initial_yaw * dy
        )

        relative_z = z - self.initial_z

        # --------------------------------------------------
        # Relative wheel positions
        # --------------------------------------------------

        relative_left_position = (
            left_position - self.initial_left_position
        )

        relative_right_position = (
            right_position - self.initial_right_position
        )

        # --------------------------------------------------
        # Save CSV row
        # --------------------------------------------------

        self.csv_writer.writerow([

            self.scenario_id,

            timestamp,
            relative_time,

            joint_time,
            gt_time,
            abs(joint_time - gt_time),

            relative_left_position,
            relative_right_position,

            left_velocity,
            right_velocity,

            relative_x,
            relative_y,
            relative_z,
            self.relative_yaw,

            qx,
            qy,
            qz,
            qw

        ])

        self.csv_file.flush()

        self.scenario_sample_count += 1
        self.total_sample_count += 1

        if self.scenario_sample_count % 100 == 0:

            self.get_logger().info(
                f'Scenario {self.scenario_id}: '
                f'{self.scenario_sample_count} samples collected.'
            )

    # ======================================================
    # Destroy node
    # ======================================================

    def destroy_node(self):

        self.recording = False

        if not self.csv_file.closed:

            self.csv_file.flush()
            self.csv_file.close()

        self.get_logger().info(
            f'Total collected samples: {self.total_sample_count}'
        )

        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = CalibrationDataCollector()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':

    main()
