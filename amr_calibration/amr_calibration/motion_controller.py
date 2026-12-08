#!/usr/bin/env python3

import math
import time

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import TransformStamped, Twist


class MotionController(Node):

    def __init__(self):
        super().__init__('amr_motion_controller')

        # --------------------------------------------------
        # Parameters
        # --------------------------------------------------

        self.declare_parameter('cmd_vel_topic', '/cmd_vel_out')
        self.declare_parameter('ground_truth_topic', '/robot/ground_truth')

        self.declare_parameter('control_frequency', 20.0)
        self.declare_parameter('startup_timeout', 5.0)
        self.declare_parameter('sensor_timeout', 0.5)
        self.declare_parameter('max_execution_time', 60.0)

        self.declare_parameter('position_tolerance', 0.0)
        self.declare_parameter('angle_tolerance', 0.0)

        self.declare_parameter('scenario_type', 'straight')
        self.declare_parameter('distance', 3.0)
        self.declare_parameter('angle', 6.283185)
        self.declare_parameter('radius', 1.0)
        self.declare_parameter('linear_velocity', 0.15)
        self.declare_parameter('angular_velocity', 0.3)
        self.declare_parameter('direction', 'left')

        self.cmd_vel_topic = self.get_parameter(
            'cmd_vel_topic'
        ).value

        self.ground_truth_topic = self.get_parameter(
            'ground_truth_topic'
        ).value

        self.control_frequency = float(
            self.get_parameter('control_frequency').value
        )

        self.startup_timeout = float(
            self.get_parameter('startup_timeout').value
        )

        self.sensor_timeout = float(
            self.get_parameter('sensor_timeout').value
        )

        self.max_execution_time = float(
            self.get_parameter('max_execution_time').value
        )

        self.position_tolerance = float(
            self.get_parameter('position_tolerance').value
        )

        self.angle_tolerance = float(
            self.get_parameter('angle_tolerance').value
        )

        self.scenario_type = self.get_parameter(
            'scenario_type'
        ).value

        self.distance = float(
            self.get_parameter('distance').value
        )

        self.angle = float(
            self.get_parameter('angle').value
        )

        self.radius = float(
            self.get_parameter('radius').value
        )

        self.linear_velocity = abs(float(
            self.get_parameter('linear_velocity').value
        ))

        self.angular_velocity = abs(float(
            self.get_parameter('angular_velocity').value
        ))

        self.direction = self.get_parameter('direction').value

        # --------------------------------------------------
        # Validate configuration
        # --------------------------------------------------

        if self.control_frequency <= 0.0:
            raise ValueError('control_frequency must be positive')

        if self.startup_timeout <= 0.0:
            raise ValueError('startup_timeout must be positive')

        if self.sensor_timeout <= 0.0:
            raise ValueError('sensor_timeout must be positive')

        if self.max_execution_time <= 0.0:
            raise ValueError('max_execution_time must be positive')

        if self.position_tolerance < 0.0:
            raise ValueError('position_tolerance cannot be negative')

        if self.angle_tolerance < 0.0:
            raise ValueError('angle_tolerance cannot be negative')

        if self.scenario_type not in (
            'straight',
            'rotation',
            'circular'
        ):
            raise ValueError(
                'scenario_type must be straight, rotation, or circular'
            )

        if self.scenario_type == 'straight':

            if self.distance == 0.0:
                raise ValueError('distance cannot be zero')

            if self.linear_velocity <= 0.0:
                raise ValueError('linear_velocity must be positive')

        if self.scenario_type == 'rotation':

            if self.angle == 0.0:
                raise ValueError('angle cannot be zero')

            if self.angular_velocity <= 0.0:
                raise ValueError('angular_velocity must be positive')

        if self.scenario_type == 'circular':

            if self.radius <= 0.0:
                raise ValueError('radius must be positive')

            if self.angle <= 0.0:
                raise ValueError('circular angle must be positive')

            if self.direction not in ('left', 'right'):
                raise ValueError('direction must be left or right')

            if self.linear_velocity <= 0.0:
                raise ValueError('linear_velocity must be positive')

        # --------------------------------------------------
        # ROS interfaces
        # --------------------------------------------------

        self.cmd_vel_pub = self.create_publisher(
            Twist,
            self.cmd_vel_topic,
            10
        )

        self.ground_truth_sub = self.create_subscription(
            TransformStamped,
            self.ground_truth_topic,
            self.ground_truth_callback,
            10
        )

        # --------------------------------------------------
        # Robot state
        # --------------------------------------------------

        self.gt_received = False
        self.last_gt_time = None

        self.initialized = False
        self.finished = False
        self.success = False

        self.initial_x = 0.0
        self.initial_y = 0.0
        self.initial_yaw = 0.0

        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0

        self.previous_yaw = None
        self.accumulated_yaw = 0.0

        self.start_time = None

        # Time when the controller process starts.
        # Used only for the first ground-truth message.
        self.node_start_time = time.monotonic()

        # --------------------------------------------------
        # Control timer
        # --------------------------------------------------

        timer_period = 1.0 / self.control_frequency

        self.timer = self.create_timer(
            timer_period,
            self.control_loop
        )

        self.get_logger().info(
            f'Motion controller initialized: {self.scenario_type}'
        )

        self.get_logger().info(
            f'Publishing velocity commands to: {self.cmd_vel_topic}'
        )

        self.get_logger().info(
            f'Waiting for ground truth on: {self.ground_truth_topic}'
        )

        self.get_logger().info(
            f'Startup timeout: {self.startup_timeout:.1f} seconds'
        )

        self.get_logger().info(
            f'Sensor timeout: {self.sensor_timeout:.1f} seconds'
        )

    # ======================================================
    # Ground-truth callback
    # ======================================================

    def ground_truth_callback(self, msg):

        if self.finished:
            return

        transform = msg.transform

        self.current_x = transform.translation.x
        self.current_y = transform.translation.y

        q = transform.rotation

        # Quaternion to yaw
        self.current_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

        self.last_gt_time = time.monotonic()
        self.gt_received = True

        # Initialize the experiment from the first valid pose
        if not self.initialized:

            self.initial_x = self.current_x
            self.initial_y = self.current_y
            self.initial_yaw = self.current_yaw

            self.previous_yaw = self.current_yaw
            self.accumulated_yaw = 0.0

            self.start_time = time.monotonic()
            self.initialized = True

            self.get_logger().info(
                'Initial ground-truth pose received. Starting scenario.'
            )

            return

        # Accumulate yaw changes without the +/- pi discontinuity
        yaw_difference = math.atan2(
            math.sin(self.current_yaw - self.previous_yaw),
            math.cos(self.current_yaw - self.previous_yaw)
        )

        self.accumulated_yaw += yaw_difference
        self.previous_yaw = self.current_yaw

    # ======================================================
    # Main control loop
    # ======================================================

    def control_loop(self):

        if self.finished:
            return

        # Wait for the first ground-truth message
        if not self.gt_received:

            self.publish_stop()

            elapsed_wait = time.monotonic() - self.node_start_time

            if elapsed_wait > self.startup_timeout:

                self.fail_scenario(
                    'No ground-truth message received. '
                    'Sensor startup timeout.'
                )

            return

        # Check ground-truth sensor timeout
        elapsed_since_gt = time.monotonic() - self.last_gt_time

        if elapsed_since_gt > self.sensor_timeout:

            self.fail_scenario(
                'Ground-truth sensor timeout'
            )

            return

        if not self.initialized:
            self.publish_stop()
            return

        # Check maximum execution time
        elapsed_time = time.monotonic() - self.start_time

        if elapsed_time > self.max_execution_time:

            self.fail_scenario(
                'Maximum execution time exceeded'
            )

            return

        # Execute selected scenario
        if self.scenario_type == 'straight':

            self.execute_straight()

        elif self.scenario_type == 'rotation':

            self.execute_rotation()

        elif self.scenario_type == 'circular':

            self.execute_circular()

    # ======================================================
    # Scenario 1: Straight movement
    # ======================================================

    def execute_straight(self):

        dx = self.current_x - self.initial_x
        dy = self.current_y - self.initial_y

        # Project displacement onto the initial heading
        progress = (
            dx * math.cos(self.initial_yaw)
            + dy * math.sin(self.initial_yaw)
        )

        target_distance = abs(self.distance)

        direction = 1.0 if self.distance > 0.0 else -1.0

        signed_progress = direction * progress

        remaining_distance = target_distance - signed_progress

        if remaining_distance <= self.position_tolerance:

            self.complete_scenario(
                'Straight movement completed. '
                f'Distance travelled: {progress:.3f} m'
            )

            return

        # Reduce speed as the robot approaches the target
        speed = min(
            self.linear_velocity,
            max(0.03, remaining_distance * 0.5)
        )

        cmd = Twist()
        cmd.linear.x = direction * speed

        self.cmd_vel_pub.publish(cmd)

    # ======================================================
    # Scenario 2: Rotation
    # ======================================================

    def execute_rotation(self):

        target_angle = abs(self.angle)

        direction = 1.0 if self.angle > 0.0 else -1.0

        signed_progress = direction * self.accumulated_yaw

        remaining_angle = target_angle - signed_progress

        if remaining_angle <= self.angle_tolerance:

            self.complete_scenario(
                'Rotation completed. '
                f'Angle travelled: {self.accumulated_yaw:.3f} rad'
            )

            return

        # Reduce angular speed near the target
        speed = min(
            self.angular_velocity,
            max(0.03, remaining_angle * 0.5)
        )

        cmd = Twist()
        cmd.angular.z = direction * speed

        self.cmd_vel_pub.publish(cmd)

    # ======================================================
    # Scenario 3: Circular movement
    # ======================================================

    def execute_circular(self):

        target_angle = self.angle

        direction = 1.0 if self.direction == 'left' else -1.0

        signed_progress = direction * self.accumulated_yaw

        remaining_angle = target_angle - signed_progress

        if remaining_angle <= self.angle_tolerance:

            self.complete_scenario(
                'Circular movement completed. '
                f'Angle travelled: {self.accumulated_yaw:.3f} rad'
            )

            return

        cmd = Twist()

        cmd.linear.x = self.linear_velocity

        cmd.angular.z = (
            direction * self.linear_velocity / self.radius
        )

        self.cmd_vel_pub.publish(cmd)

    # ======================================================
    # Stop and completion functions
    # ======================================================

    def publish_stop(self):

        cmd = Twist()

        self.cmd_vel_pub.publish(cmd)

    def complete_scenario(self, message):

        if self.finished:
            return

        self.publish_stop()

        self.finished = True
        self.success = True

        self.get_logger().info(message)
        self.get_logger().info('SCENARIO COMPLETED')

    def fail_scenario(self, message):

        if self.finished:
            return

        self.publish_stop()

        self.finished = True
        self.success = False

        self.get_logger().error(message)
        self.get_logger().error(
            'SCENARIO FAILED - ROBOT STOPPED'
        )

    # ======================================================
    # Node destruction
    # ======================================================

    def destroy_node(self):

        self.publish_stop()

        return super().destroy_node()


# ==========================================================
# Main
# ==========================================================

def main(args=None):

    rclpy.init(args=args)

    node = None
    exit_code = 0

    try:

        node = MotionController()

        # Process ROS callbacks until the scenario finishes.
        # Unlike rclpy.spin(), this loop exits when finished=True.
        while rclpy.ok() and not node.finished:

            rclpy.spin_once(
                node,
                timeout_sec=0.1
            )

        if node.success:

            exit_code = 0

        else:

            exit_code = 1

    except KeyboardInterrupt:

        if node is not None:
            node.get_logger().warning(
                'Keyboard interrupt received. Stopping robot.'
            )

        exit_code = 1

    except Exception as exc:

        if node is not None:
            node.get_logger().error(
                f'Motion controller exception: {exc}'
            )

        else:
            print(f'Motion controller initialization failed: {exc}')

        exit_code = 1

    finally:

        if node is not None:

            node.publish_stop()
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())