import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('amr_groundtruth')

    arguments = [
        DeclareLaunchArgument(
            'params_file',
            default_value=os.path.join(share, 'config', 'localization.yaml')),
        DeclareLaunchArgument(
            'background_file', default_value='~/amr_ws/background.pcd'),
        # Pose of the SENSOR in the world: the model spawn pose plus the
        # <sensor><pose> offset (0 0 0.1) in stationary_lidar/model.sdf.
        DeclareLaunchArgument('lidar_x', default_value='-3.0'),
        DeclareLaunchArgument('lidar_y', default_value='0.0'),
        DeclareLaunchArgument('lidar_z', default_value='0.6'),
        DeclareLaunchArgument('lidar_roll', default_value='0.0'),
        DeclareLaunchArgument('lidar_pitch', default_value='0.0'),
        DeclareLaunchArgument('lidar_yaw', default_value='0.0'),
        DeclareLaunchArgument(
            'lidar_frame',
            default_value='livox_frame'),
        DeclareLaunchArgument('evaluate', default_value='true'),
        DeclareLaunchArgument(
            'csv_file', default_value='~/amr_ws/pose_evaluation.csv'),
    ]

    sensor_arguments = []
    for name in ('x', 'y', 'z', 'roll', 'pitch', 'yaw'):
        sensor_arguments += ['--' + name, LaunchConfiguration('lidar_' + name)]

    lidar_transform = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='lidar_static_transform',
        arguments=sensor_arguments + [
            '--frame-id', 'world',
            '--child-frame-id', LaunchConfiguration('lidar_frame'),
        ],
    )

    params = LaunchConfiguration('params_file')

    subtraction = Node(
        package='amr_groundtruth',
        executable='background_subtraction_node',
        parameters=[params, {
            'background_file': LaunchConfiguration('background_file'),
        }],
        output='screen',
    )

    detection = Node(
        package='amr_groundtruth',
        executable='cylinder_detection_node',
        parameters=[params],
        output='screen',
    )

    evaluation = Node(
        package='amr_groundtruth',
        executable='pose_evaluation_node',
        parameters=[params, {'csv_file': LaunchConfiguration('csv_file')}],
        output='screen',
        condition=IfCondition(LaunchConfiguration('evaluate')),
    )

    return LaunchDescription(
        arguments + [lidar_transform, subtraction, detection, evaluation])
