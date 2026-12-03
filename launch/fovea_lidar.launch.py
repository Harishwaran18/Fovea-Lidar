"""Launch the Fovea-Lidar ROS 2 bridge.

Usage:
    ros2 launch launch/fovea_lidar.launch.py
    ros2 launch launch/fovea_lidar.launch.py config:=/abs/path/realtime_ros2.yaml
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration


def generate_launch_description() -> LaunchDescription:
    config = LaunchConfiguration("config")
    return LaunchDescription(
        [
            DeclareLaunchArgument("config", default_value="configs/realtime_ros2.yaml"),
            ExecuteProcess(
                cmd=["fovea-lidar", "ros2", "--config", config],
                output="screen",
            ),
        ]
    )
