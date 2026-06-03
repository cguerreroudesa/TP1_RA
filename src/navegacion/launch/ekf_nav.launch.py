"""
Launch file: corre nav_node + ekf_node juntos.

Uso:
  ros2 launch navegacion nav_ekf.launch.py

Con topics custom:
  ros2 launch navegacion nav_ekf.launch.py imu_topic:=/tb4_0/imu odom_topic:=/tb4_0/odom gt_topic:=/tb4_0/ground_truth
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    # Argumentos configurables desde la terminal
    imu_arg = DeclareLaunchArgument('imu_topic', default_value='/imu')
    odom_arg = DeclareLaunchArgument('odom_topic', default_value='/odom')
    gt_arg = DeclareLaunchArgument('gt_topic', default_value='/ground_truth')

    # nav_node: dead reckoning con IMU (para comparar)
    nav_node = Node(
        package='navegacion',
        executable='nav_node',
        name='nav_node',
        output='screen',
        remappings=[('/imu', LaunchConfiguration('imu_topic'))]
    )

    # ekf_node: fusión odometría + corrección
    ekf_node = Node(
        package='navegacion',
        executable='ekf_node',
        name='ekf_node',
        output='screen',
        remappings=[
            ('/odom', LaunchConfiguration('odom_topic')),
            ('/ground_truth', LaunchConfiguration('gt_topic'))
        ]
    )

    return LaunchDescription([
        imu_arg,
        odom_arg,
        gt_arg,
        nav_node,
        ekf_node,
    ])