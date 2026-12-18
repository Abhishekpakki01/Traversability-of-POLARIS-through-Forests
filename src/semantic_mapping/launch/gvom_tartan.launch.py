"""LiDAR-only G-VOM-style mapping (ROS 2) on the TartanDrive meadow recording.

    ros2 launch semantic_mapping gvom_tartan.launch.py [rate:=0.5] [rviz:=false] [save_dir:=~/thesis_runs/gvom]

Plays the recording with its clock, publishes the recorded LiDAR mounting (vehicle -> velodyne_1,
identity in this recording) and runs gvom_node with config/gvom_tartan.yaml.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    shared = Path(get_package_share_directory('semantic_mapping'))
    bag = Path.home()/'thesis_data/tartan_drive_2_sample/down_meadows_moving_ros2'
    return LaunchDescription([
        DeclareLaunchArgument('bag', default_value=str(bag)),
        DeclareLaunchArgument('rate', default_value='1.0'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('save_dir', default_value=''),
        DeclareLaunchArgument('device', default_value='auto'),
        DeclareLaunchArgument('reliable', default_value='true', description='send lost LiDAR scans again'),
        Node(package='tf2_ros', executable='static_transform_publisher',
             arguments=['--frame-id', 'vehicle', '--child-frame-id', 'velodyne_1'],
             parameters=[{'use_sim_time': True}]),
        Node(package='semantic_mapping', executable='gvom_node.py', name='gvom', output='screen',
             parameters=[str(shared/'config/gvom_tartan.yaml'),
                         {'save_dir': LaunchConfiguration('save_dir'), 'device': LaunchConfiguration('device'),
                          'reliable_scans': ParameterValue(LaunchConfiguration('reliable'), value_type=bool)}]),
        Node(package='rviz2', executable='rviz2', parameters=[{'use_sim_time': True}],
             arguments=['-d', str(shared/'config/gvom.rviz')], condition=IfCondition(LaunchConfiguration('rviz'))),
        ExecuteProcess(cmd=['ros2', 'bag', 'play', LaunchConfiguration('bag'),
            '--clock', '--delay', '6', '--rate', LaunchConfiguration('rate'),
            '--read-ahead-queue-size', '100', '--disable-keyboard-controls',
            '--qos-profile-overrides-path', PythonExpression([
                "'", str(shared/'config'), "/tartan_playback_' + ('reliable_' if '", LaunchConfiguration('reliable'),
                "' == 'true' else '') + 'qos.yaml'"])], output='screen'),
    ])
