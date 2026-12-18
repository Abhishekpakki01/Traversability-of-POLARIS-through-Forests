"""Both mappers live on the same TartanDrive playback: LiDAR-only G-VOM and the camera-cone method.

    ros2 launch semantic_mapping compare_tartan.launch.py [rate:=0.1] [device:=cuda] \
        [save_dir:=~/thesis_runs/compare_1] [rviz:=false] [gvom:=true] [cone:=true]

One bag playback (with its clock) feeds:
  - ohm_occupancy_pose_node: OHM occupied voxels, 0.2 m, 20 m range, vehicle box removed
    (the same settings as the offline cone run of 16 Nov);
  - tartan_recorded_camera_adapter.py: the recorded camera and LiDAR mounting (TF) and the
    image with its intrinsics;
  - cone_semantic_node.py: camera classes on the visible OHM voxels (the cone method);
  - gvom_node.py: the LiDAR-only G-VOM-style maps (config/gvom_tartan.yaml).
With save_dir, the two nodes write to save_dir/cone and save_dir/gvom.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

VEHICLE_BOX = [-1.8, -1.6, -1.0, 0.4, 1.4, 0.4]   # vehicle frame, metres (self-returns)


def nodes(context):
    shared = Path(get_package_share_directory('semantic_mapping'))
    value = lambda name: LaunchConfiguration(name).perform(context)
    save = value('save_dir')
    save = Path(save).expanduser() if save else None
    sim = {'use_sim_time': True}
    reliable = value('reliable') == 'true'
    cloud = ('/os1_cloud_node/points', '/velodyne_1/velodyne_points')
    actions = [
        Node(package='semantic_mapping', executable='ohm_occupancy_pose_node', output='screen',
             parameters=[dict(sim, fixed_frame='sensor_init', base_frame='vehicle', resolution=0.2,
                              max_range=20.0, vehicle_box=VEHICLE_BOX,
                              reliable_scans=reliable)], remappings=[cloud]),
        Node(package='semantic_mapping', executable='tartan_recorded_camera_adapter.py', output='screen',
             parameters=[sim]),
    ]
    if value('cone') == 'true':
        actions.append(Node(package='semantic_mapping', executable='cone_semantic_node.py', name='cone_semantic',
            output='screen', parameters=[dict(sim, device=value('device'), save_every=int(value('save_every')),
                                              save_dir=str(save/'cone') if save else '')]))
    if value('gvom') == 'true':
        actions.append(Node(package='semantic_mapping', executable='gvom_node.py', name='gvom', output='screen',
            parameters=[str(shared/'config/gvom_tartan.yaml'),
                        dict(device=value('device'), reliable_scans=reliable, save_dir=str(save/'gvom') if save else '',
                             # wait for the next recorded pose: 0.1 s of recording at this playback rate
                             tf_timeout=max(0.2, 0.3/float(value('rate'))))]))
    return actions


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
        DeclareLaunchArgument('gvom', default_value='true'),
        DeclareLaunchArgument('cone', default_value='true'),
        DeclareLaunchArgument('save_every', default_value='3', description='cone: save the map every N images'),
        OpaqueFunction(function=nodes),
        Node(package='rviz2', executable='rviz2', parameters=[{'use_sim_time': True}],
             arguments=['-d', str(shared/'config/compare_tartan.rviz')], condition=IfCondition(LaunchConfiguration('rviz'))),
        ExecuteProcess(cmd=['ros2', 'bag', 'play', LaunchConfiguration('bag'),
            '--clock', '--delay', '8', '--rate', LaunchConfiguration('rate'),
            '--read-ahead-queue-size', '100', '--disable-keyboard-controls',
            '--qos-profile-overrides-path', PythonExpression([
                "'", str(shared/'config'), "/tartan_playback_' + ('reliable_' if '", LaunchConfiguration('reliable'),
                "' == 'true' else '') + 'qos.yaml'"])], output='screen'),
    ])
