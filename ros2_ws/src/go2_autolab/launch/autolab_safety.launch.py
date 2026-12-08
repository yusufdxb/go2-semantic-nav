"""MOSAIC GO2 safety/motion layer for the autonomous lab runner, without mosaic_node or GROOT.

Starts, from the installed MOSAIC packages and with the parameter files and values that
mosaic_ros/launch/mosaic_system.launch.py (cand/1207 a93bdec05) gives them:
  go2_bridge_node (shield inside), mosaic_guardian, mosaic_posture, go2_state_relay_node
  (/odom, /go2/lidar/points), pointcloud_to_laserscan (/scan), plus go2_autolab
  primitive_server. Not started: mosaic_node, mosaic_tts, VLM, voice, Nav2, SLAM, BT runner.

dry_run (default true) reaches the bridge, the guardian's StopMove fallback and the server's
expect_dry_run check, exactly as in the MOSAIC launch. Nothing of MOSAIC is copied here.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# mosaic_system.launch.py:73-81 (values, not code: the bridge must attest the guardian's
# authority topic and the come_here owner, and the measured posture API ids)
AUTHORITY_TOPIC = '/mosaic/motion_authority'
BRIDGE_PARAMS = {'motion_authority_topic': AUTHORITY_TOPIC, 'motion_authority_name': 'come_here',
                 'sit_api_id': 1005, 'stand_api_id': 1006}


def _share(pkg, *parts):
    return os.path.join(get_package_share_directory(pkg), *parts)


def generate_launch_description():
    dry = LaunchConfiguration('dry_run')
    as_bool = lambda s: ParameterValue(s, value_type=bool)  # noqa: E731
    return LaunchDescription([
        DeclareLaunchArgument('dry_run', default_value='true',
                              description='true: Sport requests go to a dry-run topic, the '
                                          'robot never moves'),
        DeclareLaunchArgument('geofence_m', default_value='2.5'),
        DeclareLaunchArgument('enable_nav_goal', default_value='false'),
        DeclareLaunchArgument('guardian_expiry_s', default_value='0.4'),
        DeclareLaunchArgument('scan_min_height', default_value='-0.22'),  # standing posture

        Node(package='mosaic_go2_bridge', executable='mosaic_go2_bridge', name='go2_bridge_node',
             output='screen',
             parameters=[_share('mosaic_go2_bridge', 'config', 'bridge.yaml'),
                         {'dry_run': as_bool(dry), 'shield_fence': False,
                          'enable_pitch_command': False, 'pitch_nose_up_sign': -1.0,
                          **BRIDGE_PARAMS}]),
        Node(package='mosaic_guard', executable='mosaic_guardian', name='mosaic_guardian',
             output='screen', respawn=True, respawn_delay=0.5,
             parameters=[{'stop_nav2': False, 'stop_go2_estop': False,
                          'expiry_s': ParameterValue(LaunchConfiguration('guardian_expiry_s'),
                                                     value_type=float),
                          'stop_move_fallback': True,
                          'stop_move_dry_run': as_bool(dry),
                          'voice_reset': False}]),
        Node(package='mosaic_guard', executable='mosaic_posture', name='mosaic_posture',
             output='screen'),
        Node(package='mosaic_go2_state', executable='mosaic_go2_state_relay',
             name='go2_state_relay_node', output='screen',
             parameters=[_share('mosaic_go2_state', 'config', 'relay.yaml'),
                         {'require_map_frame': False, 'slam_gate': False,
                          'slam_gate_restart': False}]),
        Node(package='pointcloud_to_laserscan', executable='pointcloud_to_laserscan_node',
             name='pointcloud_to_laserscan', output='screen',
             parameters=[_share('mosaic_go2_state', 'config', 'pointcloud_to_laserscan.yaml'),
                         {'min_height': ParameterValue(LaunchConfiguration('scan_min_height'),
                                                       value_type=float)}],
             remappings=[('cloud_in', '/go2/lidar/points'), ('scan', '/scan')]),
        Node(package='go2_autolab', executable='primitive_server',
             name='autolab_primitive_server', output='screen',
             # on shutdown the server cancels the active request and releases the lease
             # (worst case: remaining deadline + 6 s cancel + 6 s release); launch's default
             # 5 s before SIGTERM would cut that short. A kill still fails safe: the lease
             # stops and the guardian fires.
             sigterm_timeout='60', sigkill_timeout='10',
             parameters=[{'geofence_m': ParameterValue(LaunchConfiguration('geofence_m'),
                                                       value_type=float),
                          'enable_nav_goal': as_bool(LaunchConfiguration('enable_nav_goal')),
                          'expect_dry_run': ParameterValue(dry, value_type=str)}]),
    ])
