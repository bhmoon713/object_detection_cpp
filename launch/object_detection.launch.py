from launch import LaunchDescription
from launch_ros.actions import Node

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
import os

def generate_launch_description():
    rviz_config_path = os.path.join(
        get_package_share_directory('object_detection_cpp'),  # keep your existing RViz config package
        'rviz',
        'sensor_data.rviz'
    )

    # toggles (default: run C++ node, not Python)
    use_sim_time = LaunchConfiguration('use_sim_time')
    use_cpp = LaunchConfiguration('use_cpp')
    use_py = LaunchConfiguration('use_py')

    return LaunchDescription([
        # ---- args ----
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('use_cpp', default_value='true'),
        DeclareLaunchArgument('use_py', default_value='false'),

        # ---- your existing PYTHON node (optional) ----
        Node(
            package='object_detection',
            executable='object_detection',
            name='object_detection',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
            condition=IfCondition(use_py)
        ),

        # ---- NEW: C++ node with same I/O as your Python ----
        Node(
            package='object_detection_cpp',
            executable='object_detection_node',
            name='object_detection_node',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                # same topics/frames/thresholds as your Python code
                'input_topic': '/wrist_rgbd_depth_sensor/points',
                'surface_markers_topic': 'bench_markers',
                'surface_detected_topic': 'surface_detected',
                'object_markers_topic': 'object_markers',
                'object_detected_topic': 'object_detected',
                'target_frame': 'base_link',
                'plane.max_x_dist': 0.8,
                'plane.min_height': -0.76, # 0.3
                'plane.max_height': -0.74,
                'objects.max_x_dist': 0.8,
                'objects.min_height': -0.8,
                'objects.max_height': -0.7,
                'seg.plane_distance_threshold': 0.01,
                'cluster.tolerance': 0.02,
                'cluster.min_size': 100,
                'cluster.max_size': 500000,
            }],
            condition=IfCondition(use_cpp)
        ),

        # ---- RViz ----
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_config_path],
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}]
        )
    ])
