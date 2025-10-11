from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    static_tf_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_transform_base_link_to_d415',
        arguments=[
            '-0.408', '-0.280', '0.395',           # Translation: X Y Z
            '-0.112', '0.111', '0.215', '0.210',   # Quaternion: x y z w
            'base_link',                           # Parent frame
            'D415_color_optical_frame'                            # Child frame
        ],
        output='screen',
    )

    return LaunchDescription([static_tf_node])
