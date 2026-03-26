import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
import xacro

def generate_launch_description():
    pkg_name = 'planar_manipulator_description'
    pkg_share = get_package_share_directory(pkg_name)
    
    # Parse the Xacro file into standard URDF XML
    xacro_file = os.path.join(pkg_share, 'urdf', 'planar_manipulator.urdf.xacro')
    robot_description_xml = xacro.process_file(xacro_file).toxml()

    # Node: Robot State Publisher (Broadcasts the TF tree)
    rsp_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description_xml}]
    )

    # Node: Joint State Publisher GUI (Manual sliders for testing)
    jsp_gui_node = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        output='screen'
    )

    # Node: RViz2
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        output='screen'
    )

    return LaunchDescription([
        rsp_node,
        jsp_gui_node,
        rviz_node
    ])