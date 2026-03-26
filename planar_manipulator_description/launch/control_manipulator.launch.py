import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
import xacro

def generate_launch_description():
    pkg_name = 'planar_manipulator_description'
    pkg_share = get_package_share_directory(pkg_name)
    
    # Parse the URDF
    xacro_file = os.path.join(pkg_share, 'urdf', 'planar_manipulator.urdf.xacro')
    robot_description_xml = xacro.process_file(xacro_file).toxml()
    robot_description = {'robot_description': robot_description_xml}

    controller_config = os.path.join(pkg_share, 'config', 'controllers.yaml')
    rviz_config_file = os.path.join(pkg_share, 'rviz', 'planar_manipulator.rviz')

    # Robot State Publisher
    rsp_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[robot_description]
    )

    # Controller Manager
    controller_manager_node = Node(
        package='controller_manager',
        executable='ros2_control_node',
        parameters=[robot_description, controller_config],
        output='screen'
    )

    # Spawn the Joint State Broadcaster
    jsb_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster', '--controller-manager', '/controller_manager'],
    )

    # Spawn the Custom Neural Upscaler
    ai_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['neural_upscaler', '--controller-manager', '/controller_manager'],
    )

    # RViz2
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_config_file],
        output='screen'
    )

    return LaunchDescription([
        rsp_node,
        controller_manager_node,
        jsb_spawner,
        ai_controller_spawner,
        rviz_node
    ])