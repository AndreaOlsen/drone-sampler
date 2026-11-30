"""Controller demo: T_B drone pose + task-priority IK, scripted mission, no sampler_node.
   ros2 launch drone_sampler controller_demo.launch.py              # simple body
   ros2 launch drone_sampler controller_demo.launch.py body:=sjtu   # sjtu_drone mesh body
   ... arm:=6dof                                                    # 6-DOF arm + gripper
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def nodes(context):
    desc = get_package_share_directory("drone_description")
    me = get_package_share_directory("drone_sampler")
    body = LaunchConfiguration("body").perform(context)
    arm = LaunchConfiguration("arm").perform(context)
    config = LaunchConfiguration("config").perform(context) or \
        os.path.join(me, "config", "controller_6dof.yaml" if arm == "6dof" else "controller.yaml")
    urdf = xacro.process_file(os.path.join(desc, "urdf", "drone_sampler.urdf.xacro"),
                              mappings={"body": body, "arm": arm}).toxml()
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        Node(package="drone_sampler", executable="controller_demo", output="screen",
             parameters=[{"robot_description": urdf, "config": config}]),
        Node(package="rviz2", executable="rviz2",
             arguments=["-d", os.path.join(me, "rviz", "controller_demo.rviz")]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("body", default_value="simple", description="simple | sjtu"),
        DeclareLaunchArgument("arm", default_value="3dof", description="3dof | 6dof"),
        DeclareLaunchArgument("config", default_value="",
                              description="controller yaml (default: controller.yaml, or controller_6dof.yaml for arm:=6dof)"),
        OpaqueFunction(function=nodes),
    ])
