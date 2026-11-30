"""Inspect the model: RViz + slider GUI for the arm joints.
   The URDF root is base_link (the drone pose lives in a transform, not in joints),
   so a static world -> base_link transform puts the drone 1 m above the grid.
   ros2 launch drone_description view.launch.py              # simple body
   ros2 launch drone_description view.launch.py body:=sjtu   # sjtu_drone mesh body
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
    share = get_package_share_directory("drone_description")
    body = LaunchConfiguration("body").perform(context)
    arm = LaunchConfiguration("arm").perform(context)
    urdf = xacro.process_file(os.path.join(share, "urdf", "drone_sampler.urdf.xacro"),
                              mappings={"body": body, "arm": arm}).toxml()
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        Node(package="tf2_ros", executable="static_transform_publisher",
             arguments=["--z", "1.0", "--frame-id", "world", "--child-frame-id", "base_link"]),
        Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui"),
        Node(package="rviz2", executable="rviz2", arguments=["-d", os.path.join(share, "rviz", "view.rviz")]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("body", default_value="simple", description="simple | sjtu"),
        DeclareLaunchArgument("arm", default_value="3dof", description="3dof | 6dof"),
        OpaqueFunction(function=nodes),
    ])
