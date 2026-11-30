"""Aerial sampler, main code: drone + arm mission with task-priority IK.
   ros2 launch drone_sampler aerial_sampler.launch.py              # simple body
   ros2 launch drone_sampler aerial_sampler.launch.py body:=sjtu   # sjtu_drone mesh body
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
    far_last = LaunchConfiguration("far_last").perform(context).lower() in ("true", "1")
    urdf = xacro.process_file(os.path.join(desc, "urdf", "drone_sampler.urdf.xacro"),
                              mappings={"body": body, "arm": arm}).toxml()
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        Node(package="drone_sampler", executable="aerial_sampler", output="screen",
             parameters=[{"robot_description": urdf, "far_last": far_last}]),
        Node(package="rviz2", executable="rviz2",
             arguments=["-d", os.path.join(me, "rviz", "aerial_sampler.rviz")]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("body", default_value="simple", description="simple | sjtu"),
        DeclareLaunchArgument("arm", default_value="3dof", description="3dof | 6dof"),
        DeclareLaunchArgument("far_last", default_value="true",
                              description="last sample out of reach (drone tilts + dips): true | false"),
        OpaqueFunction(function=nodes),
    ])
