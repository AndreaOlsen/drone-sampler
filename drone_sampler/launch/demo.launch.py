"""Full demo: robot_state_publisher + sampler node + RViz.
   ros2 launch drone_sampler demo.launch.py
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
import xacro


def generate_launch_description():
    desc = get_package_share_directory("drone_description")
    me = get_package_share_directory("drone_sampler")
    urdf = xacro.process_file(os.path.join(desc, "urdf", "drone_sampler.urdf.xacro")).toxml()
    return LaunchDescription([
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        Node(package="drone_sampler", executable="sampler", output="screen",
             parameters=[os.path.join(me, "config", "samples.yaml")]),
        Node(package="rviz2", executable="rviz2",
             arguments=["-d", os.path.join(desc, "rviz", "view.rviz")]),
    ])
