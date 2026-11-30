"""Full demo = the main code (aerial_sampler): random samples, shortest order, task-priority IK.
   ros2 launch drone_sampler demo.launch.py                       # 3-DOF arm, simple body
   ros2 launch drone_sampler demo.launch.py arm:=6dof body:=sjtu  # 6-DOF arm, sjtu_drone mesh
   Same as aerial_sampler.launch.py (kept so the old command still works).
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    me = get_package_share_directory("drone_sampler")
    return LaunchDescription([IncludeLaunchDescription(PythonLaunchDescriptionSource(
        os.path.join(me, "launch", "aerial_sampler.launch.py")))])
