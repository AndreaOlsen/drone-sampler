"""Aerial sampler: robot_state_publisher + RViz + the aerial_sampler node.

   ros2 launch drone_sampler aerial_sampler.launch.py                               # free, damped
   ros2 launch drone_sampler aerial_sampler.launch.py base:=locked inverse:=pinv    # fails
   ros2 launch drone_sampler aerial_sampler.launch.py base:=locked gamma:=0.01      # also 0.1, 1.0
"""
import os
import xacro
from ament_index_python.packages import get_package_share_directory
from launch                      import LaunchDescription
from launch.actions              import DeclareLaunchArgument
from launch.substitutions        import LaunchConfiguration
from launch_ros.actions          import Node


def generate_launch_description():
    urdf = xacro.process_file(os.path.join(get_package_share_directory('drone_description'),
                                           'urdf', 'drone_sampler.urdf.xacro')).toxml()
    rviz = os.path.join(get_package_share_directory('drone_sampler'), 'rviz', 'aerial_sampler.rviz')
    return LaunchDescription([
        DeclareLaunchArgument('base',     default_value='free',  description='free | locked'),
        DeclareLaunchArgument('inverse',  default_value='damped', description='damped | pinv'),
        DeclareLaunchArgument('gamma',    default_value='0.1',    description='damping, e.g. 0.01 | 0.1 | 1.0'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': urdf}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz]),
        Node(package='drone_sampler', executable='aerial_sampler', output='screen',
             parameters=[{'robot_description': urdf,
                          'base':     LaunchConfiguration('base'),
                          'inverse':  LaunchConfiguration('inverse'),
                          'gamma':    LaunchConfiguration('gamma')}]),
    ])
