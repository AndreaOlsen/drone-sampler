from glob import glob
from setuptools import setup

package_name = "drone_sampler"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Andrea, Felix, Alya",
    description="Aerial sampler mission + task-priority IK",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": [
        "sampler = drone_sampler.sampler_node:main",
        "controller_demo = drone_sampler.controller_demo_node:main",
        "aerial_sampler = drone_sampler.aerial_sampler:main",
    ]},
)
