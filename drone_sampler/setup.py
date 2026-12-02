from glob import glob
from setuptools import setup

package_name = "drone_sampler"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name, "utils"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Andrea, Felix, Alya",
    description="Aerial sampler: mission and task-priority velocity IK",
    license="MIT",
    entry_points={"console_scripts": [
        "aerial_sampler = drone_sampler.aerial_sampler:main",
    ]},
)
