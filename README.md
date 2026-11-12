# drone-sampler

A quadrotor with a 3-DOF sampling arm. It hovers and samples the ground at the same time, using task-priority inverse kinematics.
ROS 2 Humble · RViz2 · Python.

## Layout
```
drone_description/     URDF/xacro (drone + arm + sampler), RViz config, view launch
drone_sampler/         kinematics, task-priority IK, trajectories, mission FSM, main node
  test/                offline tests (no ROS needed)
PLAN.md                plan + who owns what
```

## Setup
```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone <repo-url> drone-sampler
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash
```

## Run
```bash
ros2 launch drone_description view.launch.py              # inspect model, move joints with sliders
ros2 launch drone_description view.launch.py body:=sjtu   # same, with the sjtu_drone body mesh
ros2 launch drone_sampler demo.launch.py [body:=sjtu]      # full mission
python3 -m pytest src/drone-sampler/drone_sampler/test   # kinematics + IK tests
```

No Gazebo needed. RViz only uses the URDF + mesh.
`body:=sjtu` uses the body mesh from [sjtu_drone](https://github.com/NovoG93/sjtu_drone) (GPL-3, credited in `drone_description/meshes/sjtu/SOURCE.txt`); kinematics are identical for both bodies.

## Using the URDF from your own package
```python
from ament_index_python.packages import get_package_share_directory
import xacro, os
urdf = xacro.process_file(os.path.join(
    get_package_share_directory("drone_description"), "urdf", "drone_sampler.urdf.xacro")).toxml()
```
Or in xacro: `<xacro:include filename="$(find drone_description)/urdf/arm.xacro"/>`

## Git workflow
- `main` is protected and always runs. Merge only through a PR that someone else has reviewed.
- Work on your own branch (`andrea`, `felix`, `alya`), then open a PR into `main`.
- Before a PR: `git pull origin main`, run the tests, and make sure the demo launches.
