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
python3 -m pytest src/drone-sampler/drone_sampler/test   # kinematics, controller, demo tests
ros2 launch drone_sampler controller_demo.launch.py [body:=sjtu]  # controller demo (Felix)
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

## Controller (Felix)

`drone_sampler/drone_sampler/controller.py`: task-priority velocity IK for the drone plus any URDF arm.
It replaces `ik_controller.py` (Alya's earlier version, kept in place but **superseded**; it assumes the old 9-joint chain).

**Model.** The URDF root is now `base_link`. The drone pose is a homogeneous transform `T_B = (p_B, R_B)`, not 6 fictitious joints. The drone pose enters the IK as a world-frame twist `(v_B, w_B)`, and `R_B` is integrated on SO(3) with Rodrigues' formula:

```
u = [v_B, w_B, qdot_arm]          J_tip = [[I, -[p_tip - p_B]x, R_B Jv_arm],
                                           [0,  I,              R_B Jw_arm]]
```

**Task stack: tip > (hover + singularity margin) > posture.**
- P1: tip position (or 5D: position + pointing).
- P2: drone hover pose (`e_p`, `e_R`), stacked in one damped least-squares problem with a 1-row **singularity margin**: the gradient `d sigma_min(Jv_arm)/dq` (analytic, from the chain's Jacobian columns), faded in by a ramp as `sigma_min` drops below `1.25 * sigma_margin` (cost-function task, GeneralizedInverse §3.4). For an out-of-reach target, the hover's pull into the stretched singularity and the margin's push out of it balance at `sigma_min > 0`, so the drone gives way slightly more and the arm does not park at the singularity. A transient pass (tip crossing the arm-yaw axis) still goes through, because the margin does not out-rank the hover.
- P3: arm posture.

`mode: damped+priority` (default) computes `u = J1# v1 + N1 (J2 N1)# (v2 - J2 u1) + N12 (J3 N12)# (...)` (implemented as a loop over the levels).
- Inverses are computed via the SVD with adaptive damping per singular value, `gamma_i^2 = gamma0^2 (1 - (s_i/eps)^2)` for `s_i < eps` (zero away from singularities). With `gamma0 = eps` this is the notes' explicit blending `s# = min(1/s, s/gamma^2)`.
- Null-space projectors are exact (Moore-Penrose).
- Near an arm singularity the hover task gives way only along the singular direction. No if-statement does this.
- `pinv` and `damped` solve the flat stack `[J1; J2]` (the "before" picture). `priority_form: projected` is the notes' simple form `J1# v1 + N1 [J2# v2 + N2 J3# v3]`, kept for comparison.
- Joint limits use clamping (the joint's column is removed and the step re-solved). URDF velocity limits use uniform scaling of `u`, which keeps the path and slows the timing.

**Interface.**
```python
from drone_sampler.controller import Controller, Refs
ctrl = Controller(urdf_xml, "config/controller.yaml", W=None)   # W: (6+n) weights, order [v_B, w_B, qdot]
state, diag = ctrl.step(t, dt, Refs(p_tip=..., v_tip=..., p_B=..., v_B=..., R_B=..., w_B=..., q_goal=...))
# state: p_B, R_B, T_B, q  |  diag: sigma_min, cond, u_min, qdot_norm, qdot_cmd_arm_norm, e1, e2, e3, gamma, scale,
#                                  saturated, margin_h (margin activation 0..1), tau_arm, base_wrench
```
Only `p_tip` and `p_B` are required. Velocities default to 0, `R_B` defaults to level, and `q_goal` defaults to the config posture.

**Config** (`drone_sampler/config/controller.yaml`): all arm-specific numbers live here (tip link, 3D/5D task, posture and tuck by joint name, wrist joints, gains, `eps`/`gamma0`, `sigma_margin`/`lam_margin`, velocity limits). A different arm needs only a different URDF and this file. The test `test_any_arm_from_urdf_config_only` runs a 6-DOF arm with the 5D task.

**What teammates plug in**
- Andrea (arm): new URDF arm + update `tip_link`, `posture`, `tuck`, `wrist_joints`, and `primary: position+pointing` in the yaml. No code change.
- Alya (planning): the weight matrix via `Controller(..., W=W)` or `ctrl.set_weights(W)`, and refs from the mission each cycle via `step(t, dt, Refs(...))`.
- `sampler_node.py` integration: the chain is now `KinematicChain(urdf, 'base_link', tip)`, so `'world'` no longer exists. The node must broadcast `world -> base_link` on `/tf` (see `controller_demo_node.py`) and publish only the arm joints on `/joint_states`.

**Run** (from the repo root; offline parts need no ROS):
```bash
python3 -m venv .venv && .venv/bin/pip install numpy matplotlib pytest xacro pyyaml
.venv/bin/python -m pytest -q drone_sampler/test          # kinematics, controller, demo mission
.venv/bin/python experiments/experiments.py               # -> experiments/figures/*.png
# ROS 2 (after colcon build + source):
ros2 launch drone_sampler controller_demo.launch.py [body:=sjtu]
```

**Experiments** (`experiments/experiments.py`):
- (a) target out of reach (elbow singularity, persistent conflict): priority keeps the tip exact and the margin keeps `sigma_min > 0`
- (b) tip crossing the arm-yaw axis (shoulder singularity, transient): damping alone handles it
- (c) force duality `tau = J^T F` (`ctrl.static_torques(F, M)`): velocity vs. force ellipses, and the arm torque for `sampling_force` over the demo mission

(a) and (b) each compare pinv / damped (flat stack, no priority, no margin) / priority (restricted) / priority (notes' projected), both priority forms using the stack tip > (hover + margin) > posture.
