# drone-sampler

A quadrotor with a 3-DOF sampling arm. It hovers and samples the ground at the same time, using task-priority inverse kinematics.
ROS 2 Humble · RViz2 · Python.

## Main code

**`drone_sampler/drone_sampler/aerial_sampler.py`** is the whole project in one file (about 400 lines), laid out like the course code:
- constants at the top;
- the **Planner** (random samples and the shortest visiting order);
- the damped inverse;
- `class Trajectory` with `__init__` (arm chain, drone pose `T_B` on the ground, samples, quintic mission segments) and `evaluate(t, dt)` (spline references, then task-priority IK, then integrating `T_B` and the arm joints);
- a small ROS node that publishes `/joint_states`, the `world -> base_link` TF and RViz markers.

The task stack is **tip > (hover + singularity margin) > posture** (GeneralizedInverse §3). The drone leans into its acceleration, turns to face each sample, and with `FAR_LAST = True` the last sample is hovered too far on purpose, so the drone tilts and dips while the tip stays exact.

```bash
ros2 launch drone_sampler aerial_sampler.launch.py [arm:=6dof] [body:=sjtu]   # run the mission in RViz
.venv/bin/python -m pytest -q drone_sampler/test/test_aerial_sampler.py   # offline, no ROS
```

`Trajectory` runs without ROS. `controller.py`, `demo_script.py` and `experiments/` are the **analysis behind the slides**: the full controller with comparison modes (pinv / damped / priority), diagnostics and the singularity and force-duality figures. `test_aerial_sampler.py` checks that the main code moves exactly like that analysis code.

## Layout
```
drone_description/     URDF/xacro (drone + 3-DOF or 6-DOF arm), RViz config, view launch
drone_sampler/         kinematics, task-priority IK, trajectories, main node, controller demo
  test/                offline tests (no ROS needed)
PLAN.md                project plan
```

## Setup
```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone <repo-url> drone-sampler
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash
```

## Run
```bash
ros2 launch drone_description view.launch.py [arm:=6dof] [body:=sjtu]       # model + joint sliders
ros2 launch drone_sampler demo.launch.py [arm:=6dof] [body:=sjtu]           # full mission (= aerial_sampler)
ros2 launch drone_sampler controller_demo.launch.py [arm:=6dof] [body:=sjtu] # controller demo
python3 -m pytest src/drone-sampler/drone_sampler/test   # needs numpy, pyyaml, xacro (pip) or a sourced ROS
```

## Arms (`arm:=3dof` default | `arm:=6dof`)
| | 3-DOF (`arm.xacro`) | 6-DOF (`arm6.xacro`) |
|---|---|---|
| Joints | `arm_yaw` z, `arm_shoulder` y, `arm_elbow` y | `sh0` z, `sh1` y, `el0` y, `el1` x, `wr0` y, `wr1` x |
| End effector | sampler tube, `sampler_tip` | gripper (`f1x` jaw, outside the IK chain), `gripper_tip` |
| Primary task | tip position (3D) | position + pointing (5D): gripper comes down vertically |
| Config | `config/controller.yaml` | `config/controller_6dof.yaml` |

6-DOF joint frames: local x runs along each link (roll joints `el1`, `wr1` spin about the link); the shoulder-pitch frame is pitched 90°, so at q = 0 the arm hangs straight down. Link lengths are xacro properties at the top of `arm6.xacro` (defaults keep the 3-DOF total of 0.63 m below the hub). The tuck posture keeps `wr0 > 0` so `el1` and `wr1` never line up (wrist singularity). The singularity margin uses `sigma_min` of the arm's **5D** tip Jacobian `[Jv; B Jw]` (gradient by central differences); `lam_margin = 8` keeps it ≥ 0.028 on the out-of-reach sample. The jaw opens during *reach*, closes during *sample* (grab), and stays closed otherwise.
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
- Work on a personal branch, then open a PR into `main`.
- Before a PR: `git pull origin main`, run the tests, and make sure the demo launches.

## Controller

`drone_sampler/drone_sampler/controller.py`: task-priority velocity IK for the drone plus any URDF arm.
It replaced the earlier `ik_controller.py` / `sampler_node.py` / `mission.py` (old 9-joint chain), which have been removed.

**Model.** The URDF root is now `base_link`. The drone pose is a homogeneous transform `T_B = (p_B, R_B)`, not 6 fictitious joints. The drone pose enters the IK as a world-frame twist `(v_B, w_B)`, and `R_B` is integrated on SO(3) with Rodrigues' formula:

```
u = [v_B, w_B, qdot_arm]          J_tip = [[I, -[p_tip - p_B]x, R_B Jv_arm],
                                           [0,  I,              R_B Jw_arm]]
```

**Task stack: tip > (hover + singularity margin) > posture.**
- P1: tip position (or 5D: position + pointing).
- P2: drone hover pose (`e_p`, `e_R`), stacked in one damped least-squares problem with a 1-row **singularity margin**: the gradient `d sigma_min(Jv_arm)/dq` (analytic, from the chain's Jacobian columns), faded in by a ramp as `sigma_min` drops below `1.25 * sigma_margin` (cost-function task, GeneralizedInverse §3.4). For an out-of-reach target, the hover's pull into the stretched singularity and the margin's push out of it balance at `sigma_min > 0`, so the drone gives way slightly more and the arm does not park at the singularity. A transient pass (tip crossing the arm-yaw axis) still goes through, because the margin does not out-rank the hover.
- P3: arm posture.

**How the drone gives way** (`hover_weights`, `tilt_max`, `dip_max`): the hover rows are weighted in their least-squares problem (GeneralizedInverse §2: each row is one term of the cost). The x/y/yaw rows are stiff, while z (0.2) and tilt (0.02) are soft, so when the tip is out of reach the drone **tilts its arm side toward the target and dips** instead of only sliding sideways. The soft rows stiffen smoothly as the tilt approaches `tilt_max` (0.4 rad) or the dip approaches `dip_max` (0.25 m): `w_eff = w / max(1 - (x/x_max)^2, 0.01)`. The weights only matter when the hover cannot be met exactly; otherwise the hover is still exact. Both are measured relative to the hover reference, so the flight lean below is not fought.

**Hover attitude reference (demo).** Like a real quadrotor (differential flatness), the demo builds the drone's attitude reference from the spline acceleration: thrust direction `b3 = (a + g z)/|a + g z|`, heading fixed. The angular velocity follows the IK notes §6, `[w]x = Rdot R^T`. The drone leans forward when speeding up and back when braking.

`mode: damped+priority` (default) computes `u = J1# v1 + N1 (J2 N1)# (v2 - J2 u1) + N12 (J3 N12)# (...)` (implemented as a loop over the levels).
- Each level is solved as **damped weighted least squares**, `argmin ||S(v - J u)||^2 + gamma^2 ||u||^2` with `S = diag(sqrt(w))` (row weights: hover weights, margin weight `h^2`). The adaptive damping `gamma^2 = gamma0^2 (1 - (s/eps)^2)` uses the smallest singular value `s = sigma_r` of the **unweighted** level Jacobian, with `r = min(rows, rank of the higher levels' null space)` (a level with more rows than free DOFs is overdetermined, not singular). Row weights therefore never look like a singularity: `gamma = 0` in a normal hover and only rises near a real one.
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

**Extending**
- New arm: a new URDF arm plus updated `tip_link`, `posture`, `tuck`, `wrist_joints` and `primary: position+pointing` in the yaml. No code change.
- Weight matrix: pass `W` via `Controller(..., W=W)` or `ctrl.set_weights(W)`.
- Mission references: the mission planner supplies `Refs` each cycle via `step(t, dt, Refs(...))`.
- Nodes: the chain is `KinematicChain(urdf, 'base_link', tip)` (there is no `'world'` link). A node broadcasts `world -> base_link` on `/tf` and publishes the arm joints (plus the gripper jaw, if any) on `/joint_states`.

**Run** (from the repo root; offline parts need no ROS):
```bash
python3 -m venv .venv && .venv/bin/pip install numpy matplotlib pytest xacro pyyaml
.venv/bin/python -m pytest -q drone_sampler/test          # kinematics, controller, demo mission
.venv/bin/python experiments/experiments.py               # -> experiments/figures/*.png
# ROS 2 (after colcon build + source):
ros2 launch drone_sampler controller_demo.launch.py [arm:=6dof] [body:=sjtu]
```

**Demo mission** (`demo_script.py`, about 56 s): take off, then visit 3 fixed samples in a fixed order, turning to face each sample during the transit (so the arm reaches forward). Samples 1 and 2 are normal (hover + reach); the hover point of sample 3 is deliberately too far, so the drone tilts and dips while the tip stays exact. Then return and land. The visit order and references come from the mission planner in the integrated version; `DemoScript.__call__` returning `Refs` every 10 ms is exactly where it plugs in. RViz shows the samples (they turn green once sampled), the tip target, the hover reference (translucent, oriented), the whole tip trail, the thrust direction, and the singular direction `u_min` (green = healthy, orange = margin active, red = sigma_min < eps), plus two text lines with what to notice and the numbers.

**Experiments** (`experiments/experiments.py`):
- (a) target out of reach (elbow singularity, persistent conflict): priority keeps the tip exact and the margin keeps `sigma_min > 0`
- (b) tip crossing the arm-yaw axis (shoulder singularity, transient): damping alone handles it
- (c) force duality `tau = J^T F` (`ctrl.static_torques(F, M)`): velocity vs. force ellipses, and the arm torque for `sampling_force` over the demo mission

(a) and (b) each compare pinv / damped (flat stack, no priority, no margin) / priority (restricted) / priority (notes' projected), both priority forms using the stack tip > (hover + margin) > posture.

## Contributions
- **Andrea:** robot model (URDF/xacro), kinematics, integration.
- **Felix:** controller (task-priority IK), singularity handling, experiments.
- **Alya:** mission planner and minimum-movement optimization.
