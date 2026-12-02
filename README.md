# drone-sampler

A quadrotor with a 6-DOF arm and a gripper flies to three ground samples, hovers, reaches
down, grabs each sample and flies home. The last sample is placed out of reach on purpose.
Kinematic simulation in ROS 2 + RViz (ME/CS/EE 133a project).

## Build and run

```bash
cd ~/ros2_ws/src && git clone <this repo> drone-sampler
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash

ros2 launch drone_sampler aerial_sampler.launch.py                               # default: base:=free, blending
ros2 launch drone_sampler aerial_sampler.launch.py base:=locked inverse:=pinv    # singularity: fails
ros2 launch drone_sampler aerial_sampler.launch.py base:=locked inverse:=blend   # singularity: fixed
ros2 launch drone_description view.launch.py                                       # model + joint sliders
```

## Layout

```
drone_description/   URDF/xacro: simple quadrotor body + 6-DOF arm (arm6.xacro) + gripper
drone_sampler/
  drone_sampler/aerial_sampler.py   Trajectory (__init__, evaluate) + ROS node (update at 100 Hz)
  drone_sampler/KinematicChain.py   course helper: fkin(q) -> (p, R, Jv, Jw) from the URDF
  utils/TransformHelpers.py         course helper: Rotz, Rotn, crossmat, ep, eR, T_from_Rp, ...
  utils/TrajectoryUtils.py          course helper: goto5 (quintic)
  launch/aerial_sampler.launch.py   robot_state_publisher + RViz + node (args base, inverse)
  rviz/aerial_sampler.rviz
```

The node publishes `/joint_states` (6 arm joints + gripper jaw `f1x`), the drone pose as
TF `world -> base_link`, and markers: the samples, the tip target, the arm's singular
direction (arrow; red when sigma_min < gamma) and one text line.

## Tasks and the lecture sections they use

| Part | What it does | Lecture section |
| --- | --- | --- |
| Drone pose | transform T_B = (p_B, R_B), integrated as R_B <- Rot(w/\|w\|, \|w\| dt) R_B | 3DFrames 2.2.2, 4 |
| Arm | `KinematicChain.fkin` gives p, R, Jv, Jw in base_link; T_tip = T_B T_arm | KinematicChain 4-6, 3DFrames 4.2 |
| Tip Jacobian | u = [v_B, w_B, qdot]: J = [I, -[p_tip - p_B]x, R_B Jv] (drone = fixed transform) | KinematicChain 4.2.1, 6 |
| Pointing | tool axis n as a unit 3-vector, ndot = w x n | 2DOFKinematics 5 |
| Reference velocities | v = v_d + lambda e, e_p and e_R, lambda = 0.1/dt | InverseKinematics 3.2, 4, 5, 7 |
| Mission | quintic segments (start and end at rest), duration from 1.875 d / v_max | Trajectories 1.4, 2.4 |
| Drone attitude | level, yaw psi(t) quintic, w = psidot z | InverseKinematics 6.2 |
| Tool axis turn | n = Rot(a, alpha) n0, w = a alphadot, a = n0 x n1 | InverseKinematics 6.1 |
| Priority | qdot = J1# v1 + (I - J1# J1)[J2# v2 + (I - J2# J2) qdot3] | GeneralizedInverse 3 |
| Tasks | 1 = grab (tip position + pointing), 2 = hover, 3 = posture | GeneralizedInverse 3.1, 4(a) |
| Posture | qdot3 = lambda (q_goal - q), also pulls away from the joint limits | GeneralizedInverse 3.3 |
| Joint limits | read from the URDF `<limit>` tags, q clipped at the integration step | KinematicChain 3 |
| base:=locked (experiment) | the drone only follows its hover reference; the tip uses the arm's columns alone | KinematicChain 6, GeneralizedInverse 2.5 |
| inverse:=pinv | Moore-Penrose: s# = 1/s (s > 0) | GeneralizedInverse 1.4, 1.6 |
| inverse:=blend | explicit blending: s# = 1/s if s >= gamma, s/gamma^2 if not, gamma = 0.08 | GeneralizedInverse 1.6, 2.5, 4(c) |

**What the two arguments show.** With `base:=free` the drone's six columns can always
produce any tip velocity, so the grab Jacobian never loses rank: the tip is exact on every
sample and the drone gives way at the far one (it dips and tilts). The experiment
`base:=locked` takes the drone out of the IK, so only the arm can reach, and the far
sample stretches it into a singularity: Moore-Penrose asks for about 2000 rad/s (the
joints hit their limits and the gripper goes into the ground), while blending stays at
about 3 rad/s and the tip stops at the closest reachable point.

## Contributions
- **Andrea:** robot model (URDF/xacro), kinematics, integration.
- **Felix:** controller (task-priority IK), singularity handling, experiments.
- **Alya:** mission planner and minimum-movement optimization.
