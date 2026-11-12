# Project plan: aerial sampler (quadrotor + 3-DOF arm)

## Goal
The drone takes off, flies to N ground samples, hovers over each one and uses the arm to reach
the ground. The arm and the hover run at the same time as two prioritized tasks. Then it returns
to base and lands. All of it runs in closed loop with Jacobian-based IK in RViz. Nothing is
pre-scripted joint animation.

## What makes it "proper robotics" (and not a sequence of steps)
1. **One kinematic chain, 7 DOF.** 4 virtual base joints (x, y, z, yaw) model the quadrotor's
   flat outputs. 3 arm joints (yaw, shoulder, elbow) carry the sampler.
2. **Closed-loop differential IK** every 10 ms: `qdot = J⁺(v_des + λe)`. The error feedback
   pulls the system back onto the path.
3. **Task priority / redundancy.** Primary task: sampler tip position (3D). Secondary task: drone
   hover pose (4D), projected into the primary null space `N = I − J⁺J`. With 7 DOF and 3 + 4
   task dimensions, the secondary task only gives way when it has to. That gives the "two tasks
   at once".
4. **Event-driven mission FSM.** A transition fires when a condition is met (e.g. tip error < 1 cm).
   It does not fire on a timer.
5. **Smooth references.** Quintic splines everywhere, so velocity and acceleration are continuous.
6. **Analysis for the report.** Singularities and manipulability along the path, joint-limit
   handling, and a plot of tip error vs. hover error.

## Model facts (for the report)
| | Real quadrotor | Our model |
|---|---|---|
| Configuration DOF | 6 (SE(3)) + 3 arm = 9 | 4 virtual (x, y, z, ψ) + 3 arm = **7** |
| Inputs | 4 rotor speeds (thrust + 3 torques) + 3 arm torques | 7 joint velocities `qdot` |
| Outputs | Pose of body, tip position | Tip position p(q) ∈ R³, hover pose ∈ R⁴ |
| Aerodynamics | Thrust/drag, rotor wash, ground effect | **Not modelled** (kinematic). Stretch: tilt from differential flatness |

Roll and pitch are not independent. They follow from the commanded horizontal acceleration. That
is why x, y, z, yaw are enough for a kinematic model.

## Work split (≈ equal)

### Andrea: model, kinematics, integration (branch `andrea`)
- [x] Combined URDF/xacro (drone + arm + sampler), `view.launch.py` in RViz
- [x] `kinematics.py`: FK + Jacobian from URDF, finite-difference test
- [ ] Verify DOF/limits in RViz with the slider GUI; tune link lengths so reach > hover height
- [ ] `sampler_node.py`: main loop, JointState publishing, sample markers, tip trail (Marker LINE_STRIP)
- [ ] Integration: merge Felix's and Alya's modules into `main` and run end-to-end
- [ ] Final video and README run instructions

### Felix: trajectories and mission (branch `felix`)
- [ ] `trajectory.py`: multi-segment quintic splines, yaw-to-heading
- [ ] `mission.py`: full FSM: TAKEOFF → TRANSIT → DESCEND → SAMPLE (dwell) → ASCEND → … → RETURN → LAND
- [ ] Each state outputs tip ref + hover ref; transitions on tip error/dwell, not on clock
- [ ] Samples from YAML; mark collected (turns green)
- [ ] Stretch: roll/pitch from accel via flatness, shown as a tilted body TF (answers "aerodynamics?")

### Alya: control and analysis (branch `alya`)
- [ ] `ik_controller.py`: secondary task in the null space (done v0). Add yaw wrap, gain tuning
- [ ] Joint-limit avoidance as a tertiary task (gradient in the null space of tasks 1 + 2)
- [ ] Singularity handling: damped least squares, log manipulability and condition number
- [ ] Weighted pseudo-inverse (prefer arm motion near ground, prefer drone motion in transit)
- [ ] Plots for the report: tip error, hover error, manipulability vs. time (rosbag → matplotlib)
- [ ] Report sections: priority IK derivation, null-space proof sketch, results

## Milestones
| Week | Deliverable |
|---|---|
| 1 | Model in RViz (done), FK/J tests pass, each person's module stubbed on their branch |
| 2 | Single sample end-to-end: takeoff → reach → sample → return |
| 3 | Multiple samples, joint limits, singularity handling, tilt (stretch) |
| 4 | Plots, video, report; freeze `main` |

## Interfaces (agree on these, then work independently)
- `KinematicChain.fkin(q) -> (p, R, Jv, Jw)`, with q ordered as `chain.names`
- `Mission.update(t, tip_pos, tip_err) -> (p_des, v_des, base_des[4])`
- `TaskPriorityIK.step(q, dt, p_des, v_des, base_des) -> (q_new, info)`
