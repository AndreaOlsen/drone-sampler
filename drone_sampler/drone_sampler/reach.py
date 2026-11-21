"""reach.py - task definition, hover/reach feasibility and singularity checks (Felix).

Arm-agnostic: works for any chain whose first 6 joints are the virtual drone joints
[x, y, z, yaw, pitch, roll] and whose remaining joints are the arm.
Pure numpy; needs only chain.fkin(q) -> (p, R, Jv, Jw).
"""
import numpy as np

NB = 6                                   # number of virtual base joints
Z_DOWN = np.array([0.0, 0.0, -1.0])      # sampler must point down

# ---- design parameters (Section 3; re-tune when the URDF changes) ----
HOVER_Z   = 0.35      # nominal hub height while sampling [m]
RHO       = 0.45      # sample distance ahead of the hub [m] (outside rotor disc)
TILT_MAX  = 0.40      # largest nose-down tilt we allow [rad]
KAPPA_MAX = 15.0      # accept a sampling pose only if kappa(J_arm) < KAPPA_MAX
# Weights of the secondary joint goal (who gives way first when the arm can't reach):
#   drone x, y, z, yaw: stiff | pitch, roll (tilt): soft | arm: softest,
#   except Franka joint 2 (shoulder), which works near its +1.76 rad limit.
W = np.r_[10, 10, 10, 10, 0.3, 0.3, 0.1, 3.0, 0.1, 0.1, 0.1, 0.1, 0.1]
Q_ARM_NOM = np.array([0.0, 1.582, 0.0, -1.651, 0.0, 3.233, 0.785])  # sampling posture [rad]


def task5(chain, q, p_d, z_d=Z_DOWN):
    """Primary task: 3D tip position + 2D pointing of the tip z-axis.
    Returns error e (5,) and Jacobian J (5, n)."""
    p, R, Jv, Jw = chain.fkin(q)
    x, y, z = R[:, 0], R[:, 1], R[:, 2]
    e_z = np.cross(z, z_d)                       # axis-angle error of the z-axis
    e = np.r_[p_d - p, x @ e_z, y @ e_z]         # drop the spin about z (free)
    J = np.vstack([Jv, x @ Jw, y @ Jw])
    return e, J


def damped_pinv(J, gamma=0.01):
    return J.T @ np.linalg.inv(J @ J.T + gamma**2 * np.eye(J.shape[0]))


def qdot(chain, q, p_d, v_d, q_goal, lam=10.0, lam_s=5.0, gamma=0.01):
    """q_dot = Jp^+ (v_d + lam e) + (I - Jp^+ Jp) lam_s W (q_goal - q)."""
    e, J = task5(chain, q, p_d)
    Jp = damped_pinv(J, gamma)
    v = np.r_[v_d, 0.0, 0.0] + lam * e
    q_sec = lam_s * W * (q_goal - q)
    return Jp @ v + (np.eye(len(q)) - Jp @ J) @ q_sec, e


def arm_kappa(J):
    """Condition number of the arm-only part of the task Jacobian."""
    s = np.linalg.svd(J[:, NB:], compute_uv=False)
    return s[0] / max(s[-1], 1e-12)


def hover_pose(sample, prev_xy, z=HOVER_Z, rho=RHO):
    """Hover point RHO short of the sample along the approach direction."""
    u = (sample[:2] - prev_xy) / np.linalg.norm(sample[:2] - prev_xy)
    h = sample[:2] - rho * u
    return np.array([h[0], h[1], z, np.arctan2(u[1], u[0]), 0.0, 0.0])


def nr_check(chain, base, sample, q_arm0, tilt=True, iters=300, tol=1e-6):
    """Newton-Raphson (IK notes Sec.1) with the drone fixed at its hover pose,
    except (optionally) the nose-down tilt. Redundant -> pseudo-inverse plus a
    pull toward q_arm0 in the null space. Returns (q, kappa) or raises."""
    q = np.r_[base, q_arm0].astype(float)
    free = list(range(NB, len(q))) + ([4] if tilt else [])
    for _ in range(iters):
        e, J = task5(chain, q, sample)
        if np.linalg.norm(e) < tol:
            break
        Jf = J[:, free]
        Jp = np.linalg.pinv(Jf)
        pull = W[free] * (np.r_[q_arm0, 0.0][:len(free)] - q[free])
        dq = Jp @ e + 0.1 * (np.eye(len(free)) - Jp @ Jf) @ pull
        q[free] = np.clip(q[free] + np.clip(dq, -0.3, 0.3),
                          chain.lower[free] + 1e-3, chain.upper[free] - 1e-3)
    e, J = task5(chain, q, sample)
    if np.linalg.norm(e) > 1e-4 or abs(q[4]) > TILT_MAX:
        raise ValueError(f"sample {sample} unreachable from hover {base[:3]}")
    return q, arm_kappa(J)


def check_samples(chain, samples, q_arm0, home_xy=(0.0, 0.0)):
    """Run once at init: hover pose, feasibility, needed tilt and kappa per sample."""
    plan, prev = [], np.asarray(home_xy, float)
    for s in map(np.asarray, samples):
        base = hover_pose(s, prev)
        q, kappa = nr_check(chain, base, s, q_arm0)
        if kappa > KAPPA_MAX:
            raise ValueError(f"sample {s}: kappa {kappa:.1f} > {KAPPA_MAX}")
        plan.append(dict(sample=s, hover=base, q=q, tilt=q[4], kappa=kappa))
        prev = s[:2]
    return plan
