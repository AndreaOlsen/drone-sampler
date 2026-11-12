"""Task-priority differential IK: the "two tasks at once" part.

  q = [x, y, z, yaw, pitch, roll | arm_yaw, arm_shoulder, arm_elbow]   (n = 9)

  Task 1 (primary, 3D):   sampler tip position  p_tip(q)  -> p_des(t)
  Task 2 (secondary, 6D): drone pose            q_base    -> base_des(t)
                          (roll/pitch targets = 0 for level hover, or the
                           tilt from differential flatness during transit)

  qdot = J1^+ (v1_des + lam*e1)  +  N1 * J2^+ (v2_des + lam*e2)
  N1   = I - J1^+ J1             (null space of the primary task)

  so the drone holds its hover as well as it can *without* disturbing the tip.
  When the tip target is out of reach, task 2 gives way (that's the point).

OWNER: Alya
"""
import numpy as np


def damped_pinv(J, gamma=0.01):
    """Damped least-squares pseudo-inverse (singularity robust)."""
    return J.T @ np.linalg.inv(J @ J.T + gamma**2 * np.eye(J.shape[0]))


class TaskPriorityIK:
    def __init__(self, chain, lam=20.0, gamma=0.01):
        self.chain = chain
        self.lam = lam          # error-feedback gain [1/s]
        self.gamma = gamma      # damping
        n = chain.dofs
        # Task 2 Jacobian: selects the 6 virtual base joints
        self.nb = 6
        self.J2 = np.zeros((self.nb, n))
        self.J2[:, :self.nb] = np.eye(self.nb)

    def step(self, q, dt, p_des, v_des, base_des, base_vdes=None):
        """One control step. Returns new q and diagnostics."""
        p, R, Jv, Jw = self.chain.fkin(q)
        e1 = p_des - p
        J1 = Jv
        J1p = damped_pinv(J1, self.gamma)
        qdot = J1p @ (v_des + self.lam * e1)

        # ---- Secondary task (hover) in the null space of the primary ----
        # TODO(Alya): wrap yaw error (index 3) to [-pi, pi]
        base_vdes = np.zeros(self.nb) if base_vdes is None else base_vdes
        e2 = base_des - q[:self.nb]
        N1 = np.eye(self.chain.dofs) - J1p @ J1
        qdot += N1 @ (self.J2.T @ (base_vdes + self.lam * e2))   # J2^+ = J2^T here

        # TODO(Alya): tertiary task / weighting
        #   - keep arm joints away from limits (gradient of a limit cost, in N of tasks 1+2)
        #   - weight matrix W so the solver prefers moving the arm over the drone near the ground
        #   - report manipulability sqrt(det(J1 J1^T)) and condition number for the report

        qnew = q + dt * qdot
        qnew = np.clip(qnew, self.chain.lower, self.chain.upper)
        return qnew, {"tip": p, "e_tip": np.linalg.norm(e1), "e_base": np.linalg.norm(e2)}
