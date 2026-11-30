"""Task-priority velocity IK for the aerial sampler (drone + any serial arm).

Notation follows the 133a notes (InverseKinematics, GeneralizedInverse, KinematicChain).

Model
-----
The drone pose is a homogeneous transform  T_B = [[R_B, p_B], [0, 1]]  (world <- base_link).
There are no fictitious base joints and no Euler angles, so the base has no
representation singularity (gimbal lock). The generalized velocity is

    u = [ v_B (3) ; w_B (3) ; qdot (n) ]      (v_B, w_B: world-frame twist of base_link)

and the arm is ANY chain base_link -> tip read from the URDF (KinematicChain).
For the tip,  p_tip = p_B + R_B p_arm(q),  so (KinematicChain notes, Sec. 6):

    v_tip = v_B + w_B x (p_tip - p_B) + R_B Jv_arm qdot
    w_tip = w_B + R_B Jw_arm qdot

    J_tip = [[ I, -[p_tip - p_B]x, R_B Jv_arm ],
             [ 0,  I,              R_B Jw_arm ]]                  (6 x (6+n))

Integration: p_B += dt v_B,  R_B <- Rot(w_B dt) R_B  (Rodrigues),  q += dt qdot.

Task stack:  tip  >  (hover + singularity margin)  >  posture
------------------------------------------------------------
(each task gives J_i, e_i and  v_i = v_i,d + lambda_i e_i)
    P1  tip:     3D position, or 5D = position + pointing of the tool axis
    P2  hover:   6D drone pose, e = [p_Bd - p_B ; e_R(R_Bd, R_B)],  J2 = [I6, 0]
        + margin: 1 row  h(sigma) * d sigma_min(Jv_arm)/dq,  target lam_m h (sigma_hi - sigma_min)
                  (GeneralizedInverse Sec. 3.4 cost-function task; h ramps 0 -> 1 as
                  sigma_min drops below sigma_hi = 1.25 sigma_margin). Stacked WITH the hover
                  in one damped least-squares problem: when the target is out of reach the
                  hover's pull into the singularity and the margin's push out of it balance
                  at sigma_min > 0, so the drone gives way a little more and the arm keeps a
                  margin. A transient pass (tip crossing the arm-yaw axis) is still allowed
                  through, because the margin does not out-rank the hover.
    P3  posture: arm joint goal, e = q_goal - q,                    J3 = [0, I_n]

Inverses (GeneralizedInverse Sec. 1.6), all through the SVD  J = U S V^T,  J^# = V S^# U^T:
    'pinv'    s# = 1/s  (s > tiny)                      Moore-Penrose
    'damped'  s# = s / (s^2 + gamma^2)                  damped least squares, with ADAPTIVE
              gamma^2 = gamma0^2 (1 - (s_min/eps)^2) if s_min < eps else 0
              -> exact inverse away from singularities, damping fades in near them.
    Row weights (task-space, per level): each level is DAMPED WEIGHTED least squares
              argmin || S (v - J u) ||^2 + gamma^2 || u ||^2,  S = diag(sqrt(w)),
              with gamma from sigma_min of the UNWEIGHTED J, so soft rows (tilt, dip, a fading
              margin) never look like a singularity: gamma = 0 in a normal hover.
    Weighted (weight matrix W, default I):  J#_W = W^-1/2 (J W^-1/2)^#   minimises qdot^T W qdot.

Modes
-----
    'pinv'            P1 and P2 stacked flat, [J1; J2] u = [v1; v2], Moore-Penrose.
                      rank([J1;J2]) = 6 + rank(Jv_arm): singular exactly when the ARM is
                      singular -> huge joint speeds. (the "before" picture)
    'damped'          same flat stack, adaptive damping. Bounded, but tip and hover errors
                      are traded with EQUAL weight: the tip misses although the drone could move.
    'damped+priority' null-space priority. Two forms (config 'priority_form'):
        'restricted'  u = J1# v1 + N1 (J2 N1)# (v2 - J2 u1) + N12 (J3 N12)# (v3 - J3 u12)
                      N1 = I - J1# J1,  N12 = N1 - (J2 N1)# (J2 N1)
                      (J2 = hover rows + margin row; written for the general k-level stack
                      as a loop: u <- u + (Jk N)# (vk - Jk u),  N <- N - (Jk N)^+ (Jk N))
                      (J2 N1) loses rank where hover and tip conflict (arm singular); the
                      adaptive damping then blends the hover out ONLY along that direction:
                      the drone gives way smoothly, no if-statement. Projectors N1, N12
                      are exact (Moore-Penrose); only task inverses are damped.
        'projected'   the notes' simple form  u = J1# v1 + N1 [ J2# v2 + N2 J3# v3 ]
                      (same stack, same J2 = hover + margin)
                      (kept for comparison; never inverts a singular matrix).

Interface:   ctrl = Controller(urdf_xml, config=None, W=None)
             state, diag = ctrl.step(t, dt, refs)
"""
from dataclasses import dataclass, field
import os
import numpy as np

from .kinematics import KinematicChain, rot_axis


# ----------------------------------------------------------------------------------------
# Small SO(3) helpers (TransformHelpers style)
# ----------------------------------------------------------------------------------------
def skew(v):
    """[v]x such that [v]x w = v x w."""
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def exp_so3(w, dt):
    """Rot(n, |w| dt): rotation after spinning with constant angular velocity w for dt."""
    th = np.linalg.norm(w) * dt
    if th < 1e-12:
        return np.eye(3)
    return rot_axis(w / np.linalg.norm(w), th)


def ep(pd, pc):
    """Position error (IK notes Sec. 4)."""
    return np.asarray(pd, float) - np.asarray(pc, float)


def eR(Rd, Rc):
    """Orientation error (IK notes Sec. 7): 1/2 (xc x xd + yc x yd + zc x zd), world frame."""
    return 0.5 * (np.cross(Rc[:, 0], Rd[:, 0]) + np.cross(Rc[:, 1], Rd[:, 1])
                  + np.cross(Rc[:, 2], Rd[:, 2]))


def Rot_from_rpy(r, p, y):
    """Only for building references/tests; the controller itself never uses Euler angles."""
    return rot_axis([0, 0, 1], y) @ rot_axis([0, 1, 0], p) @ rot_axis([1, 0, 0], r)


# ----------------------------------------------------------------------------------------
# Generalized inverses via the SVD (GeneralizedInverse Sec. 1.6)
# ----------------------------------------------------------------------------------------
def adaptive_gamma(s_min, eps, gamma0):
    """gamma = 0 away from singularities, grows smoothly to gamma0 as s_min -> 0."""
    if s_min >= eps:
        return 0.0
    return gamma0 * np.sqrt(1.0 - (s_min / eps) ** 2)


@dataclass
class InvInfo:
    sigma: np.ndarray          # singular values (descending)
    s_min: float
    cond: float
    u_min: np.ndarray          # task-space direction of the smallest singular value
    gamma: float


def svd_inverse(J, method="damped", eps=0.08, gamma0=0.08):
    """Generalized inverse J# = V S# U^T.  method: 'pinv' | 'damped' (adaptive DLS)."""
    M, N = J.shape
    U, S, Vt = np.linalg.svd(J, full_matrices=True)
    k = len(S)
    s_min = S[-1] if k else 0.0
    s_max = S[0] if k else 0.0
    tiny = 1e-9 * max(1.0, s_max)          # numerical rank cut-off (rounding noise = 0)
    if method == "pinv":
        gamma = 0.0
        Sd = np.array([1.0 / s if s > tiny else 0.0 for s in S])
    elif method == "damped":
        # an all-zero matrix (e.g. a task whose null space is empty) has nothing to damp
        gamma = adaptive_gamma(s_min, eps, gamma0) if s_max > tiny else 0.0
        Sd = S / (S ** 2 + gamma ** 2) if gamma > 0 else \
            np.array([1.0 / s if s > tiny else 0.0 for s in S])
    else:
        raise ValueError(method)
    Jinv = Vt[:k].T @ np.diag(Sd) @ U[:, :k].T
    cond = s_max / s_min if s_min > 1e-15 else np.inf
    return Jinv, InvInfo(S, s_min, cond, U[:, k - 1] if k else np.zeros(M), gamma)


def weighted_inverse(J, Wih, method, eps, gamma0):
    """J#_W = W^-1/2 (J W^-1/2)#  (minimises the W-norm of the joint velocity)."""
    Ji, info = svd_inverse(J @ Wih, method, eps, gamma0)
    return Wih @ Ji, info


def level_inverse(A, w, Wih, method, eps, gamma0, rank=None):
    """One priority level as DAMPED WEIGHTED least squares:
        u = argmin || S (v - A u) ||^2 + gamma^2 || u ||_W^2,     S = diag(sqrt(w))
    Row weights w say how much each row counts (GeneralizedInverse Sec. 2); gamma says how
    singular the problem is and is computed from sigma_min of the UNWEIGHTED A (adaptive rule),
    so a low row weight never looks like a singularity. Rows with w = 0 drop out.
    rank: number of DOFs available to this level (rank of the higher levels' null space). A level
    with more rows than that is OVERDETERMINED, not singular: its extra singular values are 0 by
    construction, so gamma looks at s_r with r = min(rows, rank).
    Returns (A#, InvInfo of the unweighted A); u = A# v with v unweighted."""
    m = A.shape[0]
    w = np.ones(m) if w is None else np.asarray(w, float)
    live = w > 0
    Ainv = np.zeros((Wih.shape[0], m))
    if not live.any():
        return Ainv, InvInfo(np.zeros(0), 0.0, np.inf, np.zeros(m), 0.0)
    M = A[live] @ Wih
    U0, S0, _ = np.linalg.svd(M)
    r = len(S0) if rank is None else max(1, min(len(S0), int(rank)))
    s_min, s_max = S0[r - 1], S0[0]
    tiny = 1e-9 * max(1.0, s_max)
    gamma = adaptive_gamma(s_min, eps, gamma0) if (method == "damped" and s_max > tiny) else 0.0
    sw = np.sqrt(w[live])
    U, S, Vt = np.linalg.svd(sw[:, None] * M, full_matrices=False)
    tw = 1e-9 * max(1.0, S[0])
    Sd = S / (S ** 2 + gamma ** 2) if gamma > 0 else np.where(S > tw, 1.0 / np.maximum(S, tw), 0.0)
    Ainv[:, live] = Wih @ (Vt.T * Sd) @ U.T * sw
    u_min = np.zeros(m)
    u_min[live] = U0[:, r - 1]
    cond = s_max / s_min if s_min > 1e-15 else np.inf
    return Ainv, InvInfo(S0, s_min, cond, u_min, gamma)


def _inv_sqrt(W, n):
    if W is None:
        return np.eye(n)
    W = np.asarray(W, float)
    if W.ndim == 1:
        return np.diag(1.0 / np.sqrt(W))
    lam, Q = np.linalg.eigh(W)
    return Q @ np.diag(1.0 / np.sqrt(lam)) @ Q.T


# ----------------------------------------------------------------------------------------
# State, references, diagnostics
# ----------------------------------------------------------------------------------------
@dataclass
class State:
    p_B: np.ndarray                                  # drone position (world)
    R_B: np.ndarray                                  # drone orientation (world <- base_link)
    q: np.ndarray                                    # arm joints, ordered as chain.names

    @property
    def T_B(self):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R_B, self.p_B
        return T

    def copy(self):
        return State(self.p_B.copy(), self.R_B.copy(), self.q.copy())


@dataclass
class Refs:
    """Desired motion for the three tasks. Velocities default to zero (goal tracking)."""
    p_tip: np.ndarray
    p_B: np.ndarray
    v_tip: np.ndarray = None
    n_tip: np.ndarray = None      # desired tool-axis direction (5D task only; default straight down)
    w_tip: np.ndarray = None      # desired tip angular velocity (5D task only)
    R_B: np.ndarray = None        # desired drone orientation (default level, yaw 0)
    v_B: np.ndarray = None
    w_B: np.ndarray = None
    q_goal: np.ndarray = None     # arm posture goal (default from config)


@dataclass
class Diagnostics:
    sigma_min: float              # smallest singular value of the arm's tip Jacobian (world)
    cond: float                   # its condition number
    u_min: np.ndarray             # its singular direction (task space, world frame)
    qdot_norm: float              # |u| (full generalized velocity)
    qdot_arm_norm: float          # |qdot| (arm joints only)
    e1: np.ndarray                # tip error (3 or 5)
    e2: np.ndarray                # hover error (6)
    e3: np.ndarray                # posture error (n)
    gamma: float                  # largest damping actually used this step
    solver: dict = field(default_factory=dict)   # InvInfo per inverted matrix
    p_tip: np.ndarray = None
    u: np.ndarray = None          # generalized velocity actually applied (after scaling)
    qdot_cmd_arm_norm: float = 0.0   # |qdot| commanded by the IK, before velocity scaling
    scale: float = 1.0            # velocity scaling factor (1 = no limit active)
    saturated: list = None        # arm joints clamped at a position limit
    margin_h: float = 0.0         # activation of the singularity-margin task (0..1)
    tilt: float = 0.0             # drone tilt from its reference orientation [rad]
    dip: float = 0.0              # drone height below its reference [m]
    tau_arm: np.ndarray = None    # arm torques holding cfg.sampling_force at the tip (J^T F)
    base_wrench: np.ndarray = None  # [force; moment] the drone must supply for that force


# ----------------------------------------------------------------------------------------
# Configuration (arm-specific numbers live here / in config/controller.yaml)
# ----------------------------------------------------------------------------------------
DEFAULTS = dict(
    base_link="base_link",
    tip_link="sampler_tip",
    primary="position",          # 'position' (3D) | 'position+pointing' (5D)
    tool_axis=[0.0, 0.0, -1.0],  # tool axis in the tip frame (sampler points along -z)
    mode="damped+priority",      # 'pinv' | 'damped' | 'damped+priority'
    priority_form="restricted",  # 'restricted' | 'projected' (notes' simple form)
    lam=None,                    # primary gain; None -> 0.1/dt (= 10 at 100 Hz)
    lam_hover=5.0,               # secondary gain
    hover_weights=[1, 1, 1, 1, 1, 1],  # LS weights of hover rows [x y z | rot_x rot_y rot_z]
    tilt_max=0.4,                # [rad] tilt from the hover reference at which rot_x/y stiffen
    dip_max=0.25,                # [m] dip below the hover reference at which z stiffens
    lam_posture=2.0,             # tertiary gain
    sigma_margin=0.08,           # singularity margin: ramps in below 1.25 * this value
                                 # (0 disables); stacked with the hover (same priority)
    lam_margin=5.0,              # its gain (>= ~8 out-weighs the hover: arm-yaw flips in (b))
    eps=0.08,                    # damping starts when s_min < eps
    gamma0=0.08,                 # max damping (at s_min = 0)
    lock_base=False,             # True: drone frozen, arm alone does the task
    velocity_limits=True,        # scale u uniformly so no joint exceeds its URDF velocity
    v_B_max=2.0,                 # drone speed limit [m/s]
    w_B_max=2.0,                 # drone angular speed limit [rad/s]
    posture={},                  # arm posture goal by joint name; missing -> mid-range
    tuck={},                     # folded arm posture for takeoff/transit/landing (demo)
    sampling_force=[0.0, 0.0, -5.0],  # force the tip exerts on the ground [N] (diagnostics)
    wrist_joints=[],             # names of wrist joints (informational, for 6-DOF arms)
    gripper={},                  # {joint, open, closed}: jaw joint OUTSIDE the IK chain (6-DOF arm);
                                 # published by the nodes, opened while reaching, closed to grab
)


def load_config(path_or_dict=None):
    cfg = dict(DEFAULTS)
    if path_or_dict is None:
        return cfg
    if isinstance(path_or_dict, (str, os.PathLike)):
        import yaml
        with open(path_or_dict) as f:
            data = yaml.safe_load(f)
        data = data.get("controller", data)
    else:
        data = path_or_dict
    unknown = set(data) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"unknown controller config keys: {sorted(unknown)}")
    cfg.update(data)
    return cfg


def _joint_velocity_limits(urdf_xml, names):
    """<limit velocity=...> per joint (inf if absent). Parsed here so kinematics.py is untouched."""
    import xml.etree.ElementTree as ET
    lim = {}
    for j in ET.fromstring(urdf_xml).findall("joint"):
        el = j.find("limit")
        v = float(el.get("velocity")) if el is not None and el.get("velocity") else np.inf
        lim[j.get("name")] = v if v > 0 else np.inf
    return np.array([lim.get(nm, np.inf) for nm in names])


# ----------------------------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------------------------
class Controller:
    def __init__(self, urdf_xml, config=None, W=None, state=None):
        self.cfg = load_config(config)
        self.chain = KinematicChain(urdf_xml, self.cfg["base_link"], self.cfg["tip_link"])
        self.n = self.chain.dofs
        self.N = 6 + self.n
        self.names = self.chain.names
        self.set_weights(W)

        lo, hi = self.chain.lower, self.chain.upper
        mid = np.where(np.isfinite(lo) & np.isfinite(hi), 0.5 * (lo + hi), 0.0)
        post = self.cfg["posture"] or {}
        self.q_goal = self.joint_vector(post, mid)
        self.qdot_max = _joint_velocity_limits(urdf_xml, self.names)

        self.tool_axis = np.asarray(self.cfg["tool_axis"], float)
        self.tool_axis /= np.linalg.norm(self.tool_axis)
        self.m1 = 3 if self.cfg["primary"] == "position" else 5
        if self.cfg["primary"] not in ("position", "position+pointing"):
            raise ValueError(self.cfg["primary"])
        self.state = state or State(np.zeros(3), np.eye(3), self.q_goal.copy())

    def joint_vector(self, by_name, default=None):
        """{joint name: value} -> vector in chain order (missing -> default or q_goal)."""
        by_name = by_name or {}
        unknown = set(by_name) - set(self.names)
        if unknown:
            raise KeyError(f"joints not in chain {self.names}: {sorted(unknown)}")
        base = self.q_goal if default is None else default
        return np.array([by_name.get(nm, b) for nm, b in zip(self.names, base)], float)

    def set_weights(self, W):
        """Weight matrix W ((6+n) vector or matrix, ordering u = [v_B, w_B, qdot])."""
        self.W = W
        self.Wih = _inv_sqrt(W, self.N)

    # ---------------- kinematics of the whole system ----------------
    def fkin(self, state=None):
        """World-frame tip pose and full 6 x (6+n) tip Jacobian."""
        s = state or self.state
        pa, Ra, Jv, Jw = self.chain.fkin(s.q)
        p_tip = s.p_B + s.R_B @ pa
        R_tip = s.R_B @ Ra
        J = np.zeros((6, self.N))
        J[:3, :3] = np.eye(3)
        J[:3, 3:6] = -skew(p_tip - s.p_B)
        J[:3, 6:] = s.R_B @ Jv
        J[3:, 3:6] = np.eye(3)
        J[3:, 6:] = s.R_B @ Jw
        return p_tip, R_tip, J

    def tasks(self, refs, state=None):
        """Return [(J_i, e_i, v_i_desired)] for P1 (tip), P2 (hover), P3 (posture)."""
        s = state or self.state
        p_tip, R_tip, Jt = self.fkin(s)
        z3 = np.zeros(3)

        # P1: tip position (+ pointing)
        e1 = ep(refs.p_tip, p_tip)
        J1 = Jt[:3].copy()
        v1d = z3 if refs.v_tip is None else np.asarray(refs.v_tip, float)
        if self.m1 == 5:
            n = R_tip @ self.tool_axis
            nd = np.array([0.0, 0.0, -1.0]) if refs.n_tip is None else np.asarray(refs.n_tip, float)
            nd = nd / np.linalg.norm(nd)
            # two directions perpendicular to the tool axis: the spin about n is left free
            b1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
            b1 /= np.linalg.norm(b1)
            b2 = np.cross(n, b1)
            B = np.vstack([b1, b2])
            e_n = np.cross(n, nd)                           # pointing error (e_R for one axis)
            wd = z3 if refs.w_tip is None else np.asarray(refs.w_tip, float)
            J1 = np.vstack([J1, B @ Jt[3:]])
            e1 = np.r_[e1, B @ e_n]
            v1d = np.r_[v1d, B @ wd]

        # P2: hover pose (6D)
        RBd = np.eye(3) if refs.R_B is None else refs.R_B
        e2 = np.r_[ep(refs.p_B, s.p_B), eR(RBd, s.R_B)]
        J2 = np.hstack([np.eye(6), np.zeros((6, self.n))])
        v2d = np.r_[z3 if refs.v_B is None else refs.v_B, z3 if refs.w_B is None else refs.w_B]
        # task-space weights of the hover rows (GeneralizedInverse Sec. 2: each row is one term
        # of the least-squares cost; scaling a row by sqrt(w) weights that term by w). They only
        # matter when the hover cannot be met exactly: low-weight rows give way first.
        # Soft rows (tilt, dip) are bounded by a weight that stiffens smoothly as the tilt (angle
        # between body z and reference z) or the dip below the reference approaches its max:
        #   w_eff = w / max(1 - (x / x_max)^2, 0.01)
        w = np.asarray(self.cfg["hover_weights"], float).copy()
        tilt = float(np.arccos(np.clip(s.R_B[:, 2] @ RBd[:, 2], -1.0, 1.0)))
        dip = max(0.0, float(refs.p_B[2] - s.p_B[2]))
        stiff = lambda x, xm: 1.0 / max(1.0 - min(x / xm, 1.0) ** 2, 0.01)  # noqa: E731
        w[3:5] *= stiff(tilt, self.cfg["tilt_max"])
        w[2] *= stiff(dip, self.cfg["dip_max"])
        self.tilt, self.dip = tilt, dip
        self.row_w = [np.ones(len(e1)), w, np.ones(self.n)]       # row weights per task

        # P3: arm posture
        qg = self.q_goal if refs.q_goal is None else np.asarray(refs.q_goal, float)
        e3 = qg - s.q
        J3 = np.hstack([np.zeros((self.n, 6)), np.eye(self.n)])
        v3d = np.zeros(self.n)

        out = [(J1, e1, v1d), (J2, e2, v2d), (J3, e3, v3d)]

        # Singularity margin (GeneralizedInverse Sec. 3.4 cost-function task), solved at the
        # SAME level as the hover: push sigma_min(Jv_arm) back up. Jacobian = gradient
        # d sigma_min / dq; its row WEIGHT is h^2 with a ramp h in [0, 1] that is 0 above
        # sigma_hi = 1.25 sigma_margin, so the task fades in smoothly (no switch).
        sm = self.cfg["sigma_margin"]
        self.margin_h = 0.0
        if sm > 0:
            if self.m1 == 5:              # 5D primary: margin on the arm's 5D tip Jacobian
                g, smin = self.sigma_gradient5(s.q)
            else:
                g, smin = self.sigma_gradient(s.q, Jt[:3, 6:], Jt[3:, 6:])
            sh = 1.25 * sm
            h = float(np.clip((sh - smin) / (sh - sm), 0.0, 1.0))
            Jm = np.zeros((1, self.N))
            Jm[0, 6:] = g
            out.append((Jm, np.array([sh - smin]), np.zeros(1)))
            self.row_w.append(np.array([h * h]))
            self.margin_h = h

        if self.cfg["lock_base"]:
            for J, _, _ in out:
                J[:, :6] = 0.0
        return p_tip, Jt, out

    def sigma_gradient(self, q, Jv=None, Jw=None):
        """d sigma_min(Jv_arm) / dq  =  u_min^T (dJv/dq_j) v_min   (SVD perturbation).
        dJv/dq_j is analytic, from the KinematicChain notes' columns Jv_i = e_i x (p - p_i):
            d Jv_i / d q_j = Jw_j x Jv_i   if j < i      (joint j rotates axis i and the lever)
                           = Jw_i x Jv_j   if j >= i     (joint j only moves the tip)
        valid for revolute and prismatic joints (Jw = 0 for prismatic). Jv, Jw may be given in
        any frame (e.g. world, R_B Jv): sigma and this gradient are rotation invariant."""
        if Jv is None:
            _, _, Jv, Jw = self.chain.fkin(q)
        U, S, Vt = np.linalg.svd(Jv)
        k = min(Jv.shape) - 1
        u, v = U[:, k], Vt[k]
        C = np.cross(Jw.T[:, None, :], Jv.T[None, :, :])      # C[a, b] = Jw_a x Jv_b
        M = C @ u                                             # M[a, b] = u . (Jw_a x Jv_b)
        upper = np.triu(np.ones((self.n, self.n), bool), 1)   # a < b
        # g_j = sum_{i>j} v_i M[j, i] + sum_{i<=j} v_i M[i, j]
        g = (M * upper) @ v + (M.T * ~upper) @ v
        return g, S[k]

    def sigma5(self, q):
        """sigma_min of the arm's 5D (position + pointing) tip Jacobian [Jv; B Jw], B: two unit
        vectors perpendicular to the tool axis n. sigma is independent of which B is picked
        (any other choice is a rotation of those two rows), so it is a smooth function of q."""
        _, Ra, Jv, Jw = self.chain.fkin(q)
        n = Ra @ self.tool_axis
        b1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        b1 /= np.linalg.norm(b1)
        B = np.vstack([b1, np.cross(n, b1)])
        return np.linalg.svd(np.vstack([Jv, B @ Jw]), compute_uv=False)[-1]

    def sigma_gradient5(self, q, h=1e-6):
        """d sigma5 / dq by central differences (B depends on q through n, so the analytic
        column formula of sigma_gradient does not apply directly). 2n chain evaluations."""
        g = np.zeros(self.n)
        for j in range(self.n):
            dq = np.zeros(self.n); dq[j] = h
            g[j] = (self.sigma5(q + dq) - self.sigma5(q - dq)) / (2 * h)
        return g, self.sigma5(q)

    # ---------------- statics: force duality (KinematicChain notes: same J) ----------------
    def static_torques(self, F, M=None, state=None, J=None):
        """Generalized forces that hold the tip wrench [F; M] (world frame, exerted BY the tip):
        tau = J^T [F; M]  (virtual work: tau . u = F . v_tip + M . w_tip).
        Returns (base wrench [force; moment about p_B] (6), arm joint torques (n)).
        Duality: for F along a left singular vector u_i of the arm Jacobian, |tau_arm| = s_i,
        so near a singularity the arm holds forces along u_min with ~zero torque, exactly
        where it cannot move."""
        F = np.asarray(F, float)
        M = np.zeros(3) if M is None else np.asarray(M, float)
        if J is None:
            _, _, J = self.fkin(state)
        tau = J.T @ np.r_[F, M]
        return tau[:6], tau[6:]

    # ---------------- the solver ----------------
    def solve(self, tasks, lam, mode=None, form=None, weights=None):
        """Generalized velocity u for the given task stack. Returns (u, {name: InvInfo}).
        weights: row weights per task (default: those of the last tasks() call)."""
        mode = mode or self.cfg["mode"]
        form = form or self.cfg["priority_form"]
        eps, g0 = self.cfg["eps"], self.cfg["gamma0"]
        (J1, e1, v1d), (J2, e2, v2d), (J3, e3, v3d) = tasks[:3]
        v1 = v1d + lam * e1                             # reference velocities v = v_d + lambda e
        v2 = v2d + self.cfg["lam_hover"] * e2
        v3 = v3d + self.cfg["lam_posture"] * e3
        I = np.eye(self.N)
        if weights is None:
            weights = getattr(self, "row_w", None)
        if weights is None or len(weights) != len(tasks):
            weights = [np.ones(len(t[1])) for t in tasks]
        inv = lambda J, w, m="damped", r=None: level_inverse(  # noqa: E731
            J, w, self.Wih, m, eps, g0, r)
        info = {}

        if mode in ("pinv", "damped"):
            # Flat stack: tip and hover rows in one least-squares problem (no priority).
            Js = np.vstack([J1, J2])
            Jsi, info["stack"] = inv(Js, np.r_[weights[0], weights[1]], mode)
            return Jsi @ np.r_[v1, v2], info

        if mode != "damped+priority":
            raise ValueError(mode)

        # priority order: tip > (hover + singularity margin) > posture
        order = [("J1", J1, v1, weights[0])]
        if len(tasks) > 3:            # level 2 = hover + singularity margin, one LS problem
            Jm, em, vmd = tasks[3]
            order.append(("J2", np.vstack([J2, Jm]), np.r_[v2, vmd + self.cfg["lam_margin"] * em],
                          np.r_[weights[1], weights[3]]))
        else:
            order.append(("J2", J2, v2, weights[1]))
        order.append(("J3", J3, v3, weights[2]))

        # Design rule: DAMPED inverses decide how much of a task is executed (they act on
        # task velocities); null-space PROJECTORS decide who may act where and are always
        # EXACT (Moore-Penrose). A projector built from a damped inverse would leak the
        # singular direction to every lower task, which then out-weighs the higher one there.
        def proj(J, w):               # exact projector onto the null space of the live rows
            Jl = J[np.asarray(w) > 0]
            return Jl.size and weighted_inverse(Jl, self.Wih, "pinv", eps, g0)[0] @ Jl
        if form == "projected":
            # notes:  u = J1# v1 + N1 [ J2# v2 + N2 [ J3# v3 + ... ] ]   (nested from the bottom)
            u = np.zeros(self.N)
            for name, J, v, w in reversed(order):
                Ji, info[name] = inv(J, w)
                u = Ji @ v + (I - proj(J, w)) @ u
            return u, info
        if form != "restricted":
            raise ValueError(form)
        # each task restricted to the null space of all higher ones:
        #   u <- u + (J_k N)# (v_k - J_k u),   N <- N - (J_k N)^+ (J_k N)
        # (first pass: N = I, so u1 = J1# v1 and N1 = I - J1^+ J1)
        u, N = np.zeros(self.N), I
        for name, J, v, w in order:
            JN = J @ N
            JNi, info[name + "N"] = inv(JN, w, r=round(np.trace(N)))   # N exact: trace = rank
            u = u + JNi @ (v - J @ u)
            N = N - proj(JN, w)
        return u, info

    # ---------------- one control cycle ----------------
    def step(self, t, dt, refs, mode=None, form=None):
        """One cycle of velocity IK (IK notes Sec. 5). Returns (new State, Diagnostics)."""
        s = self.state
        lam = self.cfg["lam"] if self.cfg["lam"] is not None else 0.1 / dt
        p_tip, Jt, tasks = self.tasks(refs, s)

        # Joint limits by clamping: an arm joint that would cross its limit is driven exactly
        # to the limit, its column is removed from every task Jacobian and its motion is
        # subtracted from every task velocity; then we re-solve. The remaining DOFs (incl.
        # the drone) still satisfy the tasks exactly, instead of a silent clip afterwards.
        lo, hi = self.chain.lower, self.chain.upper
        sat = np.zeros(self.n, bool)
        u_sat = np.zeros(self.N)
        for _ in range(self.n + 1):
            cols = 6 + np.flatnonzero(sat)
            red = []
            for J, e, vd in tasks:
                Jm = J.copy()
                Jm[:, cols] = 0.0
                red.append((Jm, e, vd - J @ u_sat))
            u, info = self.solve(red, lam, mode, form)
            u = u + u_sat
            q_new = s.q + dt * u[6:]
            new = ~sat & ((q_new < lo) | (q_new > hi))
            if not new.any():
                break
            sat |= new
            u_sat[:] = 0.0
            u_sat[6:][sat] = (np.clip(q_new, lo, hi)[sat] - s.q[sat]) / dt
        self.saturated = [nm for nm, b in zip(self.names, sat) if b]

        # Velocity limits by UNIFORM scaling of u: the direction (hence every task and the
        # priority between them, i.e. the path) is kept, only the speed along it drops
        # (Trajectories notes: path vs. timing s(t)). Diagnostics keep the commanded |qdot|.
        qdot_cmd = np.linalg.norm(u[6:])
        k = 1.0
        if self.cfg["velocity_limits"]:
            ratios = np.r_[np.linalg.norm(u[:3]) / self.cfg["v_B_max"],
                           np.linalg.norm(u[3:6]) / self.cfg["w_B_max"],
                           np.abs(u[6:]) / self.qdot_max]
            k = 1.0 / max(1.0, ratios.max())
            u = k * u

        # diagnostics: SVD of the arm's part of the tip task (world frame) -> singular direction
        Jarm = tasks[0][0][:, 6:]          # (R_B Jv_arm) for 3D, plus pointing rows for 5D
        _, ainfo = svd_inverse(Jarm, "pinv")

        # integrate: no Euler angles, R_B stays on SO(3)
        vB, wB, qd = u[:3], u[3:6], u[6:]
        new = State(s.p_B + dt * vB, exp_so3(wB, dt) @ s.R_B,
                    np.clip(s.q + dt * qd, self.chain.lower, self.chain.upper))
        self.state = new
        wrench_B, tau_arm = self.static_torques(self.cfg["sampling_force"], J=Jt)
        diag = Diagnostics(
            sigma_min=ainfo.s_min, cond=ainfo.cond, u_min=ainfo.u_min[:3],
            qdot_norm=float(np.linalg.norm(u)), qdot_arm_norm=float(np.linalg.norm(qd)),
            e1=tasks[0][1], e2=tasks[1][1], e3=tasks[2][1],
            gamma=max((i.gamma for i in info.values()), default=0.0),
            solver=info, p_tip=p_tip, u=u, qdot_cmd_arm_norm=float(qdot_cmd), scale=k,
            saturated=list(self.saturated), tau_arm=tau_arm, base_wrench=wrench_B,
            margin_h=self.margin_h, tilt=self.tilt, dip=self.dip)
        return new, diag
