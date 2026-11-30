'''aerial_sampler.py

   Aerial sampler: a quadrotor with a sampling arm flies to ground samples, hovers and
   reaches each sample with the arm, then returns and lands.  ONE task-priority velocity
   IK moves drone and arm together (velocity IK + generalized inverse, 133a notes).

   Task stack (GeneralizedInverse Sec. 3):   tip  >  (hover + singularity margin)  >  posture

   The drone pose is a transform T_B = (p_B, R_B) (no fictitious joints, no Euler angles).
   The math (class Trajectory) runs without ROS; the node at the bottom only publishes.

   Node:        /aerial_sampler
   Publish:     /joint_states           sensor_msgs/JointState      (arm joints)
                /tf                     world -> base_link          (drone pose T_B)
                /aerial_sampler/markers visualization_msgs/MarkerArray

'''
import numpy as np
from itertools import permutations

from drone_sampler.kinematics import KinematicChain, rot_axis
from drone_sampler.trajectory import goto5, duration_for


#
#   Constants
#
DT        = 0.01                        # 100 Hz
LAM       = 0.1 / DT                    # tip error gain (InverseKinematics Sec. 3.2)
LAM_HOVER = 5.0                         # hover error gain
LAM_POST  = 2.0                         # posture gain
LAM_MARG  = 5.0                         # singularity-margin gain (3-DOF; 6-DOF: 8.0)
EPS       = 0.08                        # damping starts when sigma < EPS ...
GAMMA0    = 0.08                        # ... and reaches GAMMA0 at sigma = 0
SIG_MARG  = 0.08                        # margin ramps in below 1.25 * SIG_MARG
W_HOVER   = np.array([1, 1, 0.2, 0.02, 0.02, 1.0])   # hover rows [x y z | rot x y z]
TILT_MAX  = 0.4                         # rad: tilt rows stiffen as the tilt nears this
DIP_MAX   = 0.25                        # m:   z row stiffens as the dip nears this
V_MAX, W_MAX = 2.0, 2.0                 # drone speed limits (m/s, rad/s)
G         = 9.81

# The two arms (URDF arm:=3dof | arm:=6dof). Same numbers as config/controller*.yaml.
#   3dof: yaw-pitch-pitch + sampler tube, primary task = tip position (3D)
#   6dof: sh0 sh1 el0 el1 wr0 wr1 + gripper f1x, primary = position + pointing (5D):
#         the gripper must come down onto the sample vertically.
ARMS = {
    '3dof': dict(tip='sampler_tip', pointing=False, tool=[0, 0, -1], lam_marg=LAM_MARG, gripper=None,
                 posture={'arm_yaw': 0.0, 'arm_shoulder': 0.4,  'arm_elbow': -1.6},    # reaching
                 tuck   ={'arm_yaw': 0.0, 'arm_shoulder': 0.25, 'arm_elbow': -2.4}),   # folded
    '6dof': dict(tip='gripper_tip', pointing=True, tool=[1, 0, 0], lam_marg=8.0,
                 gripper=('f1x', -0.9, 0.0),                                           # open, closed
                 posture={'sh0': 0.0, 'sh1': 0.4,   'el0': -1.6,  'el1': 0.0, 'wr0': 1.2, 'wr1': 0.0},
                 tuck   ={'sh0': 0.0, 'sh1': -0.15, 'el0': -2.55, 'el1': 0.0, 'wr0': 1.7, 'wr1': 0.0}),
}
DOWN      = np.array([0.0, 0.0, -1.0])
Z_GROUND, Z_CRUISE, Z_HOVER = 0.19, 1.2, 0.55
NEAR, FAR = 0.15, 0.72                  # hover point this far short of the sample
FAR_LAST  = True                        # hover the LAST sample too far -> drone tilts + dips
V_TRANSIT, V_VERTICAL = 1.5, 0.6


#
#   Helpers (TransformHelpers style)
#
def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

def vee(S):
    return np.array([S[2, 1], S[0, 2], S[1, 0]])

def eR(Rd, R):          # orientation error (InverseKinematics Sec. 7)
    return 0.5 * sum(np.cross(R[:, i], Rd[:, i]) for i in range(3))

def expR(w, dt):        # Rot(w/|w|, |w| dt), Rodrigues
    th = np.linalg.norm(w) * dt
    return np.eye(3) if th < 1e-12 else rot_axis(w / np.linalg.norm(w), th)

def quintic(t, T, p0, pf):
    # Rest-to-rest quintic spline (Trajectories Sec. 2.4): position, velocity, acceleration.
    p0, pf = np.asarray(p0, float), np.asarray(pf, float)
    s = np.clip(t / T, 0.0, 1.0)
    p, v = goto5(t, T, p0, pf)
    return p, v, (pf - p0) * (60*s - 180*s**2 + 120*s**3) / T**2

def thrust_attitude(a, yaw):
    # Quadrotor attitude from acceleration (flatness): b3 = (a + g z)/|a + g z|, heading yaw.
    b3 = a + np.array([0, 0, G])
    b3 = b3 / np.linalg.norm(b3)
    b2 = np.cross(b3, [np.cos(yaw), np.sin(yaw), 0.0])
    b2 = b2 / np.linalg.norm(b2)
    return np.column_stack([np.cross(b2, b3), b2, b3])

def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def perp_basis(n):
    # Two unit vectors perpendicular to the tool axis n (the spin about n is left free).
    b1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    b1 = b1 / np.linalg.norm(b1)
    return np.vstack([b1, np.cross(n, b1)])

def blend_dir(t, T, n0, n1):
    # Tool axis turning from n0 to n1 (quintic timing): n = m/|m|, m = (1-s) n0 + s n1,
    # ndot = (I - n n^T) mdot / |m|, angular velocity w = n x ndot.
    n0, n1 = np.asarray(n0, float), np.asarray(n1, float)
    s, sd = (x[0] for x in goto5(t, T, [0.0], [1.0]))
    m = (1 - s) * n0 + s * n1
    n = m / np.linalg.norm(m)
    ndot = (np.eye(3) - np.outer(n, n)) @ (n1 - n0) * sd / np.linalg.norm(m)
    return n, np.cross(n, ndot)


#
#   Planner: random samples and the shortest visiting order
#
def random_balls(n=3, rmin=0.8, rmax=2.0, sep=0.5):
    # n random (x, y) points rmin..rmax from home, at least sep apart.
    balls = []
    while len(balls) < n:
        r, a = np.random.uniform(rmin, rmax), np.random.uniform(0, 2*np.pi)
        p = np.array([r*np.cos(a), r*np.sin(a)])
        if all(np.linalg.norm(p - b) >= sep for b in balls):
            balls.append(p)
    return balls

def shortest_order(balls):
    # Try every visit order (3! = 6): home -> balls -> home.  Keep the shortest.
    def length(order):
        pts = [np.zeros(2)] + [balls[i] for i in order] + [np.zeros(2)]
        return sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:]))
    return min(permutations(range(len(balls))), key=length)


#
#   Generalized inverses (GeneralizedInverse Sec. 1.6 and 2.5)
#
def pinv(A):
    # Moore-Penrose via the SVD (singular values below a tiny cut-off count as zero).
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    Sd = np.array([1/s if s > 1e-9 * max(1.0, S[0]) else 0.0 for s in S])
    return Vt.T @ np.diag(Sd) @ U.T

def damped_inverse(A, w, rank):
    # Damped WEIGHTED least squares: argmin |S(v - A u)|^2 + gamma^2 |u|^2, S = diag(sqrt(w)).
    # gamma comes from sigma_r of the UNWEIGHTED A, r = min(rows, rank of the free space), so
    # soft rows and overdetermined levels never look singular: gamma = 0 away from singularities.
    Ainv, live = np.zeros((A.shape[1], A.shape[0])), w > 0
    if not live.any():
        return Ainv
    S0 = np.linalg.svd(A[live], compute_uv=False)
    smin, smax = S0[max(1, min(len(S0), rank)) - 1], S0[0]
    gamma = 0.0
    if smin < EPS and smax > 1e-9 * max(1.0, smax):
        gamma = GAMMA0 * np.sqrt(1 - (smin / EPS)**2)
    sw = np.sqrt(w[live])
    U, S, Vt = np.linalg.svd(sw[:, None] * A[live], full_matrices=False)
    tw = 1e-9 * max(1.0, S[0])
    Sd = S / (S**2 + gamma**2) if gamma > 0 else np.where(S > tw, 1 / np.maximum(S, tw), 0.0)
    Ainv[:, live] = (Vt.T * Sd) @ U.T * sw
    return Ainv


#
#   Trajectory: mission splines + task-priority IK (no ROS in here)
#
class Trajectory():
    # Initialization.
    def __init__(self, urdf, samples=None, seed=None, arm=None):
        # Which arm: from the URDF (the 6-DOF arm has a gripper_tip frame) unless given.
        self.arm = arm or ('6dof' if '"gripper_tip"' in urdf else '3dof')
        A = ARMS[self.arm]
        self.pointing, self.lam_marg, self.gripper = A['pointing'], A['lam_marg'], A['gripper']
        self.tool = np.array(A['tool'], float)
        # Arm chain base_link -> tip (same fkin interface as the course's KinematicChain).
        self.chain = KinematicChain(urdf, 'base_link', A['tip'])
        self.jointnames = self.chain.names
        self.n, self.N  = self.chain.dofs, 6 + self.chain.dofs
        lo, hi = self.chain.lower, self.chain.upper
        mid    = np.where(np.isfinite(lo) & np.isfinite(hi), (lo + hi) / 2, 0.0)
        self.qpost = np.array([A['posture'].get(j, m) for j, m in zip(self.jointnames, mid)])
        self.qtuck = np.array([A['tuck'].get(j, m) for j, m in zip(self.jointnames, mid)])
        self.rtuck, Rtuck = self.chain.fkin(self.qtuck)[:2]   # tip offset in base_link
        self.ntuck = Rtuck @ self.tool                        # tool axis when tucked
        self.qdmax = velocity_limits(urdf, self.jointnames)

        # Samples (x, y, far) and visit order: the planner, or a fixed list for testing.
        if samples is None:
            if seed is not None:
                np.random.seed(seed)
            balls   = random_balls()
            order   = shortest_order(balls)
            samples = [(*balls[i], FAR_LAST and k == len(order)-1) for k, i in enumerate(order)]
        self.samples = [np.array([x, y, 0.0]) for x, y, _ in samples]

        # Mission segments:
        #   (name, T, drone p0, p1, yaw0, yaw1, tip p0, p1, posture, sample, tool n0, n1).
        home_g, home_c = np.array([0, 0, Z_GROUND]), np.array([0, 0, Z_CRUISE])
        Tv = lambda a, b: duration_for(a, b, vmax=V_VERTICAL, Tmin=2.0)
        Th = lambda a, b, dy: max(duration_for(a, b, vmax=V_TRANSIT, Tmin=2.0),
                                  1.875 * abs(dy) / 1.5)      # also bounds the yaw rate
        fly  = lambda name, T, p0, p1, y0, y1: (name, T, p0, p1, y0, y1,
                                                None, None, None, None, None, None)
        segs = [fly('idle', 1.0, home_g, home_g, 0, 0),
                fly('takeoff', Tv(home_g, home_c), home_g, home_c, 0, 0)]
        prev, yaw = home_c, 0.0
        for i, (smp, (_, _, far)) in enumerate(zip(self.samples, samples)):
            above = np.array([smp[0], smp[1], Z_CRUISE])
            u     = (smp[:2] - prev[:2]) / np.linalg.norm(smp[:2] - prev[:2])
            ynew  = yaw + wrap(np.arctan2(u[1], u[0]) - yaw)  # turn to face the sample
            off   = FAR if far else NEAR
            hover = np.array([smp[0] - off*u[0], smp[1] - off*u[1], Z_HOVER])
            Rlvl  = thrust_attitude(np.zeros(3), ynew)           # level, facing the sample
            tuck, ntk = hover + Rlvl @ self.rtuck, Rlvl @ self.ntuck
            q     = self.qpost
            segs += [fly('transit', Th(prev, above, ynew-yaw), prev, above, yaw, ynew),
                     fly('descend', Tv(above, hover), above, hover, ynew, ynew),
                     ('reach', 4.0 if far else 3.0, hover, hover, ynew, ynew, tuck, smp, q, i,
                      ntk, DOWN),
                     ('sample', 3.0 if far else 2.0, hover, hover, ynew, ynew, smp, smp, q, i,
                      DOWN, DOWN),
                     ('retract', 3.0, hover, hover, ynew, ynew, smp, tuck, self.qtuck, i,
                      DOWN, ntk),
                     fly('ascend', Tv(hover, above), hover, above, ynew, ynew)]
            prev, yaw = above, ynew
        d = home_c[:2] - prev[:2]
        yh = yaw + wrap(np.arctan2(d[1], d[0]) - yaw)
        segs += [fly('return', Th(prev, home_c, yh-yaw), prev, home_c, yaw, yh),
                 fly('land', Tv(home_c, home_g), home_c, home_g, yh, yh)]
        self.segs   = segs
        self.tstart = np.cumsum([0.0] + [s[1] for s in segs])
        self.tend   = self.tstart[-1]

        # Initial state: drone on its skids, level, arm tucked.
        self.pB, self.RB, self.q = home_g.copy(), np.eye(3), self.qtuck.copy()
        self.done = set()

    # Segment at time t (the last one is held after landing).
    def segment(self, t):
        k = min(int(np.searchsorted(self.tstart, t, side='right')) - 1, len(self.segs) - 1)
        return self.segs[k], min(t - self.tstart[k], self.segs[k][1])

    # Drone reference: quintic position, attitude from acceleration + yaw (flatness).
    def drone_ref(self, t):
        seg, tau = self.segment(max(t, 0.0))
        p, v, a = quintic(tau, seg[1], seg[2], seg[3])
        yaw     = quintic(tau, seg[1], [seg[4]], [seg[5]])[0][0]
        return p, v, thrust_attitude(a, yaw)

    # Evaluate at time t: references -> IK -> integrate.  Returns None when the mission ends.
    def evaluate(self, t, dt):
        if t > self.tend + 1.0:
            return None

        # Spline references.  w_d from [w]x = Rdot R^T (InverseKinematics Sec. 6).
        seg, tau   = self.segment(t)
        pBd, vBd, RBd = self.drone_ref(t)
        h = 1e-3
        wBd = vee((self.drone_ref(t+h)[2] - self.drone_ref(t-h)[2]) / (2*h) @ RBd.T)
        if seg[6] is None:                                 # arm tucked, tip rides along
            r = RBd @ self.rtuck
            ptipd, vtipd, qgoal = pBd + r, vBd + np.cross(wBd, r), self.qtuck
            nd, wd = RBd @ self.ntuck, wBd                 # tool axis rides along too
        else:
            ptipd, vtipd, _ = quintic(tau, seg[1], seg[6], seg[7])
            qgoal = seg[8]
            nd, wd = blend_dir(tau, seg[1], seg[10], seg[11])
        if seg[0] == 'sample':
            self.done.add(seg[9])

        # Tip Jacobian of the whole system, u = [v_B, w_B, qdot] (KinematicChain Sec. 6).
        pa, Ra, Jv, Jw = self.chain.fkin(self.q)
        ptip = self.pB + self.RB @ pa
        Jva, Jwa = self.RB @ Jv, self.RB @ Jw
        J1 = np.hstack([np.eye(3), -skew(ptip - self.pB), Jva])
        e1, v1d = ptipd - ptip, vtipd

        # 6-DOF arm: + pointing (2 rows), tool axis n onto nd; the spin about n stays free.
        if self.pointing:
            n = self.RB @ Ra @ self.tool
            B = perp_basis(n)
            J1  = np.vstack([J1, B @ np.hstack([np.zeros((3, 3)), np.eye(3), Jwa])])
            e1  = np.r_[e1, B @ np.cross(n, nd / np.linalg.norm(nd))]
            v1d = np.r_[v1d, B @ wd]

        # P2 hover (6 rows, weighted: tilt and dip are cheap but bounded).
        J2 = np.hstack([np.eye(6), np.zeros((6, self.n))])
        e2 = np.r_[pBd - self.pB, eR(RBd, self.RB)]
        tilt = np.arccos(np.clip(self.RB[:, 2] @ RBd[:, 2], -1, 1))
        dip  = max(0.0, pBd[2] - self.pB[2])
        stiff = lambda x, xm: 1 / max(1 - min(x / xm, 1)**2, 0.01)
        w2 = W_HOVER * np.r_[1, 1, stiff(dip, DIP_MAX), stiff(tilt, TILT_MAX),
                             stiff(tilt, TILT_MAX), 1]

        # Singularity margin (cost-function task, GeneralizedInverse Sec. 3.4), same level as
        # the hover: row = d sigma_min / dq, weight h^2 fading in below 1.25 * SIG_MARG.
        if self.pointing:      # 6-DOF: the singularity that matters is that of the 5D task
            g, sig, umin = self.sigma_gradient5(self.q)
        else:
            g, sig, umin = sigma_gradient(Jva, Jwa)
        hm = np.clip((1.25*SIG_MARG - sig) / (0.25*SIG_MARG), 0, 1)
        Jm = np.r_[np.zeros(6), g][None, :]

        # Task levels (J, reference velocity v = v_d + lambda e, row weights).
        levels = [(J1, v1d + LAM * e1, np.ones(len(e1))),
                  (np.vstack([J2, Jm]),
                   np.r_[np.r_[vBd, wBd] + LAM_HOVER * e2, self.lam_marg * (1.25*SIG_MARG - sig)],
                   np.r_[w2, hm**2]),
                  (np.hstack([np.zeros((self.n, 6)), np.eye(self.n)]),
                   LAM_POST * (qgoal - self.q), np.ones(self.n))]

        # Joint limits: clamp saturating joints (remove their columns), then re-solve.
        lo, hi = self.chain.lower, self.chain.upper
        sat, usat = np.zeros(self.n, bool), np.zeros(self.N)
        for _ in range(self.n + 1):
            cols = 6 + np.flatnonzero(sat)
            u = usat + self.solve([(np.where(np.isin(np.arange(self.N), cols), 0, J),
                                    v - J @ usat, w) for J, v, w in levels])
            qn  = self.q + dt * u[6:]
            new = ~sat & ((qn < lo) | (qn > hi))
            if not new.any():
                break
            sat |= new
            usat[:] = 0.0
            usat[6:][sat] = (np.clip(qn, lo, hi)[sat] - self.q[sat]) / dt

        # Velocity limits: scale u uniformly (same path, slower timing).
        u = u / max(1.0, np.linalg.norm(u[:3]) / V_MAX, np.linalg.norm(u[3:6]) / W_MAX,
                    *(np.abs(u[6:]) / self.qdmax))

        # Integrate: T_B stays a proper transform (no Euler angles), q within limits.
        qdot     = u[6:]
        self.pB  = self.pB + dt * u[:3]
        self.RB  = expR(u[3:6], dt) @ self.RB
        self.q   = np.clip(self.q + dt * qdot, lo, hi)
        return (self.q, qdot, self.pB, self.RB, ptip, ptipd, sig, umin, seg[0])

    # sigma_min of the arm's 5D tip Jacobian [Jv; B Jw] and its gradient (central differences;
    # B depends on q through the tool axis). sigma does not depend on which B is picked.
    def sigma5(self, q):
        _, Ra, Jv, Jw = self.chain.fkin(q)
        J = np.vstack([Jv, perp_basis(Ra @ self.tool) @ Jw])
        U, S, _ = np.linalg.svd(J)
        return S[-1], U[:3, -1]

    def sigma_gradient5(self, q, h=1e-6):
        I = np.eye(self.n) * h
        g = np.array([(self.sigma5(q + I[j])[0] - self.sigma5(q - I[j])[0]) / (2*h)
                      for j in range(self.n)])
        sig, u = self.sigma5(q)
        return g, sig, self.RB @ u

    # Gripper jaw (6-DOF arm): open while reaching, closes during the grab, closed otherwise.
    def jaw(self, t):
        if self.gripper is None:
            return None
        _, opened, closed = self.gripper
        seg, tau = self.segment(max(t, 0.0))
        if seg[0] == 'reach':
            return opened
        if seg[0] == 'sample':
            return goto5(tau, seg[1], [opened], [closed])[0][0]
        return closed

    # Restricted task priority (GeneralizedInverse Sec. 3):
    #   u <- u + (J_k N)# (v_k - J_k u),   N <- N - (J_k N)^+ (J_k N)
    # Damped inverses act on task velocities; the projectors N are exact (Moore-Penrose).
    def solve(self, levels):
        u, N = np.zeros(self.N), np.eye(self.N)
        for J, v, w in levels:
            JN = J @ N
            u  = u + damped_inverse(JN, w, round(np.trace(N))) @ (v - J @ u)
            JL = JN[w > 0]
            if JL.size:
                N = N - pinv(JL) @ JL
        return u


#
#   Kinematic helpers for the arm
#
def sigma_gradient(Jv, Jw):
    # sigma_min of Jv, its left singular vector, and d sigma_min / dq = u^T (dJv/dq_j) v with
    # dJv_i/dq_j = Jw_j x Jv_i (j < i) or Jw_i x Jv_j (j >= i)   (from the chain columns).
    U, S, Vt = np.linalg.svd(Jv)
    k = min(Jv.shape) - 1
    M = np.cross(Jw.T[:, None, :], Jv.T[None, :, :]) @ U[:, k]
    up = np.triu(np.ones(M.shape, bool), 1)
    return (M * up) @ Vt[k] + (M.T * ~up) @ Vt[k], S[k], U[:, k]

def velocity_limits(urdf, names):
    # <limit velocity=...> of each arm joint (kinematics.py only reads position limits).
    import xml.etree.ElementTree as ET
    lim = {j.get('name'): float(j.find('limit').get('velocity', 'inf'))
           for j in ET.fromstring(urdf).findall('joint') if j.find('limit') is not None}
    return np.array([lim.get(n, np.inf) or np.inf for n in names])


#
#   ROS node: run the trajectory at 100 Hz and publish (only imported when run)
#
def main(args=None):
    import rclpy
    from asyncio                import Future
    from rclpy.node             import Node
    from geometry_msgs.msg      import Point, TransformStamped
    from sensor_msgs.msg        import JointState
    from std_msgs.msg           import Header
    from visualization_msgs.msg import Marker, MarkerArray
    from tf2_ros                import TransformBroadcaster

    def quat(R):
        w = np.sqrt(max(1 + np.trace(R), 1e-12)) / 2
        x, y, z = vee(R - R.T) / (4*w)
        return x, y, z, w

    class TrajectoryNode(Node):
        def __init__(self, name, future):
            super().__init__(name)
            self.future = future
            self.declare_parameter('robot_description', '')
            self.traj = Trajectory(self.get_parameter('robot_description').value)
            self.trail = []
            self.umin  = None                                 # last arrow direction
            self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
            self.pubmark  = self.create_publisher(MarkerArray, '/aerial_sampler/markers', 10)
            self.tfbroad  = TransformBroadcaster(self)
            self.get_logger().info("Waiting for a /joint_states subscriber...")
            while not self.count_subscribers('/joint_states'):
                pass
            self.dt, self.t = DT, -DT
            self.now   = self.get_clock().now()
            self.timer = self.create_timer(self.dt, self.update)
            self.get_logger().info("Mission: %.1f s, samples %s" % (
                self.traj.tend, [tuple(np.round(s[:2], 2)) for s in self.traj.samples]))

        def update(self):
            self.t   = self.t + self.dt
            self.now = self.now + rclpy.time.Duration(seconds=self.dt)
            out = self.traj.evaluate(self.t, self.dt)
            if out is None:
                self.future.set_result("Trajectory has ended")
                return
            q, qdot, pB, RB, ptip, ptipd, sig, umin, phase = out
            header = Header(stamp=self.now.to_msg(), frame_id='world')
            names, pos, vel = list(self.traj.jointnames), q.tolist(), qdot.tolist()
            jaw = self.traj.jaw(self.t)
            if jaw is not None:                               # gripper jaw, outside the IK
                names, pos, vel = names + [self.traj.gripper[0]], pos + [float(jaw)], vel + [0.0]
            self.pubjoint.publish(JointState(header=header, name=names,
                                             position=pos, velocity=vel))
            tf = TransformStamped(header=header, child_frame_id='base_link')
            tf.transform.translation.x, tf.transform.translation.y, \
                tf.transform.translation.z = map(float, pB)
            (tf.transform.rotation.x, tf.transform.rotation.y,
             tf.transform.rotation.z, tf.transform.rotation.w) = map(float, quat(RB))
            self.tfbroad.sendTransform(tf)
            if round(self.t / self.dt) % 5 == 0:             # markers at 20 Hz
                self.trail.append(Point(x=float(ptip[0]), y=float(ptip[1]), z=float(ptip[2])))
                self.pubmark.publish(self.markers(header, pB, ptip, ptipd, sig, umin, phase))

        def markers(self, header, pB, ptip, ptipd, sig, umin, phase):
            P = lambda p: p if isinstance(p, Point) else Point(x=float(p[0]), y=float(p[1]),
                                                                 z=float(p[2]))
            def mk(i, typ, rgba, scale, pos=None, pts=()):
                m = Marker(header=header, ns='aerial_sampler', id=i, type=typ)
                m.pose.orientation.w = 1.0
                m.scale.x, m.scale.y, m.scale.z = scale
                m.color.r, m.color.g, m.color.b, m.color.a = rgba
                if pos is not None:
                    m.pose.position = P(pos)
                m.points = [P(p) for p in pts]
                return m
            arr = [mk(10+i, Marker.CYLINDER, (0.1, 0.8, 0.3, 1) if i in self.traj.done
                      else (0.95, 0.65, 0.0, 1), (0.14, 0.14, 0.012), pos=s)   # samples
                   for i, s in enumerate(self.traj.samples)]
            arr.append(mk(1, Marker.SPHERE, (0.15, 0.5, 0.95, 0.9), (0.045,)*3, pos=ptipd))
            arr.append(mk(2, Marker.LINE_STRIP, (0.0, 0.72, 0.58, 0.9), (0.008, 0, 0),
                          pts=self.trail))
            # Singular direction u_min at the tip, length ~ 1/sigma_min; red below EPS.
            # The SVD fixes u_min only up to its sign: keep the arrow's sign continuous,
            # otherwise it flips up/down between frames although the arm moves smoothly.
            if self.umin is not None and umin @ self.umin < 0:
                umin = -umin
            self.umin = umin
            L = float(np.clip(0.03 / max(sig, 1e-6), 0.12, 0.6))
            arr.append(mk(3, Marker.ARROW, (0.93, 0.2, 0.2, 1) if sig < EPS else
                          (0.2, 0.85, 0.4, 1), (0.025, 0.055, 0.08), pts=[ptip, ptip + L*umin]))
            m = mk(4, Marker.TEXT_VIEW_FACING, (1, 1, 1, 1), (0, 0, 0.1), pos=pB + [0, 0, 0.5])
            m.text = "%s   sigma_min %.3f" % (phase, sig)
            return MarkerArray(markers=arr + [m])

    rclpy.init(args=args)
    future = Future()
    node = TrajectoryNode('aerial_sampler', future)
    rclpy.spin_until_future_complete(node, future)
    node.get_logger().info("Stopping: " + (future.result() if future.done() else "Interrupted"))
    node.timer.destroy()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
