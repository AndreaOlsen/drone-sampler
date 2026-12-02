'''aerial_sampler.py

   A quadrotor with a 6-DOF arm flies to three ground samples; it descends while the gripper
   reaches down, grabs, then rises while the arm tucks.  The last sample is out of reach.

   u = [v_B, w_B, qdot] (drone 6 + arm 6).  The drone pose is the transform T_B = (p_B, R_B).
   qdot = J1# v1 + (I - J1# J1) [ J2# v2 + (I - J2# J2) qdot3 ]   (GeneralizedInverse Sec. 3)
     1 = grab: tip position + pointing,  2 = hover (x, y, attitude),  3 = posture

   Node:        /aerial_sampler
   Publish:     /joint_states           sensor_msgs/JointState
                /tf                     world -> base_link
                /aerial_sampler/markers visualization_msgs/MarkerArray
                /condition              std_msgs/Float64
   Parameters:  robot_description (URDF), base free | locked, inverse damped | pinv, gamma
'''
import rclpy
import numpy as np

from asyncio                    import Future
from rclpy.node                 import Node
from sensor_msgs.msg            import JointState
from geometry_msgs.msg          import TransformStamped
from std_msgs.msg               import Header, Float64
from visualization_msgs.msg     import Marker, MarkerArray
from tf2_ros                    import TransformBroadcaster
from urdf_parser_py.urdf        import Robot

from drone_sampler.TransformHelpers import *
from drone_sampler.TrajectoryUtils  import goto5
from drone_sampler.KinematicChain import KinematicChain


#
#   Constants
#
RATE      = 100.0                       # Hz
LAM       = 0.1 * RATE                  # error gain lambda = 0.1/dt (InverseKinematics Sec. 3.2)
LAM_HOVER = 5.0                         # hover error gain (GeneralizedInverse Sec. 3.1)
LAM_POST  = 2.0                         # posture gain      (GeneralizedInverse Sec. 3.3)
GAMMA     = 0.1                         # damping (GI Sec. 4(c)): 0.01 too small, 1.0 too large
L_ARM     = 0.63                        # arm length (arm6.xacro): scales Jv for the condition number

JOINTS = ['sh0', 'sh1', 'el0', 'el1', 'wr0', 'wr1']    # checked against the URDF by the chain
QREACH = np.array([0.0, 0.4,  -1.6,  0.0, 1.2, 0.0])     # posture while reaching
QTUCK  = np.array([0.0, -0.15, -2.55, 0.0, 1.7, 0.0])     # folded arm for flying
TOOL   = nx()                           # tool axis = x of gripper_tip
JAW    = ('f1x', -0.9, 0.0)             # gripper jaw (not in the IK): open, closed

SAMPLES = [pxyz(1.6, 0.9, 0.0), pxyz(2.6, -0.5, 0.0), pxyz(1.2, -1.4, 0.0)]
FAR     = [False, False, True]          # True: hover point too far, sample out of reach
Z_GROUND, Z_CRUISE, Z_HOVER = 0.19, 1.2, 0.55
NEAR, AWAY = 0.15, 0.72                 # hover point this far short of the sample
V_FLY, V_UPDOWN, W_YAW = 1.5, 0.6, 1.5  # peak speeds (m/s, m/s, rad/s)
N_TREES, C_REP, D_REP  = 4, 0.6, 0.8    # trees: count, repulsion gain, range [m] (HW7 2(d))
TREE_H, TREE_R         = 1.6, 0.08      # tree height (above cruise) and trunk radius [m]


#
#   Inverses: Moore-Penrose (GeneralizedInverse Sec. 1.4) or the damped inverse
#   J^T (J J^T + gamma^2 I)^-1 (GeneralizedInverse Sec. 1.5, 2.5)
#
def inverse(J, kind, gamma):
    if kind == 'pinv':
        return np.linalg.pinv(J)
    return J.T @ np.linalg.inv(J @ J.T + gamma**2 * np.eye(J.shape[0]))

# Quintic duration so the peak speed 1.875 d/T stays below vmax (Trajectories Sec. 2.4).
def duration(d, vmax):
    return max(2.0, 1.875 * np.linalg.norm(d) / vmax)

# Distance from point p to the segment a-b (all xy).
def segdist(p, a, b):
    t = np.clip((p-a) @ (b-a) / max((b-a) @ (b-a), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t*(b-a)))

# Shortest yaw angle from psi0 toward the horizontal direction d (2DOFKinematics Sec. 6.1).
def face(psi0, d):
    return psi0 + (np.arctan2(d[1], d[0]) - psi0 + np.pi) % (2*np.pi) - np.pi


#
#   Trajectory Class
#
class Trajectory():
    # Initialization.
    def __init__(self, node, urdf, base='free', kind='damped', gamma=GAMMA):
        (self.base, self.kind, self.gamma) = (base, kind, gamma)
        # Kinematic chain of the arm, base_link -> gripper_tip (KinematicChain Sec. 4-6),
        # and the joint limits from the URDF <limit> tags (KinematicChain Sec. 3).
        self.chain = KinematicChain(node, 'base_link', 'gripper_tip', JOINTS)
        lim = Robot.from_xml_string(urdf).joint_map
        (self.qmin, self.qmax) = np.array([[lim[j].limit.lower, lim[j].limit.upper] for j in JOINTS]).T
        (ptuck, Rtuck, _, _) = self.chain.fkin(QTUCK)
        (self.ptuck, self.ntuck) = (ptuck, Rtuck @ TOOL)  # tucked tip and tool axis in base_link

        # Segments (name, T, drone p0, p1, yaw0, yaw1, tip), tip = None (tucked) or (tip p0, p1,
        # tool axis n0, n1, posture q0, q1, sample); quintic, joined at rest (Trajectories Sec. 1.4, 2.4).
        ground, cruise = pxyz(0, 0, Z_GROUND), pxyz(0, 0, Z_CRUISE)
        self.segments = [('idle', 1.0, ground, ground, 0, 0, None),
                         ('takeoff', duration(cruise-ground, V_UPDOWN), ground, cruise, 0, 0, None)]
        (p, psi) = (cruise, 0.0)
        for (i, (s, far)) in enumerate(zip(SAMPLES, FAR)):
            above = pxyz(s[0], s[1], Z_CRUISE)
            d     = (above - p) / np.linalg.norm(above - p)       # horizontal approach direction
            psi1  = face(psi, d)
            hover = above - (AWAY if far else NEAR) * d + pxyz(0, 0, Z_HOVER - Z_CRUISE)
            tuck  = above + Rotz(psi1) @ ptuck                   # tucked tip, drone above (3DFrames Sec. 3.3)
            ntuck = Rotz(psi1) @ self.ntuck
            Tfly  = max(duration(above-p, V_FLY), 1.875 * abs(psi1-psi) / W_YAW)
            Tap   = max(duration(hover-above, V_UPDOWN), 4.0 if far else 3.0)  # drone + tip: one T (Traj. Sec. 3)
            self.segments += [
                ('transit',  Tfly, p, above, psi, psi1, None),
                ('approach', Tap, above, hover, psi1, psi1, (tuck, s, ntuck, -nz(), QTUCK, QREACH, i)),
                ('sample',   3.0 if far else 2.0, hover, hover, psi1, psi1, (s, s, -nz(), -nz(), QREACH, QREACH, i)),
                ('leave',    Tap, hover, above, psi1, psi1, (s, tuck, -nz(), ntuck, QREACH, QTUCK, i))]
            (p, psi) = (above, psi1)
        psi1 = face(psi, -p)
        self.segments += [('return', max(duration(cruise-p, V_FLY), 1.875*abs(psi1-psi)/W_YAW),
                           p, cruise, psi, psi1, None),
                          ('land', duration(ground-cruise, V_UPDOWN), cruise, ground, psi1, psi1, None)]
        self.tstart = np.cumsum([0.0] + [seg[1] for seg in self.segments])

        # Random trees: close to a flight line (so they matter), but not right on it,
        # and away from home, the samples and every waypoint.
        lines = [(seg[2][:2], seg[3][:2]) for seg in self.segments if seg[0] in ('transit', 'return')]
        keep  = [ground[:2]] + [s[:2] for s in SAMPLES] + [seg[3][:2] for seg in self.segments]
        self.trees = []
        while len(self.trees) < N_TREES:
            p = np.random.uniform([-0.5, -2.0], [3.2, 1.6])
            dline = min(segdist(p, a, b) for (a, b) in lines)
            if 0.15 < dline < 0.6 and min(np.linalg.norm(p - k) for k in keep) > 0.6 \
               and min([np.linalg.norm(p - t) for t in self.trees] + [9.0]) > 1.2:
                self.trees.append(p)

        # Initial state: drone on the ground, level; arm tucked.
        (self.pB, self.RB, self.q, self.done) = (ground, Reye(), QTUCK.copy(), set())

    # Declare the joint names (the IK joints plus the gripper jaw).
    def jointnames(self):
        return JOINTS + [JAW[0]]

    # The segment at time t and the time tau within it.
    def segment(self, t):
        k = min(np.searchsorted(self.tstart, t, side='right') - 1, len(self.segments) - 1)
        seg = self.segments[k]
        return (seg, min(t - self.tstart[k], seg[1]))

    # Evaluate at the given time.  Returns None when the mission is over.
    def evaluate(self, t, dt):
        if t > self.tstart[-1] + 1.0:
            return None
        ((name, T, p0, p1, psi0, psi1, tip), tau) = self.segment(t)

        # Desired drone motion: quintic position, level attitude Rotz(psi) with w = psidot z
        # (InverseKinematics Sec. 6.2, a single Euler rotation).
        (pBd, vBd)   = goto5(tau, T, p0, p1)
        (psi, psidot) = goto5(tau, T, psi0, psi1)
        (RBd, wBd)   = (Rotz(psi), psidot * nz())

        # Tree repulsion (HW7 2(d)): F = (p - p_tree)/d^2 in xy, within D_REP of a trunk.
        vrep = pzero()
        for pt in self.trees:
            dxy = self.pB[:2] - pt
            d   = np.linalg.norm(dxy)
            if d < D_REP:
                vrep[:2] += C_REP * dxy / d**2
        if np.linalg.norm(vBd) > 1e-3:       # steer sideways only: never brake against the path
            vhat = vBd / np.linalg.norm(vBd)
            vrep = vrep - (vrep @ vhat) * vhat

        # Desired tip position and tool axis.
        if tip is None:                         # arm tucked: the tip rides with the drone
            r = self.RB @ self.ptuck            # (KinematicChain Sec. 4.2.1, fixed transform)
            (ptipd, vtipd) = (self.pB + r, vBd + vrep + cross(wBd, r))   # rides with the actual drone
            (nd, wd, qgoal) = (RBd @ self.ntuck, wBd, QTUCK)
        else:
            (tip0, tip1, n0, n1, q0, q1, i) = tip   # posture goal blended too (Trajectories Sec. 2.4)
            (ptipd, vtipd, qgoal) = (*goto5(tau, T, tip0, tip1), goto5(tau, T, q0, q1)[0])
            # Turn the tool axis from n0 to n1 about the constant axis a = n0 x n1
            # (InverseKinematics Sec. 6.1):  n = Rot(a, alpha) n0,  w = a alphadot.
            a = cross(n0, n1)
            alphaf = np.arctan2(np.linalg.norm(a), n0 @ n1)
            a = a / np.linalg.norm(a) if alphaf > 1e-9 else nz()
            (alpha, alphadot) = goto5(tau, T, 0.0, alphaf)
            (nd, wd) = (Rotn(a, alpha) @ n0, a * alphadot)
            if name == 'sample':
                self.done.add(i)

        # Forward kinematics: arm chain in base_link, then T_tip = T_B T_arm (3DFrames Sec. 4.2).
        (parm, Rarm, Jv, Jw) = self.chain.fkin(self.q)
        TB   = T_from_Rp(self.RB, self.pB)
        Ttip = TB @ T_from_Rp(Rarm, parm)
        (ptip, n) = (p_from_T(Ttip), R_from_T(Ttip) @ TOOL)

        # Tip Jacobian for u = [v_B, w_B, qdot]: the drone is a fixed transform to base_link
        # (KinematicChain Sec. 4.2.1), the arm columns are Jv, Jw in world (KinematicChain Sec. 6).
        Jtipv = np.hstack([Reye(), -crossmat(ptip - self.pB), self.RB @ Jv])
        Jtipw = np.hstack([np.zeros((3,3)), Reye(), self.RB @ Jw])
        # Pointing (2DOFKinematics Sec. 5): rotations about the tip's y, z axes (3DFrames Sec. 2.1)
        # turn the tool axis x, so 2 rows; error n x nd (InverseKinematics Sec. 7).
        B    = R_from_T(Ttip)[:, 1:].T
        Jtip = np.vstack([Jtipv, B @ Jtipw])
        # Reference velocities v = v_d + lambda e (InverseKinematics Sec. 3.2, 4).
        vtip = np.concatenate([vtipd + LAM * ep(ptipd, ptip), B @ (wd + LAM * cross(n, nd))])

        # Hover task: the drone pose, J = [I 0], e = [e_p, e_R] (InverseKinematics Sec. 4, 7).
        Jhov = np.hstack([np.eye(6), np.zeros((6,6))])
        vhov = np.concatenate([vBd + LAM_HOVER * ep(pBd, self.pB) + vrep, wBd + LAM_HOVER * eR(RBd, self.RB)])

        # Posture (GeneralizedInverse Sec. 3.3), drone part zero: pulls away from the joint limits
        # and keeps the elbow off the straight singularity (as in the damped-inverse homework).
        qdot3 = np.concatenate([np.zeros(6), LAM_POST * (qgoal - self.q)])

        # Hover without the z row: the drone's height is left to the null space (GI Sec. 3), where
        # the posture (Sec. 3.3) bends the arm and the drone moves up/down to keep the tip on target.
        rows = [0, 1, 3, 4, 5] if self.base == 'free' else range(6)
        (J1, v1, J2, v2) = (Jtip, vtip, Jhov[rows], vhov[rows])   # grab primary (GI Sec. 4(a))
        # Demo base:=locked: the drone only follows its hover reference, the tip uses the
        # arm's columns alone (KinematicChain Sec. 6), so the far sample stretches the arm into
        # its singularity (GeneralizedInverse Sec. 2.5): pinv fails, the damped inverse is bounded.
        if self.base == 'locked':
            (J1, v1) = (np.hstack([np.zeros((5,6)), Jtip[:, 6:]]), vtip - Jtip[:, :6] @ vhov)

        # Nested null-space form (GeneralizedInverse Sec. 3).
        I = np.eye(12)
        (J1inv, J2inv) = (inverse(J1, self.kind, self.gamma), inverse(J2, self.kind, self.gamma))
        u = J1inv @ v1 + (I - J1inv @ J1) @ (J2inv @ v2 + (I - J2inv @ J2) @ qdot3)

        # Integrate (InverseKinematics Sec. 3.2): p_B += dt v_B, R_B <- Rot(w/|w|, |w| dt) R_B
        # (3DFrames Sec. 2.2.2), q += dt qdot clipped to the joint limits.
        (vB, wB, qdot) = (u[:3], u[3:6], u[6:])
        self.pB = self.pB + dt * vB
        self.RB = Rotn(wB / max(np.linalg.norm(wB), 1e-12), np.linalg.norm(wB) * dt) @ self.RB
        self.q = np.clip(self.q + dt * qdot, self.qmin, self.qmax)

        # Condition number (translation scaled by L_ARM) and singular direction (GI Sec. 1.6).
        Jbar = np.diag([1/L_ARM, 1/L_ARM, 1/L_ARM, 1, 1]) @ Jtip[:, 6:]
        (U, S, _) = np.linalg.svd(Jbar)
        (cond, umin) = (np.linalg.cond(Jbar), U[:3, 4] / max(np.linalg.norm(U[:3, 4]), 1e-9))

        # Gripper jaw: open while reaching, closes during the grab (Trajectories Sec. 2.4).
        jaw = {'approach': JAW[1], 'sample': goto5(tau, T, JAW[1], JAW[2])[0]}.get(name, JAW[2])
        return (np.append(self.q, jaw), np.append(qdot, 0.0), self.pB, self.RB,
                ptip, ptipd, S[4], cond, umin, name)


#
#   ROS Node
#
class TrajectoryNode(Node):
    # Initialization.
    def __init__(self, name, future):
        super().__init__(name)
        self.future = future
        pars = [('robot_description', ''), ('base', 'free'), ('inverse', 'damped'), ('gamma', GAMMA)]
        (urdf, base, kind, gamma) = (self.declare_parameter(*par).value for par in pars)
        self.trajectory = Trajectory(self, urdf, base, kind, gamma)
        self.jointnames = self.trajectory.jointnames()

        # Publishers: joint states, the drone transform, the markers.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubmark  = self.create_publisher(MarkerArray, '/aerial_sampler/markers', 10)
        self.pubcond  = self.create_publisher(Float64, '/condition', 10)
        self.tfbroad  = TransformBroadcaster(self)
        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while not self.count_subscribers('/joint_states'):
            pass
        # Timer at 100 Hz.
        self.dt  = 1.0 / RATE
        self.t   = -self.dt
        self.now = self.get_clock().now()
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running base:=%s inverse:=%s gamma:=%g" % (base, kind, gamma))

    # Update: evaluate the trajectory, publish joints, transform and markers.
    def update(self):
        self.t   = self.t + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)
        out = self.trajectory.evaluate(self.t, self.dt)
        if out is None:
            self.future.set_result("Trajectory has ended")
            return
        (q, qdot, pB, RB, ptip, ptipd, sigma, cond, umin, phase) = out
        header = Header(stamp=self.now.to_msg(), frame_id='world')
        self.pubjoint.publish(JointState(name=self.jointnames, position=q.tolist(),
                                         velocity=qdot.tolist(), header=header))
        tf = TransformStamped(header=header, child_frame_id='base_link')
        tf.transform = Transform_from_Rp(RB, pB)
        self.tfbroad.sendTransform(tf)
        self.pubcond.publish(Float64(data=float(cond)))
        if round(self.t * RATE) % 5 == 0:      # markers at 20 Hz
            self.pubmark.publish(self.markers(header, pB, ptip, ptipd, sigma, cond, umin, phase))

    # Markers: samples (green when done), tip target, singular direction, one text line.
    def markers(self, header, pB, ptip, ptipd, sigma, cond, umin, phase):
        def marker(id, type, rgba, scale, p=pzero(), points=()):
            m = Marker(header=header, ns='aerial_sampler', id=id, type=type)
            m.pose.position, m.pose.orientation.w = Point_from_p(p), 1.0
            (m.scale.x, m.scale.y, m.scale.z) = scale
            (m.color.r, m.color.g, m.color.b, m.color.a) = rgba
            m.points = [Point_from_p(pt) for pt in points]
            return m
        done = self.trajectory.done
        msgs = [marker(10+i, Marker.CYLINDER, (0.1, 0.8, 0.3, 1.0) if i in done else
                       (0.95, 0.65, 0.0, 1.0), (0.14, 0.14, 0.012), p=s)
                for (i, s) in enumerate(SAMPLES)]
        for (i, pt) in enumerate(self.trajectory.trees):      # trees: trunk + crown
            msgs.append(marker(20+i, Marker.CYLINDER, (0.45, 0.3, 0.15, 1.0), (2*TREE_R, 2*TREE_R, TREE_H),
                               p=pxyz(pt[0], pt[1], TREE_H/2)))
            msgs.append(marker(30+i, Marker.SPHERE, (0.1, 0.55, 0.2, 1.0), (0.5, 0.5, 0.5),
                               p=pxyz(pt[0], pt[1], TREE_H)))
        msgs.append(marker(1, Marker.SPHERE, (0.15, 0.5, 0.95, 0.9), (0.045,)*3, p=ptipd))
        L = float(np.clip(0.03 / max(sigma, 1e-6), 0.12, 0.6))   # long arrow = nearly singular
        msgs.append(marker(2, Marker.ARROW, (0.93, 0.2, 0.2, 1.0) if sigma < self.trajectory.gamma else
                           (0.2, 0.85, 0.4, 1.0), (0.025, 0.055, 0.08), points=[ptip, ptip + L*umin]))
        text = marker(3, Marker.TEXT_VIEW_FACING, (1.0,)*4, (0.0, 0.0, 0.1), p=pB + pxyz(0, 0, 0.5))
        text.text = "%s   condition %.1f" % (phase, cond)
        return MarkerArray(markers=msgs + [text])


#
#  Main Code
#
def main(args=None):
    rclpy.init(args=args)
    future = Future()
    node = TrajectoryNode('aerial_sampler', future)
    rclpy.spin_until_future_complete(node, future)
    node.get_logger().info("Stopping: " + (future.result() if future.done() else "Interrupted"))
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
