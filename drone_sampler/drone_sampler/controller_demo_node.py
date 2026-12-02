"""ROS 2 demo of the controller (for the video). Does NOT use sampler_node.py.

Loop @100 Hz:
  1. DemoScript(t)        -> refs (quintic splines, flatness attitude): tip, hover pose, posture
  2. Controller.step()    -> new T_B (drone pose) and arm joints q
  3. /tf                  world -> base_link from T_B       (no fictitious joints)
     /joint_states        arm joints only                   (robot_state_publisher does the rest)
  4. /controller_demo/markers (MarkerArray, 20 Hz):
        samples (cylinders, green once sampled), current tip target (sphere), hover reference
        (translucent box, oriented like the reference attitude), tip trail of the whole flight,
        thrust direction (body z, shows the lean into acceleration and the give-way tilt),
        and the SINGULAR DIRECTION u_min of the arm's tip Jacobian at the tip:
        length ~ 1/sigma_min (min 0.12 m, max 0.6 m); green: sigma_min healthy,
        orange: singularity margin active, red: sigma_min below gamma.
        Two text lines above the drone: what to notice, and the numbers.

Parameters: robot_description (string, from the launch file), config (yaml path), rate.
"""
import os

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, TransformStamped
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster
from ament_index_python.packages import get_package_share_directory

from .controller import Controller
from .demo_script import DemoScript

ARROW_GAIN = 0.03      # singular-direction arrow length = ARROW_GAIN / sigma_min  [m]
ARROW_MIN, ARROW_MAX = 0.12, 0.6
TRAIL_STRIDE = 5       # keep every 5th tip position (20 Hz) for the whole flight
MARKER_EVERY = 5       # publish markers at 100 / 5 = 20 Hz


def quat_from_R(R):
    """Rotation matrix -> (x, y, z, w), robust (Shepperd)."""
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return tuple(q)


def pt(p):
    return Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))


class ControllerDemo(Node):
    def __init__(self):
        super().__init__("controller_demo")
        default_cfg = os.path.join(get_package_share_directory("drone_sampler"), "config",
                                   "controller.yaml")
        self.declare_parameter("robot_description", "")
        self.declare_parameter("config", default_cfg)
        self.declare_parameter("rate", 100.0)
        urdf = self.get_parameter("robot_description").value
        if not urdf:
            raise RuntimeError("parameter robot_description is empty")
        self.dt = 1.0 / self.get_parameter("rate").value

        self.ctrl = Controller(urdf, self.get_parameter("config").value)
        self.script = DemoScript(self.ctrl)
        self.script.initial_state()
        self.t, self.k, self.trail, self.done = 0.0, 0, [], set()
        self.gamma = self.ctrl.cfg["gamma"]
        self.margin_hi = 1.25 * self.ctrl.cfg["sigma_margin"]

        self.tf = TransformBroadcaster(self)
        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "/controller_demo/markers", 10)
        self.create_timer(self.dt, self.update)
        self.get_logger().info(f"arm joints: {self.ctrl.names}; demo lasts "
                               f"{self.script.duration:.1f} s")
        self.last_phase = None
        self.u_prev = None              # last arrow direction (sign kept continuous)

    def update(self):
        phase, refs = self.script(self.t)
        seg, _ = self.script.segment(self.t)
        state, d = self.ctrl.step(self.t, self.dt, refs)
        if phase != self.last_phase:
            self.get_logger().info(f"[{self.t:6.2f} s] {phase}: {seg.caption}")
            self.last_phase = phase
        if phase.startswith("sample") and seg.sample is not None:
            self.done.add(seg.sample)
        self.t += self.dt
        self.k += 1
        now = self.get_clock().now().to_msg()

        tfm = TransformStamped()
        tfm.header.stamp, tfm.header.frame_id, tfm.child_frame_id = now, "world", "base_link"
        tfm.transform.translation.x, tfm.transform.translation.y, tfm.transform.translation.z = \
            (float(v) for v in state.p_B)
        q = quat_from_R(state.R_B)
        (tfm.transform.rotation.x, tfm.transform.rotation.y,
         tfm.transform.rotation.z, tfm.transform.rotation.w) = (float(v) for v in q)
        self.tf.sendTransform(tfm)

        js = JointState()
        js.header.stamp = now
        js.name, js.position = list(self.ctrl.names), [float(v) for v in state.q]
        jaw = self.script.jaw(self.t)
        if jaw is not None:                     # gripper jaw (6-DOF arm), outside the IK chain
            js.name.append(self.script.jaw_joint)
            js.position.append(float(jaw))
        self.pub_js.publish(js)

        p_tip = self.ctrl.fkin(state)[0]
        if self.k % TRAIL_STRIDE == 0:
            self.trail.append(p_tip)
        if self.k % MARKER_EVERY == 0:
            self.pub_mk.publish(self.markers(now, seg, refs, state, p_tip, d))

    def markers(self, now, seg, refs, state, p_tip, d):
        arr = MarkerArray()

        def mk(mid, typ, rgba, scale):
            m = Marker()
            m.header.stamp, m.header.frame_id = now, "world"
            m.ns, m.id, m.type, m.action = "controller_demo", mid, typ, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = scale
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            arr.markers.append(m)
            return m

        for i, smp in enumerate(self.script.samples):          # samples: amber -> green
            col = (0.1, 0.8, 0.3, 1.0) if i in self.done else (0.95, 0.65, 0.0, 1.0)
            m = mk(10 + i, Marker.CYLINDER, col, (0.14, 0.14, 0.012))
            m.pose.position = pt(smp + np.array([0, 0, 0.006]))
        m = mk(1, Marker.SPHERE, (0.15, 0.5, 0.95, 0.9), (0.045, 0.045, 0.045))
        m.pose.position = pt(refs.p_tip)
        m = mk(2, Marker.CUBE, (0.8, 0.8, 0.85, 0.25), (0.34, 0.34, 0.04))   # hover reference
        m.pose.position = pt(refs.p_B)
        (m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z,
         m.pose.orientation.w) = (float(v) for v in quat_from_R(refs.R_B))
        m = mk(3, Marker.LINE_STRIP, (0.0, 0.72, 0.58, 0.9), (0.008, 0.0, 0.0))
        m.points = [pt(p) for p in self.trail]

        # thrust direction (body z): lean into acceleration, tilt when giving way
        m = mk(5, Marker.ARROW, (0.85, 0.85, 0.9, 0.9), (0.02, 0.045, 0.06))
        m.points = [pt(state.p_B), pt(state.p_B + 0.45 * state.R_B[:, 2])]

        # singular direction of the arm's tip Jacobian: long arrow = close to singular
        L = float(np.clip(ARROW_GAIN / max(d.sigma_min, 1e-6), ARROW_MIN, ARROW_MAX))
        if d.sigma_min < self.gamma:
            col = (0.93, 0.2, 0.2, 1.0)                            # near singular
        elif d.sigma_min < self.margin_hi:
            col = (1.0, 0.55, 0.1, 1.0)                            # margin active
        else:
            col = (0.2, 0.85, 0.4, 1.0)                            # healthy
        m = mk(4, Marker.ARROW, col, (0.025, 0.055, 0.08))
        u = d.u_min / max(np.linalg.norm(d.u_min), 1e-12)
        if self.u_prev is not None and u @ self.u_prev < 0:   # SVD sign is arbitrary:
            u = -u                                             # keep the arrow from flipping
        self.u_prev = u
        m.points = [pt(p_tip), pt(p_tip + L * u)]

        top = refs.p_B + np.array([0.0, 0.0, 0.62])
        m = mk(6, Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.11))
        m.pose.position = pt(top)
        m.text = seg.caption
        m = mk(7, Marker.TEXT_VIEW_FACING, (1.0, 0.85, 0.4, 1.0), (0.0, 0.0, 0.08))
        m.pose.position = pt(top - np.array([0.0, 0.0, 0.14]))
        m.text = (f"sigma_min {d.sigma_min:.3f}   kappa {min(d.cond, 9999):.0f}   "
                  f"tip err {1000 * np.linalg.norm(d.e1[:3]):.1f} mm   "
                  f"gave way {100 * np.linalg.norm(d.e2[:3]):.0f} cm   "
                  f"lean {np.degrees(np.arccos(np.clip(state.R_B[2, 2], -1, 1))):.0f} deg   "
                  f"dip {100 * d.dip:.0f} cm")
        return arr


def main():
    rclpy.init()
    node = ControllerDemo()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
