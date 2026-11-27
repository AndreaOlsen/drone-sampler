"""ROS 2 demo of the controller (for the video). Does NOT use sampler_node.py.

OWNER: Felix

Loop @100 Hz:
  1. DemoScript(t)        -> refs (quintic splines): tip, hover pose, posture
  2. Controller.step()    -> new T_B (drone pose) and arm joints q
  3. /tf                  world -> base_link from T_B       (no fictitious joints)
     /joint_states        arm joints only                   (robot_state_publisher does the rest)
  4. /controller_demo/markers (MarkerArray):
        sample (cylinder), current tip target (sphere), hover goal (small cube),
        tip trail (line strip), and an ARROW at the tip along the singular direction
        u_min of the arm's tip Jacobian, length ~ 1/sigma_min (capped). It turns red
        when the adaptive damping is active. A text line shows phase, sigma_min, kappa, gamma.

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

ARROW_GAIN = 0.02      # arrow length = ARROW_GAIN / sigma_min  [m]
ARROW_CAP = 0.6        # max arrow length [m]
TRAIL_MAX = 3000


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
        self.t, self.trail = 0.0, []

        self.tf = TransformBroadcaster(self)
        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "/controller_demo/markers", 10)
        self.create_timer(self.dt, self.update)
        self.get_logger().info(f"arm joints: {self.ctrl.names}; demo lasts "
                               f"{self.script.duration:.1f} s")
        self.last_phase = None

    def update(self):
        phase, refs = self.script(self.t)
        state, d = self.ctrl.step(self.t, self.dt, refs)
        self.t += self.dt
        if phase != self.last_phase:
            self.get_logger().info(f"[{self.t:6.2f} s] phase: {phase}")
            self.last_phase = phase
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
        self.pub_js.publish(js)

        p_tip = self.ctrl.fkin(state)[0]
        self.trail.append(p_tip)
        self.trail = self.trail[-TRAIL_MAX:]
        self.pub_mk.publish(self.markers(now, phase, refs, p_tip, d))

    def markers(self, now, phase, refs, p_tip, d):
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

        s = self.script.sample
        m = mk(0, Marker.CYLINDER, (0.95, 0.65, 0.0, 1.0), (0.12, 0.12, 0.01))
        m.pose.position = pt(s + np.array([0, 0, 0.005]))
        m = mk(1, Marker.SPHERE, (0.15, 0.5, 0.9, 0.9), (0.035, 0.035, 0.035))
        m.pose.position = pt(refs.p_tip)
        m = mk(2, Marker.CUBE, (0.6, 0.6, 0.65, 0.35), (0.16, 0.16, 0.06))
        m.pose.position = pt(refs.p_B)
        m = mk(3, Marker.LINE_STRIP, (0.0, 0.72, 0.58, 0.9), (0.006, 0.0, 0.0))
        m.points = [pt(p) for p in self.trail[::2]]

        # singular direction of the arm's tip Jacobian: long arrow = close to singular
        L = min(ARROW_CAP, ARROW_GAIN / max(d.sigma_min, 1e-6))
        red = d.gamma > 0
        m = mk(4, Marker.ARROW, (0.93, 0.27, 0.28, 1.0) if red else (0.42, 0.3, 0.89, 0.9),
               (0.012, 0.025, 0.04))
        u = d.u_min / max(np.linalg.norm(d.u_min), 1e-12)
        m.points = [pt(p_tip), pt(p_tip + L * u)]

        m = mk(5, Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.07))
        m.pose.position = pt(refs.p_B + np.array([0.0, 0.0, 0.35]))
        m.text = (f"{phase}   sigma_min={d.sigma_min:.3f}   kappa={min(d.cond, 9999):.0f}   "
                  f"gamma={d.gamma:.3f}   drone gave way {np.linalg.norm(d.e2[:3]):.2f} m")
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
