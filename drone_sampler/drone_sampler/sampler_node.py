"""Main ROS 2 node: mission -> task-priority IK -> /joint_states (+ sample markers).

Loop @100 Hz:
  1. mission.update()      -> tip + hover references
  2. ik.step()             -> new joint vector q (9)
  3. publish JointState    -> robot_state_publisher -> TF -> RViz
  4. publish MarkerArray   -> samples (green = collected)

OWNER: Andrea (integration)
"""
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from rclpy.qos import QoSProfile, DurabilityPolicy

from .kinematics import KinematicChain
from .ik_controller import TaskPriorityIK
from .mission import Mission

RATE = 100.0


class SamplerNode(Node):
    def __init__(self):
        super().__init__("sampler")
        self.declare_parameter("samples", [2.0, 1.0, 4.0, -1.0, 6.0, 0.5])  # flat x,y list
        flat = self.get_parameter("samples").value
        samples = [(flat[k], flat[k + 1], 0.0) for k in range(0, len(flat), 2)]

        self.urdf = None
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/robot_description", self.on_urdf, qos)
        while self.urdf is None:
            rclpy.spin_once(self, timeout_sec=0.1)

        self.chain = KinematicChain(self.urdf, "world", "sampler_tip")
        self.ik = TaskPriorityIK(self.chain)
        self.mission = Mission(samples)
        self.q = np.zeros(self.chain.dofs)
        self.q[2] = 0.19          # sitting on skids
        self.q[8] = 2.4           # elbow folded for takeoff
        self.t, self.dt = 0.0, 1.0 / RATE
        self.err = 0.0

        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "/samples", 10)
        self.create_timer(self.dt, self.update)
        self.get_logger().info(f"Chain joints: {self.chain.names}")

    def on_urdf(self, msg):
        self.urdf = msg.data

    def update(self):
        self.t += self.dt
        p, *_ = self.chain.fkin(self.q)
        p_des, v_des, base_des = self.mission.update(self.t, p, self.err)
        self.q, info = self.ik.step(self.q, self.dt, p_des, v_des, base_des)
        self.err = info["e_tip"]

        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name, js.position = self.chain.names, self.q.tolist()
        self.pub_js.publish(js)
        self.publish_samples()

    def publish_samples(self):
        arr = MarkerArray()
        for k, s in enumerate(self.mission.samples):
            m = Marker()
            m.header.frame_id = "world"
            m.ns, m.id, m.type, m.action = "samples", k, Marker.CYLINDER, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(s[0]), float(s[1]), 0.01
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.15
            m.scale.z = 0.02
            done = k in self.mission.collected
            m.color.r, m.color.g, m.color.b, m.color.a = (0.1, 0.8, 0.2, 1.0) if done else (0.9, 0.7, 0.1, 1.0)
            arr.markers.append(m)
        self.pub_mk.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = SamplerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
