'''sampler_node.py

   3 random balls near home -> shortest visiting order -> quintic splines.

   The drone base (x, y, z) follows goto5 segments:
      takeoff -> above each ball (shortest order) -> home -> land.
   The arm is held still and the IK and mission are not used.

   Node:        /sampler
   Publish:     /joint_states           sensor_msgs/JointState
                /samples                visualization_msgs/MarkerArray

'''
import rclpy
import numpy as np

from itertools          import permutations
from asyncio            import Future
from rclpy.node         import Node
from rclpy.qos          import QoSProfile, DurabilityPolicy
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Header, String
from visualization_msgs.msg import Marker, MarkerArray

from .kinematics        import KinematicChain
from .trajectory        import goto5, duration_for


#
#   Helper Functions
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
#   Trajectory Generator Node Class
#
class TrajectoryNode(Node):
    # Initialization.
    def __init__(self, name, future):
        # Initialize the node and store the future object (to end).
        super().__init__(name)
        self.future = future

        # Grab the URDF from robot_state_publisher (published once, latched).
        self.urdf = None
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/robot_description', self.on_urdf, qos)
        while self.urdf is None:
            rclpy.spin_once(self, timeout_sec=0.1)

        ##############################################################
        # INITIALIZE YOUR TRAJECTORY DATA!

        # Set up the kinematic chain object (only used for the joint names).
        self.chain      = KinematicChain(self.urdf, 'world', 'sampler_tip')
        self.jointnames = self.chain.names

        # Initial joints: drone on its skids, elbow folded.  The arm never moves.
        self.q0 = np.zeros(len(self.jointnames))
        self.q0[2] = 0.19
        self.q0[8] = 2.4
        self.qc = self.q0.copy()

        # Balls and the shortest visiting order.
        self.balls = random_balls()
        order      = shortest_order(self.balls)

        # Waypoints: ground -> up -> above each ball -> home (up) -> ground.
        zfly    = 1.0
        ground  = np.array([0.0, 0.0, 0.19])
        home_up = np.array([0.0, 0.0, zfly])
        self.wp = ([ground, home_up]
                   + [np.array([*self.balls[i], zfly]) for i in order]
                   + [home_up, ground])

        # Segment durations, end times, and when each ball is reached.
        self.T       = [duration_for(a, b) for a, b in zip(self.wp, self.wp[1:])]
        self.tend    = np.cumsum(self.T)
        self.reached = {i: self.tend[1+m] for m, i in enumerate(order)}

        ##############################################################
        # Setup the logistics of the node:
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubballs = self.create_publisher(MarkerArray, '/samples', 10)

        # Wait for a connection to happen.
        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while(not self.count_subscribers('/joint_states')):
            pass

        # Set up the timer to update at 100Hz, with (t=0) occuring in
        # the first update cycle (dt) from now.
        self.dt    = 0.01                       # 100Hz.
        self.t     = -self.dt                   # Seconds since start
        self.now   = self.get_clock().now()     # ROS time since 1970
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Visit order: %s" % [i+1 for i in order])

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()

    # Store the URDF.
    def on_urdf(self, msg):
        self.urdf = msg.data


    # Update - send a new joint command every time step.
    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)

        ##############################################################
        # COMPUTE THE TRAJECTORY AT THIS TIME INSTANCE.

        # Stop everything after the drone has landed.
        if self.t > self.tend[-1] + 1.0:
            self.future.set_result("Trajectory has ended")
            return

        # Find the current segment and spline along it (only x, y, z move).
        k = min(int(np.searchsorted(self.tend, self.t)), len(self.T)-1)
        (pd, vd) = goto5(self.t - (self.tend[k] - self.T[k]), self.T[k],
                         self.wp[k], self.wp[k+1])
        self.qc[0:3] = pd

        ##############################################################
        # Finish by publishing the data (joint commands and balls).
        header=Header(stamp=self.now.to_msg(), frame_id='world')
        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames,
            position=self.qc.tolist()))
        self.pubballs.publish(self.ball_markers())

    # Balls: orange until reached, then green.
    def ball_markers(self):
        arr = MarkerArray()
        for k, b in enumerate(self.balls):
            m = Marker()
            m.header.frame_id = 'world'
            m.ns, m.id, m.type, m.action = 'samples', k, Marker.SPHERE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(b[0]), float(b[1]), 0.1
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.2
            done = self.t >= self.reached[k]
            m.color.r, m.color.g, m.color.b, m.color.a = (0.1, 0.8, 0.2, 1.0) if done else (0.9, 0.7, 0.1, 1.0)
            arr.markers.append(m)
        return arr


#
#  Main Code
#
def main(args=None):
    # Initialize ROS.
    rclpy.init(args=args)

    # Create a future object to signal when the trajectory ends.
    future = Future()

    # Initialize the trajectory generator node.
    trajectory = TrajectoryNode('sampler', future)

    # Spin, meaning keep running (taking care of the timer callbacks
    # and message passing), until interrupted or the trajectory is
    # complete (as signaled by the future object).
    rclpy.spin_until_future_complete(trajectory, future)

    # Report the reason for shutting down.
    if future.done():
        trajectory.get_logger().info("Stopping: " + future.result())
    else:
        trajectory.get_logger().info("Stopping: Interrupted")

    # Shutdown the node and ROS.
    trajectory.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
