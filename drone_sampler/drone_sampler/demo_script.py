"""Scripted demo mission for the controller video (pure Python, no ROS, testable offline).

OWNER: Felix. This is NOT the real mission. In the integrated version, Alya's planner
(sampler_node.py / mission) chooses the samples and the VISIT ORDER and produces the spline
references; it plugs in exactly where `DemoScript.__call__` returns `Refs` each 10 ms:

    Alya:   samples -> visit order -> spline references (drone path + tip targets)
                                   |  each 10 ms
    Felix:  controller.step(refs) -> drone pose T_B + arm joints (priority, damping, margin)
                                   |
    Andrea: URDF (final arm) + robot_state_publisher / RViz -> video

Here the samples and their order are FIXED (no route planning, so nothing of Alya's is
duplicated): two normal samples (hover + reach), then a third whose hover point is
deliberately too far away, so the drone has to give way (tilt + dip, see hover_weights in
controller.yaml) while the tip stays exact.

References
  * Every motion is a quintic spline (zero velocity and acceleration at segment ends).
  * Drone attitude reference from the spline ACCELERATION, like a real quadrotor
    (differential flatness): thrust direction b3 = (a + g z) / |a + g z|. The heading (yaw)
    turns toward each sample during the transit (quintic in yaw), so the arm always reaches
    forward in its own plane instead of swinging round the yaw axis.
    So the drone pitches forward when speeding up and back when braking.
    Its angular velocity follows the IK notes Sec. 6:  [w]x = Rdot R^T  (central difference).
  * The script is a pure function of time, so the references are continuous by construction.
"""
from dataclasses import dataclass
import numpy as np

from .controller import Refs, skew
from .trajectory import goto5, duration_for

G = 9.81
EZ = np.array([0.0, 0.0, 1.0])


def quintic(t, T, p0, pf):
    """goto5 plus acceleration: (p, v, a) of the rest-to-rest quintic."""
    p0, pf = np.asarray(p0, float), np.asarray(pf, float)
    s = np.clip(t / T, 0.0, 1.0)
    p, v = goto5(t, T, p0, pf)
    a = (pf - p0) * (60 * s - 180 * s ** 2 + 120 * s ** 3) / T ** 2
    return p, v, a


def thrust_attitude(a, yaw=0.0):
    """R with body z = b3 = (a + g z)/|a + g z| and heading yaw (flatness)."""
    b3 = a + G * EZ
    b3 = b3 / np.linalg.norm(b3)
    b1c = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    b2 = np.cross(b3, b1c)
    b2 /= np.linalg.norm(b2)
    return np.column_stack([np.cross(b2, b3), b2, b3])


def vee(S):
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


@dataclass
class Segment:
    name: str                     # phase name (shown in RViz)
    caption: str                  # what the viewer should notice
    T: float
    pB0: np.ndarray
    pB1: np.ndarray
    tip0: np.ndarray = None       # None -> tip rides along with the drone, arm tucked
    tip1: np.ndarray = None
    q_goal: np.ndarray = None
    sample: int = None            # index of the sample being worked on
    yaw0: float = 0.0             # heading at segment start / end (quintic in between)
    yaw1: float = None


class DemoScript:
    # Fixed samples, fixed order (Alya's planner provides these in the integrated version).
    # 'far': hover point placed too far from the sample -> the drone must give way.
    SAMPLES = [dict(p=(1.6, 0.9, 0.0), far=False),
               dict(p=(2.6, -0.5, 0.0), far=False),
               dict(p=(1.2, -1.4, 0.0), far=True)]

    def __init__(self, ctrl, samples=None, home=(0.0, 0.0), z_ground=0.19, z_cruise=1.2,
                 z_hover=0.55, near=0.15, far=0.72, v_transit=1.5, v_vertical=0.6):
        self.ctrl = ctrl
        self.q_tuck = ctrl.joint_vector(ctrl.cfg.get("tuck"))
        self.q_reach = ctrl.q_goal.copy()
        self.r_tuck = ctrl.chain.fkin(self.q_tuck)[0]            # tip offset in base_link
        self.samples = [np.asarray(s["p"], float) for s in (samples or self.SAMPLES)]
        far_flags = [s["far"] for s in (samples or self.SAMPLES)]

        home_g = np.array([home[0], home[1], z_ground])
        home_c = np.array([home[0], home[1], z_cruise])
        Tv = lambda a, b: duration_for(a, b, vmax=v_vertical, Tmin=2.0)   # noqa: E731
        # transit time also keeps the quintic yaw rate (peak 1.875 dyaw / T) under 1.5 rad/s
        Th = lambda a, b, dyaw=0.0: max(duration_for(a, b, vmax=v_transit, Tmin=2.0),  # noqa: E731
                                        1.875 * abs(dyaw) / 1.5)
        wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi                 # noqa: E731

        S = Segment
        segs = [S("idle", "on the ground, arm tucked", 1.0, home_g, home_g),
                S("takeoff", "vertical take-off", Tv(home_g, home_c), home_g, home_c)]
        prev, yaw = home_c, 0.0
        self.hover_points = []
        for i, (smp, is_far) in enumerate(zip(self.samples, far_flags)):
            above = np.array([smp[0], smp[1], z_cruise])
            u = (smp[:2] - prev[:2]) / np.linalg.norm(smp[:2] - prev[:2])  # approach direction
            yaw_new = yaw + wrap(np.arctan2(u[1], u[0]) - yaw)              # face the sample
            off = far if is_far else near
            hover = np.array([smp[0] - off * u[0], smp[1] - off * u[1], z_hover])
            self.hover_points.append(hover)
            tip_tuck = hover + thrust_attitude(np.zeros(3), yaw_new) @ self.r_tuck   # level, facing it
            n = i + 1
            segs += [
                S("transit", f"to sample {n}: turns to face it, leans into acceleration, brakes back",
                  Th(prev, above, yaw_new - yaw), prev, above, yaw0=yaw, yaw1=yaw_new),
                S("descend", f"down to the hover point of sample {n}", Tv(above, hover), above, hover),
            ]
            yaw = yaw_new
            if not is_far:
                segs += [
                    S("reach", f"sample {n}: arm reaches, drone holds its hover", 3.0, hover, hover,
                      tip_tuck, smp, self.q_reach, i),
                    S("sample", f"sample {n}: tip on the sample, hover exact", 2.0, hover, hover,
                      smp, smp, self.q_reach, i),
                ]
            else:
                segs += [
                    S("reach (out of reach)", f"sample {n} is out of reach: the drone tilts and dips, "
                      "tip stays exact", 4.0, hover, hover, tip_tuck, smp, self.q_reach, i),
                    S("sample (gave way)", f"sample {n}: margin keeps sigma_min > 0, drone gave way",
                      3.0, hover, hover, smp, smp, self.q_reach, i),
                ]
            segs += [
                S("retract", "arm tucks back, drone returns to its hover point", 3.0, hover, hover,
                  smp, tip_tuck, self.q_tuck, i),
                S("ascend", "climb to cruise height", Tv(hover, above), hover, above),
            ]
            prev = above
        d_home = home_c[:2] - prev[:2]
        yaw_home = yaw + wrap(np.arctan2(d_home[1], d_home[0]) - yaw)
        segs += [S("return", "fly home", Th(prev, home_c, yaw_home - yaw), prev, home_c,
                   yaw0=yaw, yaw1=yaw_home),
                 S("land", "vertical landing", Tv(home_c, home_g), home_c, home_g, yaw0=yaw_home),
                 S("done", "landed", 1e9, home_g, home_g, yaw0=yaw_home)]
        # segments without an explicit heading keep the heading of the segment before them
        for a, b in zip(segs[:-1], segs[1:]):
            a.yaw1 = a.yaw0 if a.yaw1 is None else a.yaw1
            if b.yaw0 == 0.0 and b.yaw1 is None:
                b.yaw0 = a.yaw1
        segs[-1].yaw1 = segs[-1].yaw0
        self.segments = segs
        self.t_start = np.cumsum([0.0] + [s.T for s in segs[:-1]])
        self.duration = float(self.t_start[-1])

    def initial_state(self):
        st = self.ctrl.state
        st.p_B, st.R_B, st.q = self.segments[0].pB0.copy(), np.eye(3), self.q_tuck.copy()
        return st

    def segment(self, t):
        k = int(np.searchsorted(self.t_start, t, side="right") - 1)
        return self.segments[k], t - self.t_start[k]

    def attitude(self, t, h=1e-3):
        """Flatness attitude reference and its angular velocity ([w]x = Rdot R^T)."""
        def R(tt):
            seg, tau = self.segment(max(tt, 0.0))
            yaw = quintic(tau, seg.T, [seg.yaw0], [seg.yaw1])[0][0]
            return thrust_attitude(quintic(tau, seg.T, seg.pB0, seg.pB1)[2], yaw)
        Rd = R(t)
        wd = vee((R(t + h) - R(t - h)) / (2 * h) @ Rd.T)
        return Rd, wd

    def __call__(self, t):
        """Return (phase name, Refs) at time t."""
        seg, tau = self.segment(t)
        pB, vB, _ = quintic(tau, seg.T, seg.pB0, seg.pB1)
        Rd, wd = self.attitude(t)
        if seg.tip0 is None:                              # tip rides along, arm tucked
            r = Rd @ self.r_tuck
            p_tip, v_tip, q_goal = pB + r, vB + skew(wd) @ r, self.q_tuck
        else:
            p_tip, v_tip, _ = quintic(tau, seg.T, seg.tip0, seg.tip1)
            q_goal = seg.q_goal
        return seg.name, Refs(p_tip=p_tip, v_tip=v_tip, p_B=pB, v_B=vB, R_B=Rd, w_B=wd,
                              q_goal=q_goal)

    def caption(self, t):
        return self.segment(t)[0].caption
