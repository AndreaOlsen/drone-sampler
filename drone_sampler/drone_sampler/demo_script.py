"""Scripted demo mission for the controller video (pure Python, no ROS, testable offline).

OWNER: Felix. Not the real mission (that is Alya's planner); this only exercises the
controller: take off, fly to one sample, hover + reach, then a deliberately UNREACHABLE
target (watch the drone give way and the singular direction grow), retract, return, land.

Every reference is a quintic spline (trajectory.goto5): C2-smooth, zero velocity and
acceleration at the segment ends. The script is a pure function of time, so the refs are
continuous across segments by construction (each segment starts where the last REFERENCE
ended, not where the robot happens to be).
"""
from dataclasses import dataclass
import numpy as np

from .controller import Refs
from .trajectory import goto5, duration_for


@dataclass
class Segment:
    name: str
    T: float
    pB0: np.ndarray
    pB1: np.ndarray
    tip0: np.ndarray = None       # None -> tip follows the drone at the tuck posture
    tip1: np.ndarray = None
    q_goal: np.ndarray = None


class DemoScript:
    def __init__(self, ctrl, sample=(1.5, 0.8, 0.0), home=(0.0, 0.0), z_ground=0.19,
                 z_cruise=1.2, z_hover=0.55, unreachable_offset=(0.6, 0.0, 0.0), vmax=0.6):
        self.ctrl = ctrl
        self.q_tuck = ctrl.joint_vector(ctrl.cfg.get("tuck"))
        self.q_reach = ctrl.q_goal.copy()
        self.r_tuck = ctrl.chain.fkin(self.q_tuck)[0]           # tip offset in base_link
        sample = np.asarray(sample, float)
        self.sample = sample
        self.unreachable = sample + np.asarray(unreachable_offset, float)

        home_g = np.array([home[0], home[1], z_ground])
        home_c = np.array([home[0], home[1], z_cruise])
        above_c = np.array([sample[0], sample[1], z_cruise])
        # hover a bit short of the sample so the arm reaches forward, not straight down
        hover = np.array([sample[0] - 0.15, sample[1], z_hover])
        tip_tuck_hover = hover + self.r_tuck
        T = lambda a, b: duration_for(a, b, vmax=vmax, Tmin=2.0)        # noqa: E731

        S = Segment
        self.segments = [
            S("idle", 1.0, home_g, home_g),
            S("takeoff", T(home_g, home_c), home_g, home_c),
            S("transit", T(home_c, above_c), home_c, above_c),
            S("descend", T(above_c, hover), above_c, hover),
            S("reach", 3.0, hover, hover, tip_tuck_hover, sample, self.q_reach),
            S("sample", 2.0, hover, hover, sample, sample, self.q_reach),
            S("unreachable", 4.0, hover, hover, sample, self.unreachable, self.q_reach),
            S("give way", 3.0, hover, hover, self.unreachable, self.unreachable, self.q_reach),
            S("retract", 3.0, hover, hover, self.unreachable, tip_tuck_hover, self.q_tuck),
            S("ascend", T(hover, above_c), hover, above_c),
            S("return", T(above_c, home_c), above_c, home_c),
            S("land", T(home_c, home_g), home_c, home_g),
            S("done", 1e9, home_g, home_g),
        ]
        self.t_start = np.cumsum([0.0] + [s.T for s in self.segments[:-1]])
        self.duration = float(self.t_start[-1])

    def initial_state(self):
        st = self.ctrl.state
        st.p_B, st.R_B, st.q = self.segments[0].pB0.copy(), np.eye(3), self.q_tuck.copy()
        return st

    def __call__(self, t):
        """Return (phase name, Refs) at time t."""
        k = int(np.searchsorted(self.t_start, t, side="right") - 1)
        seg, tau = self.segments[k], t - self.t_start[k]
        pB, vB = goto5(tau, seg.T, seg.pB0, seg.pB1)
        if seg.tip0 is None:                              # tip rides along, arm tucked
            p_tip, v_tip, q_goal = pB + self.r_tuck, vB, self.q_tuck
        else:
            p_tip, v_tip = goto5(tau, seg.T, seg.tip0, seg.tip1)
            q_goal = seg.q_goal
        return seg.name, Refs(p_tip=p_tip, v_tip=v_tip, p_B=pB, v_B=vB, q_goal=q_goal)
