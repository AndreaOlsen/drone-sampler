"""Mission state machine: decides WHAT the robot should do; IK decides HOW.

States:
  IDLE -> TAKEOFF -> TRANSIT(i) -> DESCEND(i) -> SAMPLE(i) -> ASCEND(i) -> ... -> RETURN -> LAND -> DONE

Each state outputs a reference for BOTH tasks:
  tip:  (p_des, v_des)      primary task
  base: (base_des[6])       secondary task (x, y, z, yaw, pitch, roll target)

Transitions are event-driven (tip error < tol, dwell time reached, sample collected),
not a fixed timeline -> if the controller lags, the mission waits.

OWNER: Felix
"""
from enum import Enum, auto
import numpy as np
from .trajectory import goto5, duration_for


class S(Enum):
    IDLE = auto()
    TAKEOFF = auto()
    TRANSIT = auto()
    DESCEND = auto()
    SAMPLE = auto()
    ASCEND = auto()
    RETURN = auto()
    LAND = auto()
    DONE = auto()


class Mission:
    def __init__(self, samples, home=(0.0, 0.0), cruise_z=1.5, hover_z=0.55, tol=0.01, dwell=1.5):
        self.samples = [np.asarray(s, float) for s in samples]   # ground points (x, y, 0)
        self.home = np.array([home[0], home[1], 0.0])
        self.cruise_z, self.hover_z, self.tol, self.dwell = cruise_z, hover_z, tol, dwell
        self.state, self.t0, self.i = S.IDLE, 0.0, 0
        self.collected = []

    def update(self, t, tip_pos, tip_err):
        """Return (p_des, v_des, base_des). TODO(Felix): implement all states."""
        # v0 placeholder: hold a hover above home with the arm hanging down
        base = np.array([self.home[0], self.home[1], self.cruise_z, 0.0, 0.0, 0.0])
        tip = base[:3] + np.array([0.0, 0.0, -0.63])
        return tip, np.zeros(3), base
