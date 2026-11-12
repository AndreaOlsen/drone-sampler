"""Trajectory primitives (smooth, C2): every motion is a spline, never a jump.

OWNER: Felix
"""
import numpy as np


def goto5(t, T, p0, pf):
    """Quintic point-to-point with zero vel/acc at both ends. Returns (p, v)."""
    p0, pf = np.asarray(p0, float), np.asarray(pf, float)
    s = np.clip(t / T, 0.0, 1.0)
    pos = 10 * s**3 - 15 * s**4 + 6 * s**5
    vel = (30 * s**2 - 60 * s**3 + 30 * s**4) / T
    return p0 + (pf - p0) * pos, (pf - p0) * vel


def duration_for(p0, pf, vmax=1.0, Tmin=1.0):
    """Pick segment time so peak speed (1.875*d/T for quintic) stays under vmax."""
    d = np.linalg.norm(np.asarray(pf) - np.asarray(p0))
    return max(Tmin, 1.875 * d / vmax)

# TODO(Felix):
#  - multi-waypoint spline through samples (or chain goto5 segments)
#  - yaw trajectory: face direction of travel during transit
#  - (stretch) derive roll/pitch from commanded acceleration via differential flatness:
#        a_des + g z  ->  thrust direction b3  ->  roll, pitch
#    and publish the tilted body as a TF so RViz shows a physically consistent drone
