"""Generic serial-chain kinematics read straight from the URDF.

Works without ROS (pure numpy), so it can be unit-tested on a laptop.
You can swap this for the course's KinematicChain/TransformHelpers if you prefer;
the interface (fkin(q) -> p, R, Jv, Jw) is the same idea.

OWNER: Andrea
"""
import xml.etree.ElementTree as ET
import numpy as np


def rot_axis(axis, theta):
    """Rodrigues: rotation matrix about unit axis by theta."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * K @ K


def rpy_to_R(r, p, y):
    return rot_axis([0, 0, 1], y) @ rot_axis([0, 1, 0], p) @ rot_axis([1, 0, 0], r)


def _vec(s, default="0 0 0"):
    return np.array([float(v) for v in (s or default).split()])


class Joint:
    def __init__(self, el):
        self.name = el.get("name")
        self.type = el.get("type")
        self.parent = el.find("parent").get("link")
        self.child = el.find("child").get("link")
        o = el.find("origin")
        self.p0 = _vec(o.get("xyz") if o is not None else None)
        self.R0 = rpy_to_R(*_vec(o.get("rpy") if o is not None else None))
        a = el.find("axis")
        self.axis = _vec(a.get("xyz") if a is not None else None, "1 0 0")
        lim = el.find("limit")
        self.lower = float(lim.get("lower", -np.inf)) if lim is not None else -np.inf
        self.upper = float(lim.get("upper", np.inf)) if lim is not None else np.inf
        if self.type == "continuous":
            self.lower, self.upper = -np.inf, np.inf

    @property
    def active(self):
        return self.type in ("revolute", "continuous", "prismatic")


class KinematicChain:
    """Chain from `base` link to `tip` link of a URDF string."""

    def __init__(self, urdf_xml: str, base: str = "world", tip: str = "sampler_tip"):
        root = ET.fromstring(urdf_xml)
        by_child = {j.child: j for j in (Joint(e) for e in root.findall("joint"))}
        chain, link = [], tip
        while link != base:
            if link not in by_child:
                raise ValueError(f"No path from {base} to {tip} (stuck at {link})")
            j = by_child[link]
            chain.append(j)
            link = j.parent
        self.joints = list(reversed(chain))
        self.active = [j for j in self.joints if j.active]
        self.names = [j.name for j in self.active]
        self.dofs = len(self.active)
        self.lower = np.array([j.lower for j in self.active])
        self.upper = np.array([j.upper for j in self.active])

    def fkin(self, q):
        """Return tip position p (3,), orientation R (3,3), Jv (3,n), Jw (3,n) in base frame."""
        q = np.asarray(q, float)
        assert q.size == self.dofs, f"expected {self.dofs} joints, got {q.size}"
        p, R = np.zeros(3), np.eye(3)
        elems, k = [], 0          # (type, joint position, joint axis in world)
        for j in self.joints:
            p = p + R @ j.p0
            R = R @ j.R0
            if j.active:
                e = R @ j.axis
                elems.append((j.type, p.copy(), e))
                if j.type == "prismatic":
                    p = p + e * q[k]
                else:
                    R = R @ rot_axis(j.axis, q[k])
                k += 1
        Jv = np.zeros((3, self.dofs))
        Jw = np.zeros((3, self.dofs))
        for i, (t, pj, e) in enumerate(elems):
            if t == "prismatic":
                Jv[:, i] = e
            else:
                Jv[:, i] = np.cross(e, p - pj)
                Jw[:, i] = e
        return p, R, Jv, Jw
