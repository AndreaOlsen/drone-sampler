"""Offline tests (no ROS needed):  python3 -m pytest drone_sampler/test

The URDF root is base_link (the drone pose is a transform T_B handled by the
controller), so the chain base_link -> sampler_tip contains only the arm joints.
"""
import os, sys
import numpy as np
import xacro

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
from drone_sampler.kinematics import KinematicChain          # noqa: E402

URDF = os.path.join(HERE, "..", "..", "drone_description", "urdf", "drone_sampler.urdf.xacro")


def chain(body="simple"):
    return KinematicChain(xacro.process_file(URDF, mappings={"body": body}).toxml(), "base_link", "sampler_tip")


def test_sjtu_body_same_kinematics():
    a, b = chain("simple"), chain("sjtu")
    q = np.linspace(-0.5, 0.5, a.dofs)
    assert a.names == b.names
    assert np.allclose(a.fkin(q)[0], b.fkin(q)[0])
    assert "quadrotor_4.dae" in xacro.process_file(URDF, mappings={"body": "sjtu"}).toxml()


def test_no_fictitious_base_joints():
    c = chain()
    assert c.names == ["arm_yaw", "arm_shoulder", "arm_elbow"]
    assert not any(n.startswith("base_") for n in c.names)


def test_zero_config_tip_hangs_down():
    p, *_ = chain().fkin(np.zeros(3))
    assert np.allclose(p, [0, 0, -0.63], atol=1e-9)


def test_jacobian_matches_finite_difference():
    c, rng = chain(), np.random.default_rng(0)
    for _ in range(20):
        q = rng.uniform(-0.5, 0.5, c.dofs)
        p, R, Jv, Jw = c.fkin(q)
        Jn = np.zeros((3, c.dofs))
        for i in range(c.dofs):
            dq = np.zeros(c.dofs); dq[i] = 1e-6
            Jn[:, i] = (c.fkin(q + dq)[0] - p) / 1e-6
        assert np.allclose(Jv, Jn, atol=1e-5)
