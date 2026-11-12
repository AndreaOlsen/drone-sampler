"""Offline tests (no ROS needed):  python3 -m pytest drone_sampler/test"""
import os, sys
import numpy as np
import xacro

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
from drone_sampler.kinematics import KinematicChain          # noqa: E402
from drone_sampler.ik_controller import TaskPriorityIK        # noqa: E402

URDF = os.path.join(HERE, "..", "..", "drone_description", "urdf", "drone_sampler.urdf.xacro")


def chain(body="simple"):
    return KinematicChain(xacro.process_file(URDF, mappings={"body": body}).toxml(), "world", "sampler_tip")


def test_sjtu_body_same_kinematics():
    a, b = chain("simple"), chain("sjtu")
    q = np.linspace(-0.5, 0.5, 9)
    assert a.names == b.names
    assert np.allclose(a.fkin(q)[0], b.fkin(q)[0])
    assert "quadrotor_4.dae" in xacro.process_file(URDF, mappings={"body": "sjtu"}).toxml()


def test_dofs():
    c = chain()
    assert c.dofs == 9
    assert c.names[:6] == ["base_x_joint", "base_y_joint", "base_z_joint",
                          "base_yaw_joint", "base_pitch_joint", "base_roll_joint"]


def test_zero_config_tip_hangs_down():
    p, *_ = chain().fkin(np.zeros(9))
    assert np.allclose(p, [0, 0, -0.63], atol=1e-9)


def test_jacobian_matches_finite_difference():
    c, rng = chain(), np.random.default_rng(0)
    for _ in range(20):
        q = rng.uniform(-0.5, 0.5, 9)
        p, R, Jv, Jw = c.fkin(q)
        Jn = np.zeros((3, 9))
        for i in range(9):
            dq = np.zeros(9); dq[i] = 1e-6
            Jn[:, i] = (c.fkin(q + dq)[0] - p) / 1e-6
        assert np.allclose(Jv, Jn, atol=1e-5)


def test_two_tasks_tip_on_ground_while_hovering():
    c = chain()
    ik = TaskPriorityIK(c)
    q = np.zeros(9); q[2] = 1.0
    target = np.array([0.15, 0.10, 0.0])           # sample right below-ish
    base_des = np.array([0.0, 0.0, 0.55, 0.0, 0.0, 0.0])   # level hover
    for _ in range(3000):
        q, info = ik.step(q, 0.01, target, np.zeros(3), base_des)
    assert info["e_tip"] < 1e-3                    # primary task met exactly
    assert abs(q[2] - 0.55) < 0.05                 # drone still (approximately) hovering
    assert np.all(np.abs(q[4:6]) < 0.05)           # and stays (nearly) level
