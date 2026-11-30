"""Offline tests for the 6-DOF arm (arm:=6dof): URDF, controller and main code (no ROS)."""
import os, sys
import numpy as np
import xacro

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
from drone_sampler.kinematics import KinematicChain                   # noqa: E402
from drone_sampler.controller import Controller                       # noqa: E402
from drone_sampler.demo_script import DemoScript                      # noqa: E402
from drone_sampler.aerial_sampler import Trajectory                   # noqa: E402

XACRO = os.path.join(HERE, "..", "..", "drone_description", "urdf", "drone_sampler.urdf.xacro")
URDF = xacro.process_file(XACRO, mappings={"arm": "6dof"}).toxml()
CFG = os.path.join(HERE, "..", "config", "controller_6dof.yaml")
DT, SKID = 0.01, 0.18
JOINTS = ["sh0", "sh1", "el0", "el1", "wr0", "wr1"]


def test_urdf_joints_axes_and_zero_pose():
    c = KinematicChain(URDF, "base_link", "gripper_tip")
    assert c.names == JOINTS                                          # gripper f1x is off-chain
    assert 'name="f1x"' in URDF
    p, R, Jv, Jw = c.fkin(np.zeros(6))
    assert np.allclose(p, [0, 0, -0.63], atol=1e-9)                   # hangs down, 0.63 m
    assert np.allclose(R[:, 0], [0, 0, -1], atol=1e-9)                # tool axis (+x) down
    # axes at q = 0 in the joint frames of the figure: z, y, y, x(along arm), y, x(along arm)
    assert np.allclose(np.abs(Jw.T), [[0, 0, 1], [0, 1, 0], [0, 1, 0],
                                      [0, 0, 1], [0, 1, 0], [0, 0, 1]], atol=1e-9)


def test_jacobian_matches_finite_difference():
    c, rng, h = KinematicChain(URDF, "base_link", "gripper_tip"), np.random.default_rng(0), 1e-6
    for _ in range(5):
        q = rng.uniform(-1, 1, 6)
        p, _, Jv, _ = c.fkin(q)
        Jn = np.array([(c.fkin(q + h * e)[0] - p) / h for e in np.eye(6)]).T
        assert np.allclose(Jv, Jn, atol=1e-5)


def test_3dof_still_default():
    c = KinematicChain(xacro.process_file(XACRO).toxml(), "base_link", "sampler_tip")
    assert c.names == ["arm_yaw", "arm_shoulder", "arm_elbow"]


def test_demo_mission_6dof():
    """Tip exact and gripper vertical on every sample; far sample: drone tilts + dips while the
    5D margin keeps the arm off its singularity; never below ground; lands home, jaw closed."""
    c = Controller(URDF, CFG)
    sc = DemoScript(c)
    sc.initial_state()
    far = dict(tilt=0.0, dip=0.0, sig=np.inf)
    for k in range(int((sc.duration + 1.0) / DT)):
        t = k * DT
        phase, refs = sc(t)
        seg, tau = sc.segment(t)
        s, d = c.step(t, DT, refs)
        assert d.p_tip[2] > -1e-3 and s.p_B[2] - SKID > -1e-3
        if phase.startswith("sample") and tau > 0.5:
            assert np.linalg.norm(d.p_tip - sc.samples[seg.sample]) < 1e-3
            n = (s.R_B @ c.chain.fkin(s.q)[1]) @ c.tool_axis
            assert n @ [0, 0, -1] > np.cos(np.radians(1))             # gripper vertical
        if phase == "sample":
            assert np.linalg.norm(d.e2[:3]) < 2e-2                    # drone holds its hover
        if phase == "sample (gave way)":
            far["tilt"], far["dip"] = max(far["tilt"], d.tilt), max(far["dip"], d.dip)
            far["sig"] = min(far["sig"], d.sigma_min)
    assert 0.15 < far["tilt"] <= 0.42 and far["dip"] > 0.1
    assert far["sig"] > 0.02
    # landed home (~1.4 mm high: the tucked arm sits just under the margin ramp, sigma5 0.093)
    assert np.allclose(s.p_B, sc.segments[0].pB0, atol=5e-3)
    assert sc.jaw(sc.duration) == c.cfg["gripper"]["closed"]


def test_main_code_same_as_controller_6dof():
    """aerial_sampler.Trajectory (arm detected from the URDF) moves exactly like controller.py
    + demo_script.py with controller_6dof.yaml."""
    c = Controller(URDF, CFG)
    sc = DemoScript(c)
    sc.initial_state()
    tr = Trajectory(URDF, samples=[(*s["p"][:2], s["far"]) for s in DemoScript.SAMPLES])
    assert tr.arm == "6dof" and tr.jointnames == JOINTS
    k = 0
    while (out := tr.evaluate(k * DT, DT)) is not None and k * DT < sc.duration:
        q, _, pB, RB, ptip, _, _, _, _ = out
        _, refs = sc(k * DT)
        s, d = c.step(k * DT, DT, refs)
        assert np.linalg.norm(ptip - d.p_tip) < 1e-3
        assert np.linalg.norm(pB - s.p_B) < 1e-3
        assert np.abs(q - s.q).max() < 1e-3
        assert np.linalg.norm(RB - s.R_B) < 1e-3
        assert tr.jaw(k * DT) == sc.jaw(k * DT)
        k += 1
