"""Offline regression tests for the main code aerial_sampler.py (no ROS)."""
import os, sys
import numpy as np
import xacro

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
from drone_sampler.aerial_sampler import Trajectory, FAR_LAST        # noqa: E402
from drone_sampler.controller import Controller                      # noqa: E402
from drone_sampler.demo_script import DemoScript                     # noqa: E402

URDF = xacro.process_file(os.path.join(HERE, "..", "..", "drone_description", "urdf",
                                       "drone_sampler.urdf.xacro")).toxml()
CFG = os.path.join(HERE, "..", "config", "controller.yaml")
DT, SKID = 0.01, 0.18


def test_same_as_controller_and_demo_script():
    """The fixed 3-sample mission gives the same motion as controller.py + demo_script.py."""
    c = Controller(URDF, CFG)
    sc = DemoScript(c)
    sc.initial_state()
    tr = Trajectory(URDF, samples=[(*s["p"][:2], s["far"]) for s in DemoScript.SAMPLES])
    assert abs(tr.tend - sc.duration) < 1e-9
    k = 0
    while (out := tr.evaluate(k * DT, DT)) is not None:
        q, _, pB, RB, ptip, _, _, _, _ = out
        _, refs = sc(k * DT)
        s, d = c.step(k * DT, DT, refs)
        assert np.linalg.norm(ptip - d.p_tip) < 1e-3                  # tip
        assert np.linalg.norm(pB - s.p_B) < 1e-3                      # drone position
        assert np.abs(q - s.q).max() < 1e-3                           # arm joints
        assert np.linalg.norm(RB - s.R_B) < 1e-3                      # drone orientation
        k += 1
    assert k * DT > sc.duration


def test_random_mission_with_planner():
    """Planner samples (fixed seed): tip on every sample, last one out of reach (tilt + dip),
    never below ground, lands at home."""
    assert FAR_LAST
    tr = Trajectory(URDF, seed=1)
    last = len(tr.samples) - 1
    worst_tip = np.zeros(len(tr.samples))
    max_tilt = max_dip = 0.0
    k = 0
    while (out := tr.evaluate(k * DT, DT)) is not None:
        q, _, pB, RB, ptip, _, _, _, phase = out
        seg, tau = tr.segment(k * DT)
        assert ptip[2] > -1e-3 and pB[2] - SKID > -1e-3               # never below ground
        if phase == "sample" and tau > 0.5:
            i = seg[9]
            worst_tip[i] = max(worst_tip[i], np.linalg.norm(ptip - tr.samples[i]))
            if i == last:
                pBd, _, RBd = tr.drone_ref(k * DT)
                max_tilt = max(max_tilt, np.arccos(np.clip(RB[:, 2] @ RBd[:, 2], -1, 1)))
                max_dip = max(max_dip, pBd[2] - pB[2])
        k += 1
    assert np.all(worst_tip < 1e-3)                                   # tip exact on each
    assert tr.done == set(range(len(tr.samples)))
    assert 0.1 < max_tilt <= 0.42 and max_dip > 0.05                  # last: tilt + dip
    assert np.linalg.norm(pB - np.array([0.0, 0.0, 0.19])) < 1e-3     # landed at home
