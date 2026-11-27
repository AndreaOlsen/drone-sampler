"""The scripted demo mission (used by controller_demo_node) runs end-to-end offline."""
import os, sys
import numpy as np
import xacro

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
from drone_sampler.controller import Controller              # noqa: E402
from drone_sampler.demo_script import DemoScript, quintic    # noqa: E402

URDF = xacro.process_file(os.path.join(HERE, "..", "..", "drone_description", "urdf",
                                       "drone_sampler.urdf.xacro")).toxml()
CFG = os.path.join(HERE, "..", "config", "controller.yaml")
SKID = 0.18                     # skid bottom below base_link [m]


def test_demo_mission_offline():
    c = Controller(URDF, CFG)
    sc = DemoScript(c)
    sc.initial_state()
    n_far = sum(s["far"] for s in DemoScript.SAMPLES)
    assert len(sc.samples) == 3 and n_far == 1
    best_lean = (0.0, None)
    far = dict(e1=0.0, gave=0.0, tilt=0.0, dip=0.0, sig=np.inf)
    for k in range(int((sc.duration + 1.0) / 0.01)):
        t = k * 0.01
        phase, refs = sc(t)
        seg, tau = sc.segment(t)
        s, d = c.step(t, 0.01, refs)
        lean = np.arccos(np.clip(s.R_B[2, 2], -1, 1))
        assert d.p_tip[2] > -1e-3 and s.p_B[2] - SKID > -1e-3          # never below ground
        if phase == "transit":
            a = quintic(tau, seg.T, seg.pB0, seg.pB1)[2]
            if lean > best_lean[0]:
                best_lean = (lean, (s.R_B[:2, 2], a[:2]))
        if phase == "sample":                                         # normal samples
            assert np.linalg.norm(d.p_tip - sc.samples[seg.sample]) < 1e-3
            assert np.linalg.norm(d.e2[:3]) < 1e-2                    # drone holds its hover
        if phase == "sample (gave way)":                              # far sample
            far["e1"] = max(far["e1"], np.linalg.norm(d.p_tip - sc.samples[seg.sample]))
            far["gave"] = max(far["gave"], np.linalg.norm(d.e2[:3]))
            far["tilt"], far["dip"] = max(far["tilt"], d.tilt), max(far["dip"], d.dip)
            far["sig"] = min(far["sig"], d.sigma_min)
    lean, (b3_xy, a_xy) = best_lean
    assert lean > np.radians(8)                                       # leans into acceleration
    assert b3_xy @ a_xy > 0                                           # ... in its direction
    assert far["e1"] < 1e-3                                           # tip exact on far sample
    assert far["gave"] > 0.2                                          # drone gave way,
    assert 0.15 < far["tilt"] <= 0.42 and far["dip"] > 0.1            # by tilting and dipping
    assert far["sig"] > 0.015                                         # arm keeps a margin
    assert np.allclose(s.p_B, sc.segments[0].pB0, atol=1e-3)          # landed at home
