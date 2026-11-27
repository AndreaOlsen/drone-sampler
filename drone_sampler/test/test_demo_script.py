"""The scripted demo mission (used by controller_demo_node) runs end-to-end offline."""
import os, sys
import numpy as np
import xacro

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
from drone_sampler.controller import Controller              # noqa: E402
from drone_sampler.demo_script import DemoScript             # noqa: E402

URDF = xacro.process_file(os.path.join(HERE, "..", "..", "drone_description", "urdf",
                                       "drone_sampler.urdf.xacro")).toxml()
CFG = os.path.join(HERE, "..", "config", "controller.yaml")


def test_demo_mission_offline():
    c = Controller(URDF, CFG)
    sc = DemoScript(c)
    sc.initial_state()
    worst = {}
    for k in range(int((sc.duration + 1.0) / 0.01)):
        t = k * 0.01
        phase, refs = sc(t)
        s, d = c.step(t, 0.01, refs)
        w = worst.setdefault(phase, dict(e1=0.0, e2=0.0, tip_z=np.inf))
        w["e1"] = max(w["e1"], np.linalg.norm(d.e1))
        w["e2"] = max(w["e2"], np.linalg.norm(d.e2[:3]))
        w["tip_z"] = min(w["tip_z"], d.p_tip[2])
        if phase == "sample":
            assert np.linalg.norm(d.p_tip - sc.sample) < 1e-3          # tip on the sample
    assert worst["sample"]["e2"] < 1e-3                               # while hovering
    assert worst["give way"]["e2"] > 0.25                             # drone gave way
    assert worst["give way"]["e1"] < 1e-3                             # tip still exact
    assert all(w["tip_z"] > -1e-3 for w in worst.values())            # never below ground
    assert np.allclose(s.p_B, sc.segments[0].pB0, atol=1e-3)          # landed at home
