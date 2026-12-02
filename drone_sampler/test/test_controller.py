"""Offline tests for controller.py (no ROS):  python3 -m pytest drone_sampler/test"""
import os, sys
import numpy as np
import pytest
import xacro

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
from drone_sampler.controller import (Controller, Refs, State, exp_so3, eR,   # noqa: E402
                                      svd_inverse, Rot_from_rpy)
from drone_sampler.trajectory import goto5                                  # noqa: E402

URDF = xacro.process_file(os.path.join(HERE, "..", "..", "drone_description", "urdf",
                                       "drone_sampler.urdf.xacro")).toxml()
CFG = os.path.join(HERE, "..", "config", "controller.yaml")
DT = 0.01
HOVER = np.array([0.0, 0.0, 0.5])


def make(**over):
    c = Controller(URDF, CFG)
    c.cfg.update(over)
    c.state.p_B = HOVER.copy()
    return c


def run(c, target, T=3.0, steps=800, p_B=HOVER, mode=None, form=None):
    """Quintic tip reference from the current tip to target; returns diagnostics list."""
    p0, _, _ = c.fkin()
    out = []
    for k in range(steps):
        t = k * DT
        pd, vd = goto5(t, T, p0, target)
        _, d = c.step(t, DT, Refs(p_tip=pd, v_tip=vd, p_B=p_B), mode, form)
        out.append(d)
    return out


# ---------------------------------------------------------------------------------------
def test_combined_jacobian_matches_finite_differences():
    """J = [[I, -[p_tip - p_B]x, R_B Jv], [0, I, R_B Jw]] vs. perturbing the T_B state."""
    c, rng, h = make(), np.random.default_rng(1), 1e-6
    for _ in range(10):
        s = State(rng.normal(size=3), exp_so3(rng.normal(size=3), 1.0), rng.uniform(-1, 1, c.n))
        p, R, J = c.fkin(s)
        Jn = np.zeros_like(J)
        for i in range(c.N):
            du = np.zeros(c.N); du[i] = h
            s2 = State(s.p_B + du[:3], exp_so3(du[3:6], 1.0) @ s.R_B, s.q + du[6:])
            p2, R2, _ = c.fkin(s2)
            Jn[:3, i] = (p2 - p) / h
            Jn[3:, i] = eR(R2, R) / h            # small rotation R -> R2 as a world vector
        assert np.allclose(J, Jn, atol=1e-5)


def test_RB_stays_orthonormal():
    c = make(mode="damped+priority")
    tgt = c.fkin()[0]
    for k in range(5000):                        # 50 s of spinning + tumbling references
        t = k * DT
        Rd = Rot_from_rpy(0.3 * np.sin(t), 0.4 * np.sin(0.7 * t), 2.0 * t)
        c.step(t, DT, Refs(p_tip=tgt, p_B=HOVER, R_B=Rd))
    R = c.state.R_B
    assert np.linalg.norm(R.T @ R - np.eye(3)) < 1e-10
    assert abs(np.linalg.det(R) - 1.0) < 1e-10


@pytest.mark.parametrize("form", ["restricted", "projected"])
def test_primary_unaffected_by_secondary(form):
    """Velocity level, at many states: J1 u = v1 exactly, whatever the lower tasks ask."""
    rng = np.random.default_rng(2)
    c = make(priority_form=form)
    for _ in range(50):
        c.state = State(HOVER + rng.normal(scale=0.2, size=3),
                        exp_so3(rng.normal(scale=0.3, size=3), 1.0), rng.uniform(-1, 1, 3))
        refs = Refs(p_tip=rng.normal(size=3), v_tip=rng.normal(size=3),
                    p_B=rng.normal(size=3), q_goal=rng.uniform(-1, 1, 3))
        _, _, tasks = c.tasks(refs)
        J1, e1, v1d = tasks[0]
        u, _ = c.solve(tasks, lam=10.0)
        assert np.allclose(J1 @ u, v1d + 10.0 * e1, atol=1e-9)


@pytest.mark.parametrize("form", ["restricted", "projected"])
def test_primary_tracking_same_with_and_without_secondary(form):
    """Closed loop, feasible target: tip error history equal up to integration error."""
    target = np.array([0.15, 0.10, 0.0])
    hist = []
    for lam_hover, lam_post in [(0.0, 0.0), (5.0, 2.0)]:
        c = make(lam_hover=lam_hover, lam_posture=lam_post, priority_form=form)
        hist.append(np.array([d.e1 for d in run(c, target)]))
    # equal up to Euler-integration error (the drone moves differently, so its O(dt^2) error
    # differs); the tracking error itself is ~3e-5. Exactness is checked at velocity level above.
    assert np.abs(hist[0] - hist[1]).max() < 1e-5
    assert np.linalg.norm(hist[1][-1]) < 1e-6


def test_hover_reached_when_feasible():
    c = make()
    d = run(c, np.array([0.15, 0.10, 0.0]))[-1]
    assert np.linalg.norm(d.e1) < 1e-6 and np.linalg.norm(d.e2) < 1e-4


def test_near_singularity_pinv_explodes_damped_bounded():
    """Arm almost stretched (elbow 1e-4): flat stack [J1; J2] is nearly singular.
    Checks the IK law itself (solve), before joint clamping / velocity scaling."""
    out = {}
    for mode in ["pinv", "damped", "damped+priority"]:
        c = make(mode=mode)
        c.state.q = np.array([0.0, 0.3, 1e-4])
        p, _, _ = c.fkin()
        refs = Refs(p_tip=p + np.array([0.05, 0.0, -0.05]), p_B=HOVER)   # push outward
        _, _, tasks = c.tasks(refs)
        u, _ = c.solve(tasks, lam=10.0)
        out[mode] = np.linalg.norm(u[6:])
    assert out["pinv"] > 1e3                     # rad/s: physically impossible
    assert out["damped"] < 20 and out["damped+priority"] < 20


def test_svd_inverse_modes():
    """Each rule against the GeneralizedInverse Sec. 1.6 table, s# per singular value."""
    g = 0.08
    S = np.array([1.0, 0.5, 0.05, 1e-6, 0.0])     # above, above, below, below gamma, zero
    J = np.diag(S)
    Jp, ip = svd_inverse(J, "pinv")
    Jd, idm = svd_inverse(J, "damped", gamma=g)
    Jb, ib = svd_inverse(J, "blend", gamma=g)
    pinv = [1.0, 2.0, 20.0, 1e6, 0.0]                                    # 1/s, 0 if s = 0
    damped = S / (S**2 + g**2)                                           # s/(s^2 + gamma^2)
    blend = [1.0, 2.0, 0.05 / g**2, 1e-6 / g**2, 0.0]                    # 1/s | s/gamma^2
    assert np.allclose(np.diag(Jp), pinv) and np.allclose(np.diag(Jd), damped)
    assert np.allclose(np.diag(Jb), blend)
    assert np.abs(Jb).max() <= 1 / g + 1e-12                             # largest gain 1/gamma
    assert ip.gamma == 0 and idm.gamma == g and ib.gamma == g
    Jb2, ib2 = svd_inverse(np.diag([1.0, 0.5]), "blend", gamma=g)        # far from singular:
    assert ib2.gamma == 0 and np.allclose(Jb2, np.diag([1.0, 2.0]))     # exact inverse


def test_unreachable_drone_locked_tip_goes_to_closest_point():
    c = make(lock_base=True)
    target = np.array([0.8, 0.2, 0.0])
    ds = run(c, target, steps=1500)
    assert max(d.qdot_cmd_arm_norm for d in ds) < 20                    # no blow-up
    # shoulder (yaw and shoulder axes intersect there) and reach of the arm
    p_sh = HOVER + np.array([0.0, 0.0, -0.07])
    reach = 0.25 + 0.25 + 0.06
    closest = p_sh + reach * (target - p_sh) / np.linalg.norm(target - p_sh)
    assert np.linalg.norm(ds[-1].p_tip - closest) < 0.01
    assert np.allclose(c.state.p_B, HOVER)                           # drone really locked


def test_unreachable_priority_drone_gives_way():
    c = make()
    target = np.array([0.8, 0.2, 0.0])
    ds = run(c, target, steps=1500)
    assert max(d.qdot_cmd_arm_norm for d in ds) < 20
    assert np.linalg.norm(ds[-1].e1) < 1e-4                          # tip reaches target
    # the drone gave way (translation + tilt) so the SHOULDER ends within reach, with margin
    p_sh = c.state.p_B + c.state.R_B @ np.array([0.0, 0.0, -0.07])
    dist = np.linalg.norm(target - p_sh)
    assert 0.50 < dist < 0.56                                         # nearly, not fully, stretched
    assert np.linalg.norm(ds[-1].e2[:3]) > 0.25                       # the drone moved
    assert 0.1 < ds[-1].tilt <= 0.42 and ds[-1].dip > 0.05            # ... preferring tilt + dip


def test_weight_matrix_prefers_arm():
    """Weight matrix W: J#_W = W^-1/2 (J W^-1/2)# minimises u^T W u. A heavy drone weight shifts the
    primary solution from the drone to the arm, and the tip task is still met exactly."""
    from drone_sampler.controller import weighted_inverse
    c = make()
    _, _, tasks = c.tasks(Refs(p_tip=c.fkin()[0] + np.array([0.05, 0.03, -0.02]), p_B=HOVER))
    J1, e1, _ = tasks[0]
    v1 = 10.0 * e1
    share = []
    for wb in [1.0, 100.0]:
        c.set_weights(np.r_[wb * np.ones(6), np.ones(c.n)])
        u = weighted_inverse(J1, c.Wih, "blend", c.cfg["gamma"])[0] @ v1
        assert np.allclose(J1 @ u, v1)
        share.append(np.linalg.norm(u[:6]) / np.linalg.norm(u))
    assert share[1] < 0.2 * share[0]


SIX_DOF = """<robot name="six">
  <link name="base_link"/><link name="l1"/><link name="l2"/><link name="l3"/>
  <link name="l4"/><link name="l5"/><link name="l6"/><link name="tool"/>
  <joint name="j1" type="revolute"><parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 -0.05"/><axis xyz="0 0 1"/><limit lower="-3.1" upper="3.1"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 -0.02"/><axis xyz="0 1 0"/><limit lower="-1.6" upper="1.6"/></joint>
  <joint name="j3" type="revolute"><parent link="l2"/><child link="l3"/>
    <origin xyz="0 0 -0.25"/><axis xyz="0 1 0"/><limit lower="-2.6" upper="2.6"/></joint>
  <joint name="j4" type="revolute"><parent link="l3"/><child link="l4"/>
    <origin xyz="0 0 -0.12"/><axis xyz="0 0 1"/><limit lower="-3.1" upper="3.1"/></joint>
  <joint name="j5" type="revolute"><parent link="l4"/><child link="l5"/>
    <origin xyz="0 0 -0.12"/><axis xyz="0 1 0"/><limit lower="-2.0" upper="2.0"/></joint>
  <joint name="j6" type="revolute"><parent link="l5"/><child link="l6"/>
    <origin xyz="0 0 -0.03"/><axis xyz="0 0 1"/><limit lower="-3.1" upper="3.1"/></joint>
  <joint name="jt" type="fixed"><parent link="l6"/><child link="tool"/>
    <origin xyz="0 0 -0.06"/></joint>
</robot>"""


def test_any_arm_from_urdf_config_only():
    """A different (6-DOF, Spot-like wrist) arm works with config changes only, incl. 5D task."""
    cfg = dict(tip_link="tool", primary="position+pointing", wrist_joints=["j4", "j5", "j6"],
               posture=dict(j2=0.4, j3=-1.2, j5=0.8))
    c = Controller(SIX_DOF, cfg)
    assert c.n == 6 and c.N == 12
    c.state.p_B = HOVER.copy()
    p0, _, _ = c.fkin()
    target, n_d = np.array([0.2, 0.1, 0.05]), np.array([0.3, 0.0, -1.0])
    for k in range(800):
        pd, vd = goto5(k * DT, 3.0, p0, target)
        _, d = c.step(k * DT, DT, Refs(p_tip=pd, v_tip=vd, n_tip=n_d, p_B=HOVER))
    assert d.e1.shape == (5,) and np.linalg.norm(d.e1) < 1e-5
    assert np.linalg.norm(d.e2) < 1e-3        # 12 DOF, 5 + 6 tasks: hover also exact


def test_config_rejects_typos():
    with pytest.raises(KeyError):
        Controller(URDF, dict(lamda=3.0))
    with pytest.raises(KeyError):
        Controller(URDF, dict(posture=dict(arm_wrist=0.0)))


def test_force_duality_virtual_work_and_singular_direction():
    """tau = J^T F: virtual work matches, and |tau| = sigma_i for F along u_i."""
    c, rng = make(), np.random.default_rng(3)
    for _ in range(10):
        c.state = State(rng.normal(size=3), exp_so3(rng.normal(size=3), 1.0), rng.uniform(-1, 1, 3))
        F, M, u = rng.normal(size=3), rng.normal(size=3), rng.normal(size=c.N)
        wB, tau = c.static_torques(F, M)
        _, _, J = c.fkin()
        assert np.isclose(np.r_[wB, tau] @ u, np.r_[F, M] @ (J @ u))
    # nearly stretched arm: unit force along u_min needs |tau| = sigma_min ~ 0
    c.state = State(HOVER.copy(), np.eye(3), np.array([0.0, 0.3, 1e-3]))
    _, _, J = c.fkin()
    U, S, _ = np.linalg.svd(J[:3, 6:])
    _, t_min = c.static_torques(U[:, -1])
    _, t_max = c.static_torques(U[:, 0])
    assert np.isclose(np.linalg.norm(t_min), S[-1]) and np.isclose(np.linalg.norm(t_max), S[0])
    assert np.linalg.norm(t_min) < 1e-3 < 0.1 < np.linalg.norm(t_max)


def test_sigma_gradient_matches_finite_differences():
    """Analytic d sigma_min / dq (dJv/dq_k from the chain columns) vs. central differences."""
    for urdf, cfg in [(URDF, CFG), (SIX_DOF, dict(tip_link="tool"))]:
        c, rng = Controller(urdf, cfg), np.random.default_rng(4)
        for _ in range(20):
            q = rng.uniform(-1.2, 1.2, c.n)
            g, s0 = c.sigma_gradient(q)
            gn = np.zeros(c.n)
            for k in range(c.n):
                dq = np.zeros(c.n); dq[k] = 1e-6
                sp = np.linalg.svd(c.chain.fkin(q + dq)[2], compute_uv=False)[-1]
                sm = np.linalg.svd(c.chain.fkin(q - dq)[2], compute_uv=False)[-1]
                gn[k] = (sp - sm) / 2e-6
            assert np.allclose(g, gn, atol=1e-6)


def test_out_of_reach_keeps_singularity_margin():
    """Scenario (a): with the margin stacked on the hover, the arm no longer parks at the
    stretched singularity (sigma_min clearly > 0, no spikes); without it, it does."""
    target = np.array([0.8, 0.2, 0.0])
    res = {}
    for sm in (0.0, 0.08):
        c = make(sigma_margin=sm)
        ds = run(c, target)
        late = [d for d, k in zip(ds, range(len(ds))) if k * DT >= 3.5]
        sig = np.array([d.sigma_min for d in late])
        res[sm] = dict(smin=sig.min(), jump=np.abs(np.diff(sig)).max(),
                       qd=max(d.qdot_cmd_arm_norm for d in late),
                       e1=max(np.linalg.norm(d.e1) for d in late))
    assert res[0.0]["smin"] < 1e-3                       # before: parks at the singularity
    assert res[0.08]["smin"] > 0.015                     # after: keeps a margin
    assert res[0.08]["jump"] < 1e-4 and res[0.08]["qd"] < 0.05   # and no spikes
    assert res[0.08]["e1"] < 1e-5                        # tip still exact
