"""Singularity experiments for the slides (plain Python + matplotlib, no ROS).

    .venv/bin/python experiments/experiments.py          # -> experiments/figures/*.png

Each scenario runs the same references through the IK modes of controller.py:
    pinv               flat stack [J1; J2], Moore-Penrose           ("it fails")
    damped             flat stack, damped inverse s/(s^2+gamma^2)     ("bounded, but wrong trade")
    priority           damped + null-space priority, restricted form ("our fix")
    priority-projected damped + the notes' simple projected form     (comparison)
Priority stack (both priority forms):  tip > (hover + singularity margin) > posture

(a) target out of reach      -> elbow singularity (arm stretched)
(b) target crosses the arm-yaw axis -> shoulder singularity
(c) force duality tau = J^T F: velocity vs. force ellipses, and the arm torque needed to
    press the sampler into the ground during the scripted demo mission
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import xacro                             # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "drone_sampler"))
from drone_sampler.controller import Controller, Refs                      # noqa: E402
from drone_sampler.kinematics import KinematicChain                         # noqa: E402
from drone_sampler.trajectory import goto5                                  # noqa: E402
from drone_sampler.demo_script import DemoScript                            # noqa: E402

XACRO = os.path.join(ROOT, "drone_description", "urdf", "drone_sampler.urdf.xacro")
CFG = os.path.join(ROOT, "drone_sampler", "config", "controller.yaml")
FIG = os.path.join(ROOT, "experiments", "figures")
DT, T_END = 0.01, 8.0
HOVER = np.array([0.0, 0.0, 0.5])

# Categorical slots 1-4 of the reference palette, fixed order: one colour per mode, always.
RUNS = [  # (label, mode, priority_form, colour)
    ("priority (restricted)", "damped+priority", "restricted", "#257de0"),
    ("damped (flat stack)", "damped", None, "#f47230"),
    ("pinv (flat stack)", "pinv", None, "#00b894"),
    ("priority (notes' projected)", "damped+priority", "projected", "#f2a600"),
]
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def urdf():
    return xacro.process_file(XACRO).toxml()


# -----------------------------------------------------------------------------------------
# Simulation loops
# -----------------------------------------------------------------------------------------
def simulate(ctrl, refs_fn, mode, form):
    """Run the T-matrix controller; returns a dict of time series."""
    log = {k: [] for k in ("t", "e1", "e2p", "e2R", "q", "pB", "smin", "cond",
                           "qd_cmd", "qd", "gamma", "scale")}
    for k in range(int(T_END / DT)):
        t = k * DT
        s, d = ctrl.step(t, DT, refs_fn(t), mode, form)
        for key, val in (("t", t), ("e1", np.linalg.norm(d.e1)),
                         ("e2p", np.linalg.norm(d.e2[:3])), ("e2R", np.linalg.norm(d.e2[3:])),
                         ("q", s.q.copy()), ("pB", s.p_B.copy()), ("smin", d.sigma_min),
                         ("cond", d.cond), ("qd_cmd", d.qdot_cmd_arm_norm),
                         ("qd", d.qdot_arm_norm), ("gamma", d.gamma), ("scale", d.scale)):
            log[key].append(val)
    return {k: np.array(v) for k, v in log.items()}


# -----------------------------------------------------------------------------------------
# Scenarios
# -----------------------------------------------------------------------------------------
def fresh(u):
    c = Controller(u, CFG)
    c.state.p_B = HOVER.copy()
    return c


def scenario_a(u):
    """Target 0.93 m from the shoulder, arm reach 0.56 m -> elbow singularity."""
    p0 = fresh(u).fkin()[0]
    target = np.array([0.8, 0.2, 0.0])

    def refs(t):
        pd, vd = goto5(t, 3.0, p0, target)
        return Refs(p_tip=pd, v_tip=vd, p_B=HOVER)
    return refs


def scenario_b(u):
    """Tip passes 5 mm from the arm-yaw axis (x = y = 0): the yaw joint must swing
    ~180 deg as the tip crosses -> shoulder singularity."""
    p0 = fresh(u).fkin()[0]
    a, b = np.array([0.005, -0.2, 0.05]), np.array([0.005, 0.2, 0.05])

    def refs(t):
        if t < 2.0:
            pd, vd = goto5(t, 2.0, p0, a)
        else:
            pd, vd = goto5(t - 2.0, 4.0, a, b)
        return Refs(p_tip=pd, v_tip=vd, p_B=HOVER)
    return refs


# -----------------------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------------------
def style(ax, title, ylabel, log=False):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.set_xlabel("time [s]", fontsize=9, color=INK2)
    if log:
        ax.set_yscale("log")
    ax.grid(True, color=GRID, lw=0.6)
    ax.tick_params(colors=INK2, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")


def plot_scenario(name, title, logs, smin_label, extra_note=""):
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    panels = [
        ("e1", "Primary: tip error |e1|", "m", True),
        ("e2p", "Secondary: hover error |e2,p| (drone gave way)", "m", False),
        ("qd_cmd", "Commanded arm speed |qdot| (pre-limit)", "rad/s", True),
        ("smin", f"sigma_min ({smin_label})", "sigma_min", True),
        ("cond", f"Condition number ({smin_label})", "kappa", True),
        ("gamma", "gamma in use (damped: always; blend: some s < gamma)", "gamma", False),
    ]
    for ax, (key, ttl, yl, lg) in zip(axs.flat, panels):
        for lab, lg_ in logs.items():
            y = np.maximum(lg_["data"][key], 1e-12) if lg else lg_["data"][key]
            ax.plot(lg_["data"]["t"], y, color=lg_["color"], lw=1.8, label=lab)
        style(ax, ttl, yl, lg)
    # one legend row below the panels, outside the axes (no corner of the tip-error panel is empty)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, -0.005), ncol=len(logs),
               fontsize=9, frameon=False)
    if extra_note:
        fig.text(0.01, -0.05, extra_note, fontsize=8.5, color=INK2, ha="left", va="top")  # below legend row
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # joint-space trajectories: small multiples, one panel per run; colour = run, style = joint
    fig, axs = plt.subplots(1, len(logs), figsize=(4 * len(logs), 3.4), sharey=True,
                            constrained_layout=True)
    fig.suptitle(f"{title}: arm joint trajectories", x=0.01, ha="left", fontsize=12, color=INK)
    for ax, (lab, lg_) in zip(np.atleast_1d(axs), logs.items()):
        q = lg_["data"]["q"]
        for j, ls in zip(range(q.shape[1]), ["-", "--", ":", "-.", (0, (5, 1)), (0, (1, 1))]):
            ax.plot(lg_["data"]["t"], q[:, j], color=lg_["color"], lw=1.6, ls=ls, label=JOINTS[j])
        style(ax, lab, "rad")
        ax.legend(fontsize=7, frameon=False)
    fig.savefig(os.path.join(FIG, f"{name}_joints.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary(name, logs):
    print(f"\n== {name}")
    print(f"  {'run':30s} {'max cmd|qdot|':>14s} {'final |e1|':>11s} {'final |e2,p|':>12s} "
          f"{'min sigma':>10s} {'max gamma':>10s} {'min scale':>10s}")
    for lab, lg_ in logs.items():
        d = lg_["data"]
        print(f"  {lab:30s} {d['qd_cmd'].max():14.2f} {d['e1'][-1]:11.2e} {d['e2p'][-1]:12.3f} "
              f"{d['smin'].min():10.4f} {d['gamma'].max():10.3f} {d['scale'].min():10.3f}")


JOINTS = []


def main():
    os.makedirs(FIG, exist_ok=True)
    u = urdf()
    JOINTS[:] = fresh(u).names

    notes = {
        "a_out_of_reach": "Priority stack: tip > (hover + singularity margin) > posture. pinv / damped solve tip and hover as one flat stack (no priority, no margin).\n"
        "Persistent conflict: the hover keeps pulling the arm into the stretched singularity. Priority keeps the tip exact, "
        "and the margin (stacked with the hover) holds sigma_min > 0, so the drone gives way instead.",
        "b_shoulder_axis": "Priority stack: tip > (hover + singularity margin) > posture. pinv / damped solve tip and hover as one flat stack (no priority, no margin).\n"
        "Transient pass: damping alone handles (b) (see damped, flat stack); priority is what matters in (a), where the "
        "conflict persists. With the margin, priority keeps\nsigma_min >= {smin:.3f} (drone tilts, moves <= {gave:.0f} cm), "
        "but only by swinging the arm yaw round the axis: peak {qd:.1f} rad/s, velocity-limited, tip lag <= {e1:.1f} mm.",
    }
    for name, title, scen in [
        ("a_out_of_reach", "(a) Target out of reach: elbow singularity (persistent conflict)", scenario_a),
        ("b_shoulder_axis", "(b) Tip crosses the arm-yaw axis: shoulder singularity (damping alone suffices)",
         scenario_b),
    ]:
        logs = {}
        for lab, mode, form, col in RUNS:
            logs[lab] = dict(color=col, data=simulate(fresh(u), scen(u), mode, form))
        summary(name, logs)
        pr = logs["priority (restricted)"]["data"]
        note = notes[name].format(smin=pr["smin"].min(), gave=100 * pr["e2p"].max(),
                                  qd=pr["qd_cmd"].max(), e1=1000 * pr["e1"][pr["t"] > 2.0].max())
        plot_scenario(name, title, logs, "arm tip Jacobian R_B Jv", note)

    force_duality_figure(u)
    print(f"\nfigures written to {FIG}")


def force_duality_figure(u):
    """Same Jacobian, two maps: unit joint speeds -> tip velocity ellipse (axes s_i u_i),
    unit joint torques -> tip force ellipse (axes u_i / s_i). Planar view (x-z, arm yaw 0)."""
    xml = u
    chains = {lk: KinematicChain(xml, "base_link", lk) for lk in ("upper_arm", "forearm", "sampler_tip")}
    V, Fc, ARM = "#257de0", "#f47230", "#555555"
    configs = [("bent (posture)", [0.0, 0.4, -1.6]), ("reaching", [0.0, -0.3, -0.6]),
               ("almost stretched", [0.0, -0.9, -0.05])]
    fig = plt.figure(figsize=(15, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.4])
    ax = fig.add_subplot(gs[:, 0])
    th = np.linspace(0, 2 * np.pi, 200)
    circle = np.vstack([np.cos(th), np.sin(th)])
    for k, (name, q) in enumerate(configs):
        dx = 0.8 * k                                   # spread the three arms sideways
        q = np.array(q)
        pts = [np.zeros(3)] + [chains[lk].fkin(q[:chains[lk].dofs])[0]
                               for lk in ("upper_arm", "forearm", "sampler_tip")]
        P = np.array(pts)[:, [0, 2]] + [dx, 0]
        ax.plot(P[:, 0], P[:, 1], "-o", color=ARM, lw=2.5, ms=5, zorder=3)
        tip = P[-1]
        _, _, Jv, _ = chains["sampler_tip"].fkin(q)
        Jp = Jv[[0, 2]][:, 1:]                          # x,z rows; shoulder, elbow columns
        s = np.linalg.svd(Jp, compute_uv=False)
        vel = 0.5 * Jp @ circle                         # tip velocity for |qdot| = 1 (scaled)
        frc = 0.02 * np.linalg.solve(Jp.T, circle)      # tip force for |tau| = 1 (scaled)
        ax.plot(tip[0] + vel[0], tip[1] + vel[1], color=V, lw=2, label="velocity ellipse" if k == 0 else None)
        R_CLIP = 0.3                                    # draw the force ellipse only near the tip
        frc = np.where(np.linalg.norm(frc, axis=0) <= R_CLIP, frc, np.nan)
        ax.plot(tip[0] + frc[0], tip[1] + frc[1], color=Fc, lw=2, label="force ellipse" if k == 0 else None)
        if np.isnan(frc).any():
            ax.text(dx + 0.25, -0.88, f"force ellipse clipped at {R_CLIP} m\n(semi-axis 1/sigma_min = "
                    f"{1 / s[1]:.0f} N per Nm)", fontsize=8, color=Fc, ha="center")
        ax.text(dx, 0.1, f"{name}\nsigma = {s[0]:.2f} / {s[1]:.3f}", ha="center", fontsize=8.5, color=INK)
    ax.set_aspect("equal")
    ax.set_anchor("N")                                 # top-align: no empty band above
    ax.set_xlim(-0.4, 2.45)
    ax.set_ylim(-1.0, 0.3)
    style(ax, "tau = J^T F: where the arm can't move, it holds force for free",
          "z in base_link [m]")
    ax.set_xlabel("x in base_link [m] (arms spread sideways)", fontsize=9, color=INK2)
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    # demo mission: sigma_min and the torque needed for the sampling force
    c = Controller(xml, CFG)
    sc = DemoScript(c)
    sc.initial_state()
    rows, starts = [], {}
    for k in range(int(sc.duration / DT)):
        t = k * DT
        ph, refs = sc(t)
        starts.setdefault(ph, t)
        _, d = c.step(t, DT, refs)
        F_umin = np.linalg.norm(c.cfg["sampling_force"]) * d.u_min        # same 5 N along u_min
        rows.append((t, d.sigma_min, np.linalg.norm(d.tau_arm),
                     np.linalg.norm(c.static_torques(F_umin)[1])))
    R = np.array(rows)
    F = np.linalg.norm(c.cfg["sampling_force"])
    # markers: start of each sample's reach phase
    marks = [(t0, f"sample {seg.sample + 1}" + (" (out of reach)" if "out of reach" in seg.name else ""))
             for t0, seg in zip(sc.t_start, sc.segments) if seg.name.startswith("reach")]
    i_g = int(starts["sample (gave way)"] / DT) + 150
    for i, (cols, ttl, yl, lg) in enumerate([
            ([(1, V, None)], "sigma_min of the arm tip Jacobian over the demo mission", "sigma_min", True),
            ([(2, Fc, f"{F:.0f} N straight down (sampling)"), (3, "#00b894", f"{F:.0f} N along u_min")],
             f"Arm torque |tau_arm| = |J^T F| holding {F:.0f} N at the tip", "Nm", False)]):
        a = fig.add_subplot(gs[i, 1])
        for col, colr, lab in cols:
            a.plot(R[:, 0], np.maximum(R[:, col], 1e-9) if lg else R[:, col], color=colr, lw=1.8, label=lab)
        for t_mark, lab in marks:
            a.axvline(t_mark, color="#bbbbbb", lw=0.8)
            a.text(t_mark, a.get_ylim()[1], " " + lab, fontsize=8, color=INK2, va="top")
        style(a, ttl, yl, lg)
        if i == 1:
            a.legend(fontsize=8, frameon=False, loc="lower right")
    fig.text(0.01, -0.01, "Along u_min the torque is 5 N x sigma_min -> 0 at the singularity (the load goes "
             "through the straight links); in the demo the\nsingularity margin stops the arm at sigma_min ~ "
             f"{R[i_g, 1]:.3f}, so it bottoms out at ~{R[i_g, 3]:.2f} Nm. A vertical push is NOT along u_min when the arm is stretched\n"
             "diagonally, so its lever arm, and the torque, grow.", fontsize=8, color=INK2, va="top")
    fig.suptitle("(c) Force duality on the same Jacobian", x=0.01, ha="left", fontsize=13, color=INK)
    fig.savefig(os.path.join(FIG, "c_force_duality.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    i_s = int(starts["sample"] / DT) + 50
    print(f"\n== c_force_duality\n  |tau_arm| for {F:.0f} N down: sampling {R[i_s, 2]:.3f} Nm "
          f"(sigma_min {R[i_s, 1]:.3f}), stretched/give-way {R[i_g, 2]:.3f} Nm (sigma_min {R[i_g, 1]:.4f}); "
          f"along u_min while stretched: {R[i_g, 3]:.2e} Nm")


if __name__ == "__main__":
    main()
