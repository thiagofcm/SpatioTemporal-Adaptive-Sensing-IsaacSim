"""Training-curve analysis of NAV25-NAV31 (variable-section layouts; TensorBoard scalars only, no evaluation).
Training metrics come from the stochastic policy (sampled actions) on the training split; they are not evaluation
results.

    bin/isaacrun -g 0 -- python Navigation/diagnostics/CURVES01_varsec_training/analyze_curves.py
Output: Navigation/diagnostics/CURVES01_varsec_training/{summary.json, fig*.png}
"""
import glob
import json
import os

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RUNS = {"NAV25": ("dense 15x10, warm (NAV18)", "#1565c0", "-"),
        "NAV27": ("dense 15x10, scratch", "#1565c0", "--"),
        "NAV26": ("sparse 5x10, warm (NAV19)", "#c62828", "-"),
        "NAV28": ("sparse 5x10, scratch", "#c62828", "--"),
        "NAV30": ("sparse 4x10, warm (NAV23)", "#ef6c00", "-"),
        "NAV29": ("sparse 3x10, warm (NAV22)", "#2e7d32", "-"),
        "NAV31": ("sparse 2x10, warm (NAV24)", "#6a1b9a", "-")}
TAGS = ["Episode_Termination/goal", "Episode_Termination/safety_violation", "Episode_Termination/timeout",
        "Episode_Termination/physical_collision", "Episode_Category/inter_goal", "Episode_Category/pole_start_goal",
        "Episode_Category/A_to_B_goal", "Episode_Category/B_to_A_goal", "Episode_Category/P_to_A_goal",
        "Episode_Category/P_to_B_goal", "Train/mean_reward", "Train/mean_episode_length", "Episode/length_steps",
        "Episode/min_clearance_m", "Episode/mean_speed_mps", "Episode/mean_abs_yaw_rate_radps", "Policy/std_linear_v",
        "Policy/std_angular_w", "Loss/value", "Loss/surrogate", "Loss/entropy", "Loss/learning_rate", "Perf/total_fps",
        "Episode_Reward/collision", "Episode_Reward/goal", "Episode_Reward/progress", "Episode_Reward/proximity"]
W = 25


def load(exp):
    f = glob.glob(os.path.join(ROOT, "Navigation", "runs_3d", f"{exp}_*", "*", "events*"))[0]
    ea = EventAccumulator(f, size_guidance={"scalars": 0})
    ea.Reload()
    out = {"_dir": os.path.relpath(os.path.dirname(f), ROOT)}
    for t in TAGS:
        if t in ea.Tags()["scalars"]:
            s = ea.Scalars(t)
            out[t] = (np.array([x.step for x in s]), np.array([x.value for x in s], float))
    return out


def smooth(v, w=W):
    v = np.asarray(v, float)
    m = np.isfinite(v)
    k = np.ones(w)
    num = np.convolve(np.where(m, v, 0.0), k, "same")
    den = np.convolve(m.astype(float), k, "same")
    return num / np.maximum(den, 1)


def first_reach(it, v, thr):
    i = np.nonzero(smooth(v) >= thr)[0]
    return int(it[i[0]]) if len(i) else None


D = {e: load(e) for e in RUNS}
summ = {}
for e, d in D.items():
    s = {"run": d["_dir"], "label": RUNS[e][0]}
    for t in TAGS:
        if t not in d:
            continue
        it, v = d[t]
        sm = smooth(v)
        s[t] = {"first10": round(float(np.nanmean(v[:10])), 4), "it100": round(float(sm[min(100, len(sm) - 1)]), 4),
                "it250": round(float(sm[min(250, len(sm) - 1)]), 4), "it500": round(float(sm[min(500, len(sm) - 1)]), 4),
                "it1000": round(float(sm[min(1000, len(sm) - 1)]), 4), "last100": round(float(np.nanmean(v[-100:])), 4),
                "max_smoothed": round(float(np.nanmax(sm)), 4), "argmax_it": int(it[int(np.nanargmax(sm))]),
                "min_smoothed": round(float(np.nanmin(sm)), 4)}
        if t.endswith("_goal") or t == "Episode_Termination/goal":
            s[t]["reach_it"] = {f"{x:.1f}": first_reach(it, v, x) for x in (0.5, 0.7, 0.8, 0.9)}
            s[t]["drop_after_peak"] = round(float(np.nanmax(sm) - np.nanmean(v[-100:])), 4)
            s[t]["auc_mean"] = round(float(np.nanmean(v)), 4)
    summ[e] = s
json.dump(summ, open(os.path.join(HERE, "summary.json"), "w"), indent=1)


def curves(ax, tag, runs, title, ylim=None, raw=True):
    for e in runs:
        if tag not in D[e]:
            continue
        it, v = D[e][tag]
        lab, col, ls = RUNS[e]
        if raw:
            ax.plot(it, v, color=col, alpha=0.12, lw=0.6)
        ax.plot(it, smooth(v), color=col, ls=ls, lw=1.8, label=f"{e}: {lab}")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.3)
    if ylim:
        ax.set_ylim(*ylim)


# 1) overview: goal, safety violation, timeout, reward for all runs
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
curves(axes[0, 0], "Episode_Termination/goal", RUNS, "success (goal) rate, training episodes", (0, 1))
curves(axes[0, 1], "Episode_Termination/safety_violation", RUNS, "safety-violation rate", (0, 1))
curves(axes[1, 0], "Episode_Termination/timeout", RUNS, "timeout rate", (0, None))
curves(axes[1, 1], "Train/mean_reward", RUNS, "mean episode return")
axes[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("NAV25-NAV31 training curves (stochastic policy, training split; smoothed over 25 iterations, raw faint)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(os.path.join(HERE, "fig1_overview.png"), dpi=120)
plt.close(fig)

# 2) warm start vs scratch
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
for r, pair in enumerate((("NAV25", "NAV27"), ("NAV26", "NAV28"))):
    curves(axes[r, 0], "Episode_Termination/goal", pair, "success rate (all categories)", (0, 1))
    curves(axes[r, 1], "Episode_Category/inter_goal", pair, "crossing success (A->B, B->A)", (0, 1))
    curves(axes[r, 2], "Episode_Category/pole_start_goal", pair, "pole-section-start success (P->A, P->B)", (0, 1))
    axes[r, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("Warm start vs from scratch (top: dense 15x10, bottom: sparse 5x10)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(HERE, "fig2_warm_vs_scratch.png"), dpi=120)
plt.close(fig)

# 3) resolution (warm-started runs)
res = ("NAV25", "NAV26", "NAV30", "NAV29", "NAV31")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
curves(axes[0], "Episode_Termination/goal", res, "success rate (all categories)", (0, 1), raw=False)
curves(axes[1], "Episode_Category/inter_goal", res, "crossing success", (0, 1), raw=False)
curves(axes[2], "Episode_Category/pole_start_goal", res, "pole-section-start success", (0, 1), raw=False)
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Spatial resolution (warm-started runs): 15, 5, 4, 3, 2 columns", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(HERE, "fig3_resolution.png"), dpi=120)
plt.close(fig)

# 4) policy and behaviour diagnostics
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
curves(axes[0, 0], "Policy/std_linear_v", RUNS, "action std: linear velocity", raw=False)
curves(axes[0, 1], "Policy/std_angular_w", RUNS, "action std: angular velocity", raw=False)
curves(axes[0, 2], "Episode/mean_speed_mps", RUNS, "mean speed (m/s)", raw=False)
curves(axes[1, 0], "Episode/min_clearance_m", RUNS, "episode minimum footprint clearance (m)", raw=False)
curves(axes[1, 1], "Train/mean_episode_length", RUNS, "mean episode length (steps)", raw=False)
curves(axes[1, 2], "Loss/value", RUNS, "value loss", raw=False)
axes[1, 2].set_yscale("log")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Policy and behaviour diagnostics (smoothed)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(HERE, "fig4_diagnostics.png"), dpi=120)
plt.close(fig)

# console table
hdr = f"{'exp':6} {'label':28} {'goal0-9':>7} {'@100':>6} {'@500':>6} {'@1000':>6} {'last100':>7} {'max(it)':>12} {'drop':>6} {'reach.5/.7/.8/.9':>22} " \
      f"{'cross':>6} {'pstart':>6} {'safety':>6} {'tout':>6} {'std_v':>12} {'std_w':>12}"
print(hdr)
for e, s in summ.items():
    g = s["Episode_Termination/goal"]
    rr = "/".join(str(g["reach_it"][k]) for k in ("0.5", "0.7", "0.8", "0.9"))
    sv, sw = s["Policy/std_linear_v"], s["Policy/std_angular_w"]
    print(f"{e:6} {s['label']:28} {g['first10']:7.3f} {g['it100']:6.3f} {g['it500']:6.3f} {g['it1000']:6.3f} {g['last100']:7.3f} "
          f"{g['max_smoothed']:.3f}({g['argmax_it']:4d}) {g['drop_after_peak']:6.3f} {rr:>22} "
          f"{s['Episode_Category/inter_goal']['last100']:6.3f} {s['Episode_Category/pole_start_goal']['last100']:6.3f} "
          f"{s['Episode_Termination/safety_violation']['last100']:6.3f} {s['Episode_Termination/timeout']['last100']:6.3f} "
          f"{sv['first10']:.2f}->{sv['last100']:.2f} {sw['first10']:.3f}->{sw['last100']:.3f}")
print("figures ->", HERE)
