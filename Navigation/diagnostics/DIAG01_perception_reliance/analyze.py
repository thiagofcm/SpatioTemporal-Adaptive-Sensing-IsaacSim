"""DIAG01 analysis (no simulation): success by group, failure types, paired tests against the reference condition,
mirror equivariance of the trajectories, reference-route replay conflicts, trajectory figures.

    python Navigation/diagnostics/DIAG01_perception_reliance/analyze.py        (numpy + matplotlib)
Output: Navigation/diagnostics/DIAG01_perception_reliance/analysis/
"""
import csv
import json
import math
import os
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "analysis")
os.makedirs(OUT, exist_ok=True)
POLICIES = {"NAV18 dense 15x10": "NAV18_model_1999", "NAV24 sparse 2x10": "NAV24_model_800"}
CONDS = ["reference", "nolidar_const1", "nolidar_mean", "mirrored", "wide_lateral"]
GROUPS = ["intra", "inter", "pole_start"]
FOOT, MARGIN = 0.177, 0.05
X_OFF = 3.5                                     # corridor frame (x from the start wall) -> recording frame (centred)


def load(pol, cond):
    d = os.path.join(RES, pol, cond)
    if not os.path.exists(os.path.join(d, "episodes.csv")):
        return None
    rows = list(csv.DictReader(open(os.path.join(d, "episodes.csv"))))
    for r in rows:
        r["success"] = r["success"] == "True"
        e = int(r["episode"])
        ed = os.path.join(d, f"episode_{e:04d}")
        tr = np.genfromtxt(os.path.join(ed, "trajectory.csv"), delimiter=",", names=True)
        geo = json.load(open(os.path.join(ed, "world_geometry.json")))
        r["traj"] = np.stack([tr["x"], tr["y"]], 1)
        r["poles"] = np.array([[c["cx"], c["cy"]] for c in geo["static_cylinders"]])
        r["pole_r"] = geo["static_cylinders"][0]["radius"]
        last = r["traj"][-1]
        dp = float(np.min(np.hypot(*(r["poles"] - last).T)) - r["pole_r"] - FOOT)
        dw = float(0.75 - abs(last[1]) - FOOT)
        r["fail_obj"] = "" if r["success"] else ("pole" if dp < dw else "wall") if r["outcome"] != "timeout" else "timeout"
    return rows


def mcnemar(a, b):
    lost = sum(x and not y for x, y in zip(a, b))
    gained = sum(y and not x for x, y in zip(a, b))
    n = lost + gained
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(lost, gained) + 1)) / 2 ** n)
    return lost, gained, p


def replay_clearance(traj, poles, pole_r):
    """Clearance (beyond the footprint) of a recorded trajectory to another pole set."""
    d = np.hypot(traj[:, None, 0] - poles[None, :, 0], traj[:, None, 1] - poles[None, :, 1]) - pole_r - FOOT
    return float(d.min())


data = {p: {c: load(pol, c) for c in CONDS} for p, pol in POLICIES.items()}
table, tests, extra = [], [], {}
for p, D in data.items():
    ref = D["reference"]
    for c in CONDS:
        rows = D[c]
        if rows is None:
            continue
        rec = {"policy": p, "condition": c, "n": len(rows), "success": sum(r["success"] for r in rows)}
        for g in GROUPS:
            rec[f"{g}_success"] = f"{sum(r['success'] for r in rows if r['group'] == g)}/{sum(r['group'] == g for r in rows)}"
        oc = {}
        for r in rows:
            if not r["success"]:
                oc[f"{r['outcome']}:{r['fail_obj']}"] = oc.get(f"{r['outcome']}:{r['fail_obj']}", 0) + 1
        rec["failures"] = "; ".join(f"{k} {v}" for k, v in sorted(oc.items()))
        rec["min_clearance_mean_m"] = round(float(np.mean([float(r["min_clearance_m"]) for r in rows])), 4)
        table.append(rec)
        if c != "reference":
            for g in ["all"] + GROUPS:
                sel = [i for i, r in enumerate(rows) if g == "all" or r["group"] == g]
                lost, gained, pv = mcnemar([ref[i]["success"] for i in sel], [rows[i]["success"] for i in sel])
                tests.append({"policy": p, "condition": c, "group": g, "lost_vs_reference": lost,
                              "gained_vs_reference": gained, "mcnemar_p": float(f"{pv:.3g}")})
    # replay conflicts: this policy's reference trajectory against the perturbed poles
    for c in ("mirrored", "wide_lateral"):
        rows = D[c]
        if rows is None:
            continue
        conf = []
        for r0, r in zip(ref, rows):
            cl = replay_clearance(r0["traj"], r["poles"], r["pole_r"])
            conf.append({"episode": int(r["episode"]), "group": r["group"], "ref_success": r0["success"],
                         "replay_clearance_m": round(cl, 4), "replay_violates": cl < MARGIN, "success": r["success"]})
        s = {}
        for g in ["all"] + GROUPS:
            for v in (True, False):
                sel = [x for x in conf if (g == "all" or x["group"] == g) and x["ref_success"] and x["replay_violates"] == v]
                s[f"{g}:{'replay_violates' if v else 'replay_safe'}"] = f"{sum(x['success'] for x in sel)}/{len(sel)}"
        extra.setdefault(p, {})[f"{c}_replay"] = s
    # mirror equivariance: mirrored-run trajectory vs the reflected and the unreflected reference trajectory
    if D["mirrored"] is not None:
        eq = {}
        for g in GROUPS:
            dm, dn = [], []
            for r0, r in zip(ref, D["mirrored"]):
                if r["group"] != g:
                    continue
                k = min(len(r0["traj"]), len(r["traj"]))
                a, b = r0["traj"][:k], r["traj"][:k]
                zone = (np.abs(b[:, 0]) < 1.2) | (np.abs(a[:, 0]) < 1.2)          # pole section +- 10 cm
                if zone.sum() < 3:
                    continue
                dm.append(float(np.abs(b[zone, 1] + a[zone, 1]).mean()))        # vs reflected reference
                dn.append(float(np.abs(b[zone, 1] - a[zone, 1]).mean()))        # vs unreflected reference
            eq[g] = {"episodes": len(dm), "median_dev_from_reflected_ref_m": round(float(np.median(dm)), 3),
                     "median_dev_from_unreflected_ref_m": round(float(np.median(dn)), 3),
                     "closer_to_reflected": int(sum(x < y for x, y in zip(dm, dn)))}
        extra.setdefault(p, {})["mirror_equivariance"] = eq

with open(os.path.join(OUT, "success_table.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
with open(os.path.join(OUT, "paired_tests.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(tests[0]))
    w.writeheader()
    w.writerows(tests)
json.dump(extra, open(os.path.join(OUT, "replay_and_equivariance.json"), "w"), indent=1)
for r in table:
    print(r)
print(json.dumps(extra, indent=1))

# ------------------------------------------------------------------------------------------------ figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

TITLES = {"reference": "reference", "nolidar_const1": "LiDAR = 1.0 (no return)", "nolidar_mean": "LiDAR = mean image",
          "mirrored": "mirrored zigzag", "wide_lateral": "lateral jitter ±8 cm"}


def corridor(ax):
    ax.add_patch(Rectangle((-3.5, -0.75), 7.0, 1.5, fill=False, lw=1.0, color="k"))
    for x in (-1.1, 1.1):
        ax.axvline(x, color="0.85", lw=0.6, zorder=0)
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(-0.8, 0.8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def draw(ax, r, color, lw=1.0, alpha=0.8, poles=True):
    if poles:
        for x, y in r["poles"]:
            ax.add_patch(Circle((x, y), r["pole_r"], color="0.35", alpha=0.35, lw=0))
    t = r["traj"]
    ax.plot(t[:, 0], t[:, 1], color=color, lw=lw, alpha=alpha)
    ax.plot(*t[-1], "o" if r["success"] else "x", color=color, ms=3 if r["success"] else 5)


# 1) all crossing (A->B, B->A) and pole-start trajectories per condition
conds = [c for c in CONDS if any(data[p][c] is not None for p in data)]
for grp in ("inter", "pole_start"):
    fig, axes = plt.subplots(len(conds), 2, figsize=(13, 1.9 * len(conds)), squeeze=False)
    for j, (p, D) in enumerate(data.items()):
        for i, c in enumerate(conds):
            ax = axes[i, j]
            corridor(ax)
            rows = D[c]
            if rows is None:
                continue
            sel = [r for r in rows if r["group"] == grp]
            for r in sel:
                draw(ax, r, "#1f77b4" if r["success"] else "#d62728", lw=0.7, alpha=0.6)
            ax.set_title(f"{p} | {TITLES[c]}: {sum(r['success'] for r in sel)}/{len(sel)}", fontsize=8)
    fig.suptitle(f"{grp} episodes (blue: goal, red: failure ×; poles of every episode overlaid)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"trajectories_{grp}.png"), dpi=130)
    plt.close(fig)

# 2) representative episodes: one A->B, one B->A, one P-start, every condition, both policies
ref0 = data["NAV18 dense 15x10"]["reference"]
reps = []
for cat in ("A->B", "B->A", "P->B"):
    cand = [i for i, r in enumerate(ref0) if r["category"] == cat and r["success"]
            and data["NAV24 sparse 2x10"]["reference"][i]["success"]]
    reps.append(cand[0] if cand else next(i for i, r in enumerate(ref0) if r["category"] == cat))
fig, axes = plt.subplots(len(reps), len(conds), figsize=(3.3 * len(conds), 1.6 * len(reps) + 0.6), squeeze=False)
for i, e in enumerate(reps):
    for j, c in enumerate(conds):
        ax = axes[i, j]
        corridor(ax)
        first = True
        for (p, D), col in zip(data.items(), ("#2ca02c", "#9467bd")):
            if D[c] is None:
                continue
            r = D[c][e]
            draw(ax, r, col, lw=1.3, alpha=0.9, poles=first)
            first = False
        ax.set_title(f"ep {e} {ref0[e]['category']} | {TITLES[c]}", fontsize=7)
fig.legend(handles=[plt.Line2D([], [], color="#2ca02c", label="NAV18 dense"), plt.Line2D([], [], color="#9467bd", label="NAV24 sparse 2x10")],
           loc="lower center", ncol=2, fontsize=8)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(os.path.join(OUT, "representative_episodes.png"), dpi=140)
plt.close(fig)
print("figures ->", OUT)
