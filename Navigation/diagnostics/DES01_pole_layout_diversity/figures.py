"""DES01 figures from results/candidates.json and results/summary.json (numpy + matplotlib)."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(HERE, "results")
STRATS = ("T", "S", "G", "F4", "F6", "R")
NAMES = {"T": "T: templates + jitter", "S": "S: slalom rows", "G": "G: gates", "F4": "F4: free scatter, 4 poles",
         "F6": "F6: free scatter, 5-6 poles", "R": "R: route-first"}
PR, RHO = 0.04, 0.267
cand = json.load(open(os.path.join(RES, "candidates.json")))
summ = json.load(open(os.path.join(RES, "summary.json")))

# one NAV18 memorized crossing route (DIAG01 reference, first successful A->B episode)
base = os.path.join(ROOT, "Navigation/diagnostics/DIAG01_perception_reliance/results/NAV18_model_1999/reference")
ep = next(int(r["episode"]) for r in csv.DictReader(open(os.path.join(base, "episodes.csv")))
          if r["category"] == "A->B" and r["success"] == "True")
t = np.genfromtxt(os.path.join(base, f"episode_{ep:04d}", "trajectory.csv"), delimiter=",", names=True)
MEM = np.stack([t["x"], t["y"]], 1)


def panel(ax, r, title):
    ax.add_patch(Rectangle((-1.1, -0.75), 2.2, 1.5, color="#f3f3f3", lw=0, zorder=0))
    ax.plot([-1.7, 1.7], [0.75, 0.75], "k", lw=1.2)
    ax.plot([-1.7, 1.7], [-0.75, -0.75], "k", lw=1.2)
    P = np.asarray(r["pts"])
    for x, y in P:
        ax.add_patch(Circle((x, y), RHO, fill=False, ls=":", lw=0.6, color="0.5"))
        ax.add_patch(Circle((x, y), PR, color="k"))
    if r.get("path"):
        q = np.asarray(r["path"])
        ax.plot(q[:, 0], q[:, 1], color="#1f77b4", lw=1.4)
    d = np.hypot(MEM[:, None, 0] - P[None, :, 0], MEM[:, None, 1] - P[None, :, 1]).min() - PR
    safe = d >= 0.227
    ax.plot(MEM[:, 0], MEM[:, 1], color="#2ca02c" if safe else "#d62728", lw=1.0, ls="--")
    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(-0.8, 0.8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=7)


rng = np.random.default_rng(3)
cols = 6
fig, axes = plt.subplots(len(STRATS), cols, figsize=(2.6 * cols, 1.55 * len(STRATS) + 0.8))
for i, s in enumerate(STRATS):
    A = [r for r in cand if r["strategy"] == s and r["accepted"]]
    pick = [A[k] for k in rng.choice(len(A), cols, replace=False)]
    for j, r in enumerate(pick):
        tag = "strict" if r["accepted_strict"] else ("straight line" if r["straight_traversal"] else "")
        panel(axes[i, j], r, f"{r['label']} | {r['word']}" + (f" | {tag}" if tag else ""))
    axes[i, 0].set_ylabel(NAMES[s], fontsize=8)
    axes[i, 0].text(-1.75, 0, NAMES[s], rotation=90, ha="right", va="center", fontsize=8)
fig.legend(handles=[plt.Line2D([], [], color="#1f77b4", label="shortest safe route (A centre -> B centre)"),
                    plt.Line2D([], [], color="#d62728", ls="--", label="NAV18 memorized crossing route: violates margin"),
                    plt.Line2D([], [], color="#2ca02c", ls="--", label="NAV18 memorized crossing route: still safe"),
                    plt.Line2D([], [], color="0.5", ls=":", label="robot-centre exclusion (R + pole radius)")],
           loc="lower center", ncol=4, fontsize=8)
fig.suptitle("Accepted layouts (relaxed rules), random draws per strategy; grey: pole section 2.2 x 1.5 m", fontsize=10)
fig.tight_layout(rect=(0.02, 0.05, 1, 0.97))
fig.savefig(os.path.join(RES, "gallery.png"), dpi=140)
plt.close(fig)

# summary metrics
labels = [s for s in STRATS]
metric = [
    ("acceptance (relaxed)", [summ[s]["acceptance"] for s in labels], None),
    ("acceptance (strict: no straight line)", [summ[s]["accepted_strict"] / summ[s]["candidates"] for s in labels], None),
    ("route classes (L/R words), entropy bits", [summ[s]["route_word_entropy_bits"] for s in labels], None),
    ("paths needed to keep 80 % of layouts safe", [summ[s]["set_cover"]["paths_for_80pct"] or 0 for s in labels], None),
    ("NAV18 memorized route: share of layouts safe", [summ[s]["memorized_route_coverage_mean"]["NAV18"] for s in labels], None),
    ("best single path: share of layouts safe", [summ[s]["universal_path_max_coverage"] for s in labels], None),
    ("H(route y at exit | y at entry, middle) / H(y at exit)",
     [summ[s]["H(y3|y1,y2)_bits"] / max(summ[s]["station_bins_H(y3)_bits"], 1e-9) for s in labels], None),
    ("best straight lane: share of layouts safe", [summ[s]["straight_lane_max_coverage"] for s in labels], None),
]
fig, axes = plt.subplots(2, 4, figsize=(16, 6.5))
for ax, (name, vals, _) in zip(axes.ravel(), metric):
    ax.bar(labels, vals, color=["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"])
    for k, v in enumerate(vals):
        ax.text(k, v, f"{v:.2f}" if isinstance(v, float) and v < 10 else f"{v}", ha="center", va="bottom", fontsize=7)
    ax.set_title(name, fontsize=9)
fig.suptitle("DES01 strategies: " + ", ".join(NAMES[s] for s in labels), fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(RES, "metrics.png"), dpi=130)
plt.close(fig)

# route lateral position at entry vs exit of the pole section (predictability of later decisions)
fig, axes = plt.subplots(1, len(STRATS), figsize=(3 * len(STRATS), 3), sharex=True, sharey=True)
for ax, s in zip(axes, STRATS):
    Y = np.array([r["station_y"] for r in cand if r["strategy"] == s and r["accepted"]])
    ax.scatter(Y[:, 0], Y[:, 2], s=3, alpha=0.4)
    ax.set_title(f"{NAMES[s]}\ncorr {summ[s]['corr_y1_y3']}", fontsize=8)
    ax.set_xlabel("route y at x = -0.8 m (entry)", fontsize=7)
axes[0].set_ylabel("route y at x = +0.8 m (exit)", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(RES, "entry_vs_exit.png"), dpi=130)
plt.close(fig)
print("figures ->", RES)
