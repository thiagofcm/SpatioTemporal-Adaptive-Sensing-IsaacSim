"""Sampled episodes of the varsec_bank mode on representative bank layouts: regions A / B / P of the layout, valid
pole-section start area, starts (heading arrows) and goals of the four training categories drawn by the env's own
sampler (sample_bank_episodes, layout forced), and a planned safe path (robot-centre clearance 0.227 m) per episode as
an example of a feasible trajectory (not used by the policies).

    bin/isaacrun -g 0 -- python tools/plot_varsec_episodes.py [--split train] [--per_layout 40]
Output: Navigation/layouts/varsec_v1/figures/episode_sampling_varsec.png
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))
sys.path.insert(0, os.path.join(ROOT, "Navigation", "diagnostics", "DES03_variable_pole_section"))
import geom as Gm  # noqa: E402
from st_nav import crng  # noqa: E402
from st_nav.scenes.sectioned.config import LayoutCfg  # noqa: E402
from st_nav.scenes.sectioned.geometry import load_varsec_bank, sample_bank_episodes  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--split", default="train")
p.add_argument("--per_layout", type=int, default=40)
p.add_argument("--configs", nargs="+", default=["L1.5_N4", "L2.2_N4", "L2.5_N6", "L3.0_N8", "L3.5_N7", "L4.0_N12"])
p.add_argument("--out", default=os.path.join(ROOT, "Navigation", "layouts", "varsec_v1", "figures", "episode_sampling_varsec.png"))
a = p.parse_args()

L = LayoutCfg(section_lengths=(2.4, 2.2, 2.4), start_regions=(("A", 0.4, 2.0, -0.45, 0.45), ("B", 5.0, 6.6, -0.45, 0.45), ("P", 2.4, 4.6, -0.45, 0.45)),
              episode_categories=(("A", "B", 0.35, 10.0), ("B", "A", 0.35, 10.0), ("P", "A", 0.15, 30.0), ("P", "B", 0.15, 30.0)),
              min_goal_distance_same_region=1.0, start_min_clearance=0.07, pole_layout_mode="varsec_bank",
              pole_bank="Navigation/layouts/varsec_v1", pole_bank_split=a.split)
b = load_varsec_bank(L)
man = b["manifest"]
cid = {c["id"]: c["cid"] for c in man["configs"]}
COL = {"A->B": "#c2185b", "B->A": "#e65100", "P->A": "#00838f", "P->B": "#6a1b9a"}
rng = np.random.default_rng(1)
fig, axes = plt.subplots(len(a.configs), 1, figsize=(15, 3.1 * len(a.configs) + 0.8))
for ax, cname in zip(np.atleast_1d(axes), a.configs):
    rows = np.nonzero(b["config"] == cid[cname])[0]
    j = int(rng.choice(rows))
    n = a.per_layout
    seeds = crng.key(777, torch.arange(n, dtype=torch.int64) + 1000 * j)
    d = sample_bank_episodes(L, seeds, bank_index=torch.full((n,), j))       # categories drawn with their probabilities
    npl = int(b["n_poles"][j])
    pts = b["poles"][j][:npl]
    x0, x1 = float(b["x0"][j]), float(b["x1"][j])
    Ls = x1 - x0
    # regions, walls
    for nm, (rx0, rx1), col in (("A", (0.4, x0 - 0.4), "#fce4ec"), ("P", (x0, x1), "#fff3e0"), ("B", (x1 + 0.4, 6.6), "#ede7f6")):
        ax.add_patch(Rectangle((rx0, -0.45), rx1 - rx0, 0.9, fill=True, color=col, lw=0, zorder=0))
        ax.add_patch(Rectangle((rx0, -0.45), rx1 - rx0, 0.9, fill=False, ls="--", lw=0.8, ec="0.4", zorder=1))
        ax.text(rx0 + 0.03, 0.47, f"region {nm}", fontsize=7, color="0.3")
    ax.add_patch(Rectangle((-0.15, 0.75), 7.3, 0.15, color="#37474f")); ax.add_patch(Rectangle((-0.15, -0.9), 7.3, 0.15, color="#37474f"))
    ax.add_patch(Rectangle((-0.15, -0.9), 0.15, 1.8, color="#37474f")); ax.add_patch(Rectangle((7.0, -0.9), 0.15, 1.8, color="#37474f"))
    # valid pole-section start area
    r = Gm.evaluate(Ls, npl, pts, full=True)
    P = r["P"][r["ok"] & r["conn"]]
    ax.scatter(P[:, 0], P[:, 1], s=1.0, color="#81c784", alpha=0.6, zorder=1)
    for x, y in pts:
        ax.add_patch(Circle((x, y), Gm.RHO, color="#ef9a9a", alpha=0.35, lw=0, zorder=2))
        ax.add_patch(Circle((x, y), Gm.PR, color="k", zorder=5))
    # episodes: planned safe path, start + heading, goal
    grid = Gm.CS.CGrid(Gm.obstacles(pts), Gm.R, (0.2, 6.8, -0.75, 0.75), 0.01)
    names = L.category_names
    st, gl, cat = d["start"].numpy(), d["goal"].numpy(), d["category_index"].numpy()
    counts = {}
    for i in range(n):
        c = names[cat[i]]
        counts[c] = counts.get(c, 0) + 1
        path, _ = grid.shortest_path(st[i, :2], gl[i], 0.01)
        if path is not None:
            ax.plot(path[:, 0], path[:, 1], color=COL[c], lw=0.8, alpha=0.55, zorder=3)
        ax.add_patch(Circle(st[i, :2], Gm.FOOT, fill=False, ec=COL[c], lw=0.6, alpha=0.7, zorder=4))
        ax.arrow(st[i, 0], st[i, 1], 0.18 * math.cos(st[i, 2]), 0.18 * math.sin(st[i, 2]), head_width=0.04, color=COL[c], zorder=6)
        ax.plot(*gl[i], marker="*", ms=9, color=COL[c], mec="k", mew=0.4, zorder=6)
    ax.set_xlim(-0.2, 7.2); ax.set_ylim(-0.95, 0.95); ax.set_aspect("equal")
    ax.set_yticks([-0.75, -0.45, 0, 0.45, 0.75]); ax.tick_params(labelsize=7)
    ax.set_title(f"{cname}: section {x0:.2f}-{x1:.2f} m ({Ls:.1f} m), {npl} poles, bank uid {int(b['uid'][j])} | "
                 + ", ".join(f"{k} {counts.get(k, 0)}" for k in COL) + f" of {n} sampled episodes", fontsize=9)
fig.legend(handles=[plt.Line2D([], [], color=c, lw=2, label=k) for k, c in COL.items()]
           + [plt.Line2D([], [], marker="o", ls="", ms=4, color="#81c784", label="valid pole-section start (>= 7 cm, connected)"),
              plt.Line2D([], [], marker="*", ls="", ms=9, color="0.5", mec="k", label="goal"),
              plt.Line2D([], [], color="#ef9a9a", lw=6, alpha=0.5, label="pole inflated by R = 0.227 m")],
           loc="lower center", ncol=7, fontsize=8)
fig.suptitle(f"varsec_bank episodes ({a.split} split): starts (footprint circle, heading arrow), goals (stars), planned safe paths "
             "(examples of feasible trajectories, not given to the policies); regions follow each layout's pole section", fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 0.97))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
fig.savefig(a.out, dpi=130)
print(a.out)
