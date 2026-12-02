"""Graphical overview of the varsec_bank randomization (NAV25-NAV31).
Top: one episode reset drawn step by step on a real bank layout. Bottom: one real training layout for each of the 24
(section length, pole count) configurations, drawn to scale (rows: section length, columns: pole counts available).

    bin/isaacrun -g 0 -- python tools/plot_varsec_randomization.py
Output: Navigation/layouts/varsec_v1/figures/randomization_overview.png
"""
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
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402

LC = LayoutCfg(section_lengths=(2.4, 2.2, 2.4), start_regions=(("A", 0.4, 2.0, -0.45, 0.45), ("B", 5.0, 6.6, -0.45, 0.45), ("P", 2.4, 4.6, -0.45, 0.45)),
               episode_categories=(("A", "B", 0.35, 10.0), ("B", "A", 0.35, 10.0), ("P", "A", 0.15, 30.0), ("P", "B", 0.15, 30.0)),
               min_goal_distance_same_region=1.0, start_min_clearance=0.07, pole_layout_mode="varsec_bank",
               pole_bank="Navigation/layouts/varsec_v1", pole_bank_split="train")
b = load_varsec_bank(LC)
cid = {(c["L"], c["N"]): c["cid"] for c in b["manifest"]["configs"]}
rng = np.random.default_rng(7)
C_A, C_P, C_B, WALL = "#f8bbd0", "#ffe0b2", "#d1c4e9", "#37474f"


def pick(L, N):
    rows = np.nonzero(b["config"] == cid[(L, N)])[0]
    j = int(rng.choice(rows))
    return j, b["poles"][j][:int(b["n_poles"][j])], float(b["x0"][j]), float(b["x1"][j])


def corridor(ax, lw=2.0):
    for y in (0.75, -0.9):
        ax.add_patch(Rectangle((-0.15, y), 7.3, 0.15, color=WALL, lw=0))
    for x in (-0.15, 7.0):
        ax.add_patch(Rectangle((x, -0.9), 0.15, 1.8, color=WALL, lw=0))
    ax.set_xlim(-0.25, 7.25)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")


def regions(ax, x0, x1, alpha=1.0, labels=True, fs=9):
    for (a, c), col, lab in (((0.4, x0 - 0.4), C_A, "A"), ((x0, x1), C_P, "P"), ((x1 + 0.4, 6.6), C_B, "B")):
        ax.add_patch(Rectangle((a, -0.45), c - a, 0.9, fc=col, ec="0.45", lw=0.6, ls="--", alpha=alpha, zorder=1))
        if labels:
            ax.text((a + c) / 2, 0.58, lab, ha="center", va="center", fontsize=fs, weight="bold", color="0.3")


def section(ax, x0, x1):
    ax.add_patch(Rectangle((x0, -0.75), x1 - x0, 1.5, fc=C_P, ec="none", alpha=0.55, zorder=0))


def poles(ax, pts, inflate=False, ms=0.05):
    for x, y in pts:
        if inflate:
            ax.add_patch(Circle((x, y), Gm.RHO, color="#ef9a9a", alpha=0.35, lw=0, zorder=2))
        ax.add_patch(Circle((x, y), ms, color="black", zorder=4))


def dim(ax, x0, x1, y, text, fs=10):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="<|-|>", mutation_scale=10, color="#e65100", lw=1.6, zorder=6, clip_on=False))
    ax.text((x0 + x1) / 2, y - 0.08, text, ha="center", va="top", fontsize=fs, color="#e65100", weight="bold", zorder=6, clip_on=False)
    for x in (x0, x1):
        ax.plot([x, x], [y, -0.9], color="#e65100", lw=0.8, ls=":", clip_on=False)


fig = plt.figure(figsize=(20, 22))
gtop = fig.add_gridspec(1, 4, left=0.02, right=0.98, top=0.945, bottom=0.84, wspace=0.06)
# ------------------------------------------------------------------ top: one reset, step by step
L0, N0 = 3.0, 6
j, pts, x0, x1 = pick(L0, N0)
titles = ["1  Draw a configuration:\nsection length L and pole count N (1 of 24)",
          "2  Draw a layout of that configuration:\nN poles inside the section",
          "3  Regions follow the section:\nA (left)   P (pole section)   B (right)",
          "4  Draw a category, start and goal\n(example: A -> B, with a feasible path)"]
for k in range(4):
    ax = fig.add_subplot(gtop[0, k])
    corridor(ax)
    section(ax, x0, x1)
    dim(ax, x0, x1, -1.12, f"L = {L0:.1f} m", fs=11)
    ax.set_ylim(-1.55, 1.0)
    if k == 0:
        ax.text(3.5, 0.15, f"N = {N0} poles", ha="center", va="center", fontsize=13, weight="bold")
        ax.text(3.5, -0.35, "section centred in\nthe 7 m corridor", ha="center", va="center", fontsize=9, color="0.3")
    if k >= 1:
        poles(ax, pts, inflate=(k >= 1))
    if k >= 2:
        regions(ax, x0, x1)
    if k == 3:
        d = sample_bank_episodes(LC, crng.key(31, torch.arange(64, dtype=torch.int64)), category=torch.zeros(64, dtype=torch.long),
                                 bank_index=torch.full((64,), j))
        s, g = d["start"][3].numpy(), d["goal"][3].numpy()
        grid = Gm.CS.CGrid(Gm.obstacles(pts), Gm.R, (0.2, 6.8, -0.75, 0.75), 0.01)
        path, _ = grid.shortest_path(s[:2], g, 0.01)
        ax.plot(path[:, 0], path[:, 1], color="#1565c0", lw=2.2, zorder=5)
        ax.add_patch(Circle(s[:2], Gm.FOOT, fc="#a5d6a7", ec="#2e7d32", lw=1.5, zorder=6))
        ax.arrow(s[0], s[1], 0.3 * math.cos(s[2]), 0.3 * math.sin(s[2]), head_width=0.07, color="#2e7d32", zorder=7)
        ax.plot(*g, marker="*", ms=18, color="#fdd835", mec="k", zorder=7)
    ax.set_title(titles[k], fontsize=11, loc="left")
fig.text(0.02, 0.972, "Pole-layout randomization of NAV25-NAV31 (varsec_bank): every episode reset", fontsize=17, weight="bold")

# ------------------------------------------------------------------ bottom: gallery of the 24 configurations
Ls = sorted({L for L, _ in cid})
cols = 4
gbot = fig.add_gridspec(len(Ls), cols + 1, left=0.02, right=0.98, top=0.79, bottom=0.03, wspace=0.05, hspace=0.25,
                        width_ratios=[0.35] + [1] * cols)
fig.text(0.02, 0.805, "One real training layout of each configuration (to scale; each configuration is drawn with probability 1/24)",
         fontsize=14, weight="bold")
for r, L in enumerate(Ls):
    axl = fig.add_subplot(gbot[r, 0])
    axl.axis("off")
    axl.text(0.95, 0.5, f"L = {L} m", ha="right", va="center", fontsize=14, weight="bold")
    Ns = sorted(N for (LL, N) in cid if LL == L)
    for c in range(cols):
        ax = fig.add_subplot(gbot[r, c + 1])
        if c >= len(Ns):
            ax.axis("off")
            continue
        N = Ns[c]
        j, pts, x0, x1 = pick(L, N)
        corridor(ax)
        regions(ax, x0, x1, labels=(c == 0), fs=8)
        poles(ax, pts, inflate=True, ms=0.055)
        n_tr = int((b["config"] == cid[(L, N)]).sum())
        ax.set_title(f"N = {N} poles  ({N / L:.1f} poles/m)  -  {n_tr:,} layouts", fontsize=10)
fig.text(0.5, 0.008, "pink A / orange P / purple B: start-goal regions (A -> B 35 %, B -> A 35 %, P -> A 15 %, P -> B 15 %);   "
         "black: poles (8 cm);   red halo: where the robot centre may not go (0.227 m)", ha="center", fontsize=11)
out = os.path.join(ROOT, "Navigation", "layouts", "varsec_v1", "figures", "randomization_overview.png")
fig.savefig(out, dpi=110)
print(out)
