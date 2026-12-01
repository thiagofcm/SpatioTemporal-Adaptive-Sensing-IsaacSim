#!/usr/bin/env python3
"""Top-down figure of the 7.0 m sectioned corridor's episode sampling: for every episode category, sampled robot
starts (with initial heading), goals and start-goal segments, drawn by the training sampler
(st_nav.scenes.sectioned.geometry.sample_episodes) with the environment's default layout settings. Kit-free.

    python tools/plot_episode_sampling.py [--n 16] [--out Navigation/layouts/sectioned_v3/episode_sampling.png]
    python tools/plot_episode_sampling.py --config Navigation/configs_3d/<ID>.yaml --out <png>   # an experiment's layout
"""
from __future__ import annotations

import argparse
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from st_nav.scenes.sectioned.config import ENV_SECTION_LENGTHS, LayoutCfg, env_layout_defaults  # noqa: E402
from st_nav.scenes.sectioned.geometry import (LayoutKey, build_geometry, enumerate_keys, load_jitter_bank,  # noqa: E402
                                              sample_episodes)

BANK = "Navigation/layouts/zigzag_jitter/zigzag_dx10_dy2.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=16, help="episodes shown per category")
    ap.add_argument("--out", default=os.path.join(ROOT, "Navigation", "layouts", "sectioned_v3", "episode_sampling.png"))
    ap.add_argument("--config", default=None, help="experiment YAML: use its layout.* settings (explicit keys only)")
    a = ap.parse_args()
    if a.config:
        import yaml

        def tup(v):
            return tuple(tup(x) for x in v) if isinstance(v, list) else v
        env = yaml.safe_load(open(a.config))["env"]
        kw = {k[len("layout."):]: tup(v) for k, v in env.items() if k.startswith("layout.")}
        L = LayoutCfg(**kw)
    else:
        L = LayoutCfg(section_lengths=ENV_SECTION_LENGTHS, pole_jitter_bank=BANK, **env_layout_defaults(ENV_SECTION_LENGTHS))
    key = enumerate_keys(L)[0]
    P = build_geometry(key, L).poles
    disp = load_jitter_bank(L)["disp"]
    N = 200_000
    d = sample_episodes(L, torch.arange(N, dtype=torch.int64) * 7919 + 12345)
    cat, st, gl = d["category_index"].numpy(), d["start"].numpy(), d["goal"].numpy()
    names = L.category_names
    reg = {r[0]: r[1:] for r in L.start_regions}
    hw, th, Lx, dmin = L.width / 2, L.wall_thickness, L.length, L.min_goal_distance_same_region
    col = {"A->A": "#2e9e5b", "B->B": "#1f6fd1", "A->B": "#b5179e", "B->A": "#c2410c", "P->A": "#0e7490", "P->B": "#7c3aed"}
    fig, axs = plt.subplots(len(names), 1, figsize=(15, 3.35 * len(names)))
    for ax, (ci, nm) in zip(np.atleast_1d(axs), enumerate(names)):
        for (x, y, w, h) in [(-th, hw, Lx + 2 * th, th), (-th, -hw - th, Lx + 2 * th, th), (-th, -hw, th, 2 * hw), (Lx, -hw, th, 2 * hw)]:
            ax.add_patch(Rectangle((x, y), w, h, color="#3a3f47", lw=0))
        for s0, _ in L.section_bounds[1:]:
            ax.plot([s0, s0], [-hw, hw], ":", color="0.5", lw=0.8)
        for i, (px, py, r) in enumerate(P):
            ax.add_patch(Rectangle((px + disp[:, i, 0].min() - r, py + disp[:, i, 1].min() - r),
                                   np.ptp(disp[:, i, 0]) + 2 * r, np.ptp(disp[:, i, 1]) + 2 * r, color="#f2a33a", alpha=0.35, lw=0))
            ax.add_patch(Circle((px, py), r, color="k"))
        for rn, (x0, x1, y0, y1) in reg.items():
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="0.35", lw=1.0, ls="--"))
            ax.text(x0 + 0.03, y1 - 0.03, f"region {rn}", fontsize=7.5, color="0.35", va="top")
        a_, b_ = nm.split("->")
        if a_ not in L.goal_region_names:                  # starts inside the pole section: excluded discs (nominal poles)
            for px, py, r in P:
                ax.add_patch(Circle((px, py), r + L.footprint_radius + L.start_min_clearance, fill=False, ec="#d62728",
                                    lw=0.7, ls=":"))
        if a_ == b_:                                    # starts without a goal >= dmin away (excluded)
            x0, x1, y0, y1 = reg[a_]
            gx, gy = np.meshgrid(np.linspace(x0, x1, 400), np.linspace(y0, y1, 240))
            far = np.hypot(np.maximum(gx - x0, x1 - gx), np.maximum(gy - y0, y1 - gy))
            ax.contourf(gx, gy, far < dmin, levels=[0.5, 1.5], colors=["#d62728"], alpha=0.35)
            ax.contour(gx, gy, far, levels=[dmin], colors=["#d62728"], linewidths=0.8)
        m = np.nonzero(cat == ci)[0]
        frac = len(m) / N
        sel = m[:a.n]
        c = col.get(nm, "#444444")
        for i in sel:
            sx, sy, yaw = st[i]
            gx_, gy_ = gl[i]
            ax.plot([sx, gx_], [sy, gy_], "-", color=c, lw=0.6, alpha=0.45)
            ax.add_patch(Circle((sx, sy), L.footprint_radius, fill=False, ec=c, lw=0.5, alpha=0.5))
            ax.annotate("", xy=(sx + 0.28 * math.cos(yaw), sy + 0.28 * math.sin(yaw)), xytext=(sx, sy),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, mutation_scale=8))
            ax.plot(sx, sy, "o", color=c, ms=3.5)
            ax.plot(gx_, gy_, "*", color=c, ms=9, mec="k", mew=0.4)
        dist = np.hypot(*(gl[m] - st[m, :2]).T)
        head = np.degrees(np.angle(np.exp(1j * (st[m, 2] - np.arctan2(gl[m, 1] - st[m, 1], gl[m, 0] - st[m, 0])))))
        ax.set_title(f"{nm}: {frac:.1%} of {N} sampled episodes ({len(sel)} shown) | start-goal distance "
                     f"{dist.min():.2f}-{dist.max():.2f} m (mean {dist.mean():.2f}) | heading - goal direction "
                     f"[{head.min():+.1f}, {head.max():+.1f}] deg", fontsize=9.5)
        ax.set_xlim(-th - 0.05, Lx + th + 0.05)
        ax.set_ylim(-hw - th - 0.02, hw + th + 0.02)
        ax.set_aspect("equal")
        ax.set_xticks(np.arange(0, Lx + 0.01, 0.5))
        ax.set_yticks([-0.75, -0.45, 0, 0.45, 0.75])
        ax.tick_params(labelsize=7)
    fig.text(0.01, 0.003,
             "Corridor 7.0 x 1.5 m (inside), regions A x 0.4-2.0 m, B x 5.0-6.6 m, y +-0.45 m (dashed). Dots: robot starts (circle: "
             f"footprint r = {L.footprint_radius} m), arrows: initial heading (goal direction + U(+-{L.start_yaw_noise_deg:g} deg)), stars: "
             f"goals.\nRed dotted (pole-section starts): no start within {L.start_min_clearance:g} m footprint clearance of a pole (nominal positions shown).\nRed: starts excluded for same-region episodes (no goal >= {dmin:g} m in the region). Poles: nominal "
             "zigzag base (black), orange: displacement envelope.", fontsize=8, color="0.3", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print("saved", a.out)


if __name__ == "__main__":
    main()
