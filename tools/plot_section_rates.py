#!/usr/bin/env python3
"""Static figure of the per-section sensing rates of a recorded spatiotemporal (STS) evaluation episode: for every
section, the rate in force (the rate the section's gate applies: the policy's selection at the section's accepted
scans; selections between scans have no effect and are not drawn) and the acquisitions (ticks). Reads only the episode
folder (lidar.npz row_section_hz_in_force, scan_step, scan_sections); numpy + matplotlib.

    python tools/plot_section_rates.py <eval_dir>/episode_0012          # -> episode_0012/episode_0012_section_rates.png
    python tools/plot_section_rates.py --eval <eval_dir> --episodes 3 12 40 [--format pdf]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import episode_data as ED  # noqa: E402
from make_sections_map_video import MUTED, SEC_COL, TEXT, section_data  # noqa: E402

RATE_TICKS = (0.2, 0.5, 1, 2, 4)


def plot(ep, out, dpi=160):
    D = section_data(ep)
    if D["rates"] is None:
        raise SystemExit(f"{ep['dir']}: no per-step section rates in lidar.npz (re-run the evaluation with --record)")
    L, T, meta = ep["lidar"], ep["traj"], ep["meta"]
    n, NS, names = D["n"], D["NS"], D["names"]
    t = np.asarray(T["t_sim"], float)
    f = D["rates"][0]
    fig, axs = plt.subplots(NS, 1, figsize=(11, 1.55 * NS + 1.0), sharex=True)
    axs = np.atleast_1d(axs)
    for s, a in enumerate(axs):
        col = SEC_COL[s % len(SEC_COL)]
        a.step(t[:n], f[:n, s], where="post", color=col, lw=2.2)
        tk = t[np.nonzero(D["acq"][:n + 1, s])[0]]
        a.vlines(tk, 0.135, 0.165, color=col, lw=1.4)
        a.set_yscale("log"); a.set_ylim(0.12, 5.5); a.minorticks_off()
        a.set_yticks(RATE_TICKS); a.set_yticklabels([f"{v:g}" for v in RATE_TICKS])
        a.set_xlim(0, float(t[n]))
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color("#c9ccd3")
        a.tick_params(colors=MUTED, labelsize=8)
        a.grid(axis="y", color="#e6e7eb", lw=0.8)
        acq = int(D["acq"][:n + 1, s].sum())
        mean_f = float(np.mean(f[:n, s]))
        a.text(-0.075, 0.5, names[s].upper(), transform=a.transAxes, color=col, fontsize=11, fontweight="bold",
               ha="right", va="center")
        a.text(1.0, 1.02, f"{acq} scans  ·  mean {mean_f:.2f} Hz", transform=a.transAxes, color=MUTED, fontsize=8.5,
               ha="right", va="bottom")
        a.set_ylabel("Hz", color=MUTED, fontsize=8)
    axs[-1].set_xlabel("t [s]", color=MUTED, fontsize=9)
    fc = meta.get("section_gate", {}).get("frame_cost")
    fse = float(meta.get("section_gate", {}).get("fse", np.nan))
    title = "  ·  ".join([meta.get("exp_id", "").split("_")[0]] + ([f"frame cost {fc:g}"] if fc is not None else [])
                         + [f"episode {int(meta['episode_index'])}", meta["outcome"], f"{float(t[n]):.1f} s"]
                         + ([f"{fse:.1f} full-scan equivalents"] if np.isfinite(fse) else []))
    fig.suptitle(title, color=TEXT, fontsize=11)
    fig.text(0.5, 0.005, "line: sensing rate in force (set at each accepted scan)  ·  ticks: acquisitions", color=MUTED,
             fontsize=8, ha="center", va="bottom")
    fig.tight_layout(rect=(0.04, 0.03, 1, 0.95))
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("episode_dirs", nargs="*")
    p.add_argument("--eval")
    p.add_argument("--episodes", type=int, nargs="+")
    p.add_argument("--format", default="png", choices=("png", "pdf", "svg"))
    p.add_argument("--dpi", type=int, default=160)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    dirs = [Path(d) for d in a.episode_dirs]
    if a.eval:
        if not a.episodes:
            p.error("--eval needs --episodes")
        dirs += ED.episode_dirs(a.eval, a.episodes)
    if not dirs:
        p.error("give episode folders or --eval <dir> --episodes ...")
    if a.out and len(dirs) > 1:
        p.error("--out only with one episode")
    for d in dirs:
        out = Path(a.out) if a.out else d / f"{d.name}_section_rates.{a.format}"
        print(plot(ED.load_episode(d), out, a.dpi), flush=True)


if __name__ == "__main__":
    main()
