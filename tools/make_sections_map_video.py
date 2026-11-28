#!/usr/bin/env python3
"""Top-down MP4 of a recorded spatiotemporal (STS) evaluation episode: where each LiDAR section looks, when it scans
and what it holds. Reconstructed only from the episode folder (tools/episode_data.py; section-gated lidar.npz); numpy +
matplotlib + ffmpeg, no Isaac Lab / PyTorch / GPU.

Each frame (one per control step, 5 Hz): walls, goal, moving obstacles, trail and robot; one field-of-view wedge per
section (tinted; filled and outlined when the section acquires a scan at this step); the returns each section holds
(its last accepted scan, where it was measured; floor returns omitted), bright when just acquired and faint when held;
one card per section with the rate in force, SCAN / held age and the newly selected rate while it is pending
(lidar.npz row_section_hz_in_force / row_section_hz_selected).

    python tools/make_sections_map_video.py <eval_dir>/episode_0012       # -> episode_0012/episode_0012_sections_map.mp4
    python tools/make_sections_map_video.py --eval <eval_dir> --episodes 3 12 40

Options: --speed (default 2), --workers, --dpi, --out (one episode only).
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Wedge  # noqa: E402

import episode_data as ED  # noqa: E402
from make_video import ffmpeg_path  # noqa: E402

SEC_COL = ("#4287f5", "#f5a623", "#e84855", "#8c564b", "#e377c2")
BG, WALL, BAFFLE, TEXT, MUTED = "#f7f7f5", "#3d4049", "#e08a2c", "#1b1d24", "#7a7f8c"
OBST, TRAIL, ROBOT = "#9b6fc6", "#5b8def", "#22355e"
RANGE_M = 7.0                                                        # wedge length (m)
_G = {}


def section_data(ep):
    L, meta = ep["lidar"], ep["meta"]
    if "row_section_scan_index" not in L:
        raise SystemExit(f"{ep['dir']}: not a section-gated (STS) recording")
    n = int(meta["n_steps"])
    names = [str(x) for x in L["section_names"]]
    NS = len(names)
    rs, az = L["ray_section"], L["azimuth_deg"]
    span = [(float(az[rs == s].min()), float(az[rs == s].max())) for s in range(NS)]
    edges = [max(span[0])] + [0.5 * (min(span[s]) + max(span[s + 1])) for s in range(NS - 1)] + [min(span[-1])]
    acq = np.zeros((n + 1, NS), bool)
    keep = L["scan_step"] <= n
    acq[L["scan_step"][keep]] = L["scan_sections"][keep]
    acq[0] = False
    rates = (np.asarray(L["row_section_hz_in_force"], float), np.asarray(L["row_section_hz_selected"], float)) \
        if "row_section_hz_in_force" in L else None
    return dict(n=n, names=names, NS=NS, edges=edges, acq=acq, rates=rates)


def obstacles_at(ep, row):
    O, out = ep["obstacles"], []
    for j in range(len(O["ids"])):
        r = min(row, O["x"].shape[0] - 1)
        while r > 0 and not np.isfinite(O["x"][r, j]):
            r -= 1
        if bool(O["active"][j]) and np.isfinite(O["x"][r, j]):
            out.append((float(O["x"][r, j]), float(O["y"][r, j]), float(O["radius"][j])))
    return out


def draw_walls(ax, geo):
    for w in geo["walls"]:
        c, s = math.cos(w["yaw"]), math.sin(w["yaw"])
        hl, ht = w["length"] / 2, w["thickness"] / 2
        xy = [(w["cx"] + c * u - s * v, w["cy"] + s * u + c * v) for u, v in ((-hl, -ht), (hl, -ht), (hl, ht), (-hl, ht))]
        ax.add_patch(Polygon(xy, closed=True, fc=BAFFLE if w.get("name", "").startswith("Z") else WALL, ec="none",
                             zorder=5))


def render_frame(k, path):
    ep, D = _G["ep"], _G["D"]
    L, T, meta, geo = ep["lidar"], ep["traj"], ep["meta"], ep["geometry"]
    n, NS, names, edges = D["n"], D["NS"], D["names"], D["edges"]
    row = min(k, n)
    rr = min(row, n - 1) if n > 0 else 0
    done = k >= n
    fig = plt.figure(figsize=(8, 9), facecolor=BG)
    ax = fig.add_axes((0.03, 0.03, 0.94, 0.80))
    ax.set_facecolor(BG)
    half = float(geo.get("arena_interior_half_m", 2.835)) + 0.17
    ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_aspect("equal"); ax.axis("off")
    draw_walls(ax, geo)
    g, tol = meta["goal"], meta["terminations"]["goal_tolerance_m"]
    ax.add_patch(Circle((g["x"], g["y"]), tol, fc="#2ea043", alpha=0.18, ec="#2ea043", lw=1.2, zorder=2))
    ax.plot(g["x"], g["y"], marker="*", color="#2ea043", ms=13, zorder=3)
    for x, y, r in obstacles_at(ep, row):
        ax.add_patch(Circle((x, y), r, fc=OBST, ec="white", lw=1.2, alpha=0.9, zorder=6))
    ax.plot(T["x"][:row + 1], T["y"][:row + 1], color=TRAIL, lw=2.2, alpha=0.8, solid_capstyle="round", zorder=4)
    # sensor pose (trajectory + mount) and section wedges
    x, y, yaw = float(T["x"][row]), float(T["y"][row]), float(T["yaw"][row])
    m = np.asarray(L["mount_offset_xyz"], float)
    ox, oy = x + math.cos(yaw) * m[0] - math.sin(yaw) * m[1], y + math.sin(yaw) * m[0] + math.cos(yaw) * m[1]
    fwd = math.degrees(yaw)
    rs = L["ray_section"]
    for s in range(NS):
        col = SEC_COL[s % len(SEC_COL)]
        fresh = bool(D["acq"][row, s]) and row < n
        ax.add_patch(Wedge((ox, oy), RANGE_M, fwd + edges[s + 1], fwd + edges[s], fc=col, alpha=0.32 if fresh else 0.07,
                           ec="none", zorder=1))
        if fresh:
            ax.add_patch(Wedge((ox, oy), RANGE_M, fwd + edges[s + 1], fwd + edges[s], fc="none", ec=col, lw=1.6,
                               zorder=1.5))
        sc = ED.lidar_scan(ep, int(L["row_section_scan_index"][row, s]))
        mm = (rs == s) & sc["hit"] & (sc["points"][:, 2] > 0.01)
        ax.scatter(sc["points"][mm, 0], sc["points"][mm, 1], s=4 if fresh else 2.5, c=col, linewidths=0,
                   alpha=1.0 if fresh else 0.45, zorder=7)
    # robot
    col_r = {"success": "#2ea043"}.get(meta["outcome"], "#d1242f") if done else ROBOT
    ax.add_patch(Circle((x, y), meta["robot"]["footprint_radius_m"], fc=col_r, ec="white", lw=1.5, alpha=0.95, zorder=8))
    ax.plot([x, x + 0.22 * math.cos(yaw)], [y, y + 0.22 * math.sin(yaw)], color="white", lw=2.2, zorder=9,
            solid_capstyle="round")
    # header: section cards
    cw, gap = 0.29, 0.02
    x0 = 0.5 - (NS * cw + (NS - 1) * gap) / 2
    for s in range(NS):
        col = SEC_COL[s % len(SEC_COL)]
        fresh = bool(D["acq"][row, s]) and row < n
        sc_i = int(L["row_section_scan_index"][row, s])
        age = float(T["t_sim"][row]) - float(L["scan_t_sim"][sc_i])
        cx = x0 + s * (cw + gap)
        fig.patches.append(FancyBboxPatch((cx, 0.855), cw, 0.085, boxstyle="round,pad=0,rounding_size=0.012",
                                          transform=fig.transFigure, fc="white", ec="#dcdde2", lw=1, zorder=1))
        fig.patches.append(FancyBboxPatch((cx, 0.855), 0.008, 0.085, boxstyle="round,pad=0,rounding_size=0.003",
                                          transform=fig.transFigure, fc=col, ec="none", zorder=2))
        fig.text(cx + 0.022, 0.92, names[s].upper(), color=col, fontsize=10, fontweight="bold", va="center")
        f = sel = None
        if D["rates"] is not None:
            f, sel = D["rates"][0][rr, s], D["rates"][1][rr, s]
        fig.text(cx + 0.022, 0.878, "–" if f is None or not np.isfinite(f) else f"{f:g} Hz", color=TEXT, fontsize=15,
                 fontweight="bold", va="center")
        if fresh:
            fig.text(cx + cw - 0.012, 0.92, "SCAN", color="white", fontsize=9, fontweight="bold", ha="right", va="center",
                     bbox=dict(boxstyle="round,pad=0.25", fc=col, ec="none"))
        else:
            fig.text(cx + cw - 0.012, 0.92, f"held {age:.1f} s", color=MUTED, fontsize=9, ha="right", va="center")
        if sel is not None and np.isfinite(sel) and np.isfinite(f) and sel != f:
            fig.text(cx + cw - 0.012, 0.878, f"next {sel:g} Hz", color=MUTED, fontsize=9, ha="right", va="center")
    fc = meta.get("section_gate", {}).get("frame_cost")
    foot = "  ·  ".join([meta.get("exp_id", "").split("_")[0]] + ([f"frame cost {fc:g}"] if fc is not None else [])
                        + [f"episode {int(meta['episode_index'])}", f"t {float(T['t_sim'][row]):4.1f} s"])
    fig.text(0.5, 0.965, foot, color=MUTED, fontsize=10, ha="center", va="center")
    if done:
        fig.text(0.5, 0.045, meta["outcome"].upper().replace("_", " "), color="white", fontsize=12, fontweight="bold",
                 ha="center", va="center", bbox=dict(boxstyle="round,pad=0.4", fc=col_r, ec="none"))
    fig.savefig(path, dpi=_G["dpi"], facecolor=BG)
    plt.close(fig)


def _work(job):
    render_frame(*job)


def render(ep, out, speed=2.0, workers=8, dpi=110):
    _G.update(ep=ep, D=section_data(ep), dpi=dpi)
    dt = float(ep["meta"]["control"]["control_dt_s"])
    n = _G["D"]["n"]
    frames = n + 1 + int(1.5 / dt)
    tmp = Path(tempfile.mkdtemp(prefix="sections_map_"))
    try:
        jobs = [(k, tmp / f"f{k:05d}.png") for k in range(frames)]
        if workers > 1:
            with get_context("fork").Pool(workers) as pool:
                pool.map(_work, jobs, chunksize=4)
        else:
            for j in jobs:
                _work(j)
        subprocess.run([ffmpeg_path(), "-y", "-loglevel", "error", "-framerate", f"{speed / dt:g}", "-i",
                        str(tmp / "f%05d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                        "-c:v", "libx264", "-crf", "18", str(out)], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out, frames


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("episode_dirs", nargs="*")
    p.add_argument("--eval")
    p.add_argument("--episodes", type=int, nargs="+")
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    p.add_argument("--dpi", type=int, default=110)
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
        out = Path(a.out) if a.out else d / f"{d.name}_sections_map.mp4"
        print(*render(ED.load_episode(d), out, a.speed, a.workers, a.dpi), "frames", flush=True)


if __name__ == "__main__":
    main()
