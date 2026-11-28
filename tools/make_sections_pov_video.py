#!/usr/bin/env python3
"""Section-gated LiDAR point-of-view MP4 of a recorded spatiotemporal (STS) evaluation episode: what each horizontal
section of the 3D LiDAR samples, when, and at which rate. Reconstructed only from the episode folder
(tools/episode_data.py; section-gated lidar.npz of AdaptiveSensing/evaluation/spatiotemporal/recorder.py); no st_nav,
Isaac Lab, PyTorch or GPU; numpy + matplotlib + ffmpeg.

Each frame (one per control step, 5 Hz):
  * LiDAR point of view (virtual camera at the sensor's CURRENT pose: trajectory pose + mount): the scene (walls,
    baffles, moving obstacles at this step), the sections as vertical bands (dividers at the section boundaries) and
    the composite point cloud the navigation policy receives, coloured by range. Every section shows the points of the
    scan it last accepted, at the world position where they were measured, so a held section drifts against the live
    scene as the robot moves. Band state: acquired at this step = bright frame and "SCAN"; held = grey veil and the age
    of its scan. Band header: rate in force (gate) and the rate the policy selected at this instant.
  * top-down map: walls, moving obstacles, trail, robot, one field-of-view wedge per section (filled when it scans at
    this step) and the composite points coloured by section
  * per-section timelines over the whole episode: rate in force (solid) and selected (dashed), acquisitions (ticks),
    cursor at the current time

The selected / in-force rates come from lidar.npz row_section_hz_selected / row_section_hz_in_force (evaluations run
after they were added to the recorder); without them the headers and timelines show acquisitions only.

    python tools/make_sections_pov_video.py <eval_dir>/episode_0012           # -> episode_0012/episode_0012_sections_pov.mp4
    python tools/make_sections_pov_video.py --eval <eval_dir> --episodes 3 12 40   # one video per episode

Options: --speed (playback speed vs simulated time, default 2), --depth-max (range colour scale, default 8 m),
--clean (noise-free ranges), --workers, --dpi, --out (one episode only).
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
from matplotlib.patches import Circle, Rectangle, Wedge  # noqa: E402

import episode_data as ED  # noqa: E402
import viz_common as V  # noqa: E402
from make_pov_video import DEPTH_CMAP, ang, box_faces, cyl_faces, draw_scene, obstacles_at, rot_rpy, scene_boxes  # noqa: E402
from make_video import ffmpeg_path  # noqa: E402

SEC_COL = ("#1f77b4", "#ff7f0e", "#d62728", "#8c564b", "#e377c2")    # section colours (left to right)
SCAN_COL = "#00c853"                                                 # "acquired at this step" highlight
POV_MARGIN_AZ, POV_MARGIN_EL = 4.0, 3.0                              # deg beyond the LiDAR FoV
RATE_TICKS = (0.2, 0.5, 1, 2, 4)
_G = {}


# --------------------------------------------------------------------------------------------- data
def prepare(ep, depth_max, clean, dpi):
    L = ep["lidar"]
    if not ED.is_per_scan(ep) or "row_section_scan_index" not in L:
        raise SystemExit(f"{ep['dir']}: not a section-gated 3D-LiDAR recording (row_section_scan_index missing)")
    meta, T = ep["meta"], ep["traj"]
    n = int(meta["n_steps"])
    names = [str(x) for x in L["section_names"]]
    NS = len(names)
    rs = L["ray_section"]
    az = L["azimuth_deg"]
    span = [(float(az[rs == s].min()), float(az[rs == s].max())) for s in range(NS)]    # (min, max) azimuth
    # band edges (left = +azimuth): outer FoV edges and midpoints between neighbouring sections
    edges = [max(span[0])] + [0.5 * (min(span[s]) + max(span[s + 1])) for s in range(NS - 1)] + [min(span[-1])]
    el = L["elevation_deg"]
    fov = (float(az.min()), float(az.max()), float(el.min()), float(el.max()))
    lim = (max(abs(fov[0]), abs(fov[1])) + POV_MARGIN_AZ, max(abs(fov[2]), abs(fov[3])) + POV_MARGIN_EL)
    acq = np.zeros((n + 1, NS), bool)                               # section s accepted the scan of row k (k >= 1)
    ss, sec = L["scan_step"], L["scan_sections"]
    keep = ss <= n
    acq[ss[keep]] = sec[keep]
    acq[0] = False                                                  # the reset scan is not a gated acquisition
    rates = None
    if "row_section_hz_in_force" in L:
        rates = (np.asarray(L["row_section_hz_in_force"], float), np.asarray(L["row_section_hz_selected"], float))
    boxes = scene_boxes(ep)
    _G.update(ep=ep, n=n, names=names, NS=NS, edges=edges, fov=fov, lim=lim, acq=acq, rates=rates, boxes=boxes,
              Rm=rot_rpy(L["mount_rpy_deg"]), mount=np.asarray(L["mount_offset_xyz"], float), depth_max=depth_max,
              clean=clean, dpi=dpi, dt=float(meta["control"]["control_dt_s"]),
              half=float(ep["geometry"].get("arena_interior_half_m", 2.835)) + 0.15,
              scans={}, polys_static=[(f, (0.80, 0.80, 0.82) if not b[6] else (0.95, 0.80, 0.62))
                                      for b in boxes for f in box_faces(b)])
    return _G


def scan_pts(s):
    """World points and ranges (hits only) of scan s, with the section of every ray kept."""
    if s not in _G["scans"]:
        sc = ED.lidar_scan(_G["ep"], s, clean=_G["clean"])
        _G["scans"][s] = (sc["points"], sc["ranges"], sc["hit"], sc["t_sim"])
    return _G["scans"][s]


def sensor_pose(row):
    """Sensor origin and axes (columns, env frame) at control-step row `row`: trajectory pose + mount (base pitch /
    roll not recorded per row; < 5 mm against the recorded scan origins)."""
    T, m = _G["ep"]["traj"], _G["mount"]
    x, y, yaw = float(T["x"][row]), float(T["y"][row]), float(T["yaw"][row])
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.array([x, y, 0.0]) + Rz @ m, Rz @ _G["Rm"]


def section_state(row):
    """Per section at row: (scan index, acquired at this step, age s, rate in force, rate selected)."""
    L, T, n = _G["ep"]["lidar"], _G["ep"]["traj"], _G["n"]
    rr = min(row, n - 1) if n > 0 else 0                            # terminal row carries no decision: show the last
    out = []
    for s in range(_G["NS"]):
        sc = int(L["row_section_scan_index"][row, s])
        age = float(T["t_sim"][row]) - float(L["scan_t_sim"][sc])
        f = sel = None
        if _G["rates"] is not None:
            f, sel = float(_G["rates"][0][rr, s]), float(_G["rates"][1][rr, s])
        out.append((sc, bool(_G["acq"][row, s]) and row < n, age, f, sel))
    return out


def hz(v):
    return "-" if v is None or not np.isfinite(v) else f"{v:g} Hz"


# --------------------------------------------------------------------------------------------- frame
def render_frame(k, path):
    ep, n, NS, names = _G["ep"], _G["n"], _G["NS"], _G["names"]
    L, T, meta = ep["lidar"], ep["traj"], ep["meta"]
    row = min(k, n)
    done = k >= n
    lim, fov, edges, dmax = _G["lim"], _G["fov"], _G["edges"], _G["depth_max"]
    o, R = sensor_pose(row)
    st = section_state(row)
    rs = L["ray_section"]

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0], width_ratios=[1.75, 1.0])

    # ---------------- POV
    ax = fig.add_subplot(gs[0, 0])
    polys = _G["polys_static"] + [(f, (0.80, 0.72, 0.88)) for c in obstacles_at(ep, row) for f in cyl_faces(*c)]
    draw_scene(ax, polys, o, R, lim, _G["half"], faint=True)
    P, Rg, S_ = [], [], []
    for s, (sc, _, _, _, _) in enumerate(st):
        pts, rng, hit, _ = scan_pts(sc)
        m = (rs == s) & hit
        P.append(pts[m]); Rg.append(rng[m]); S_.append(np.full(int(m.sum()), s))
    P, Rg = np.concatenate(P), np.concatenate(Rg)
    q = (P - o) @ R
    front = q[:, 0] > 0.05
    a_, e_ = ang(q[front])
    order = np.argsort(-Rg[front])
    pc = ax.scatter(a_[order], e_[order], s=7, c=Rg[front][order], cmap=DEPTH_CMAP, vmin=0, vmax=dmax, linewidths=0,
                    zorder=3)
    AZ, EL = lim
    el0, el1 = fov[2], fov[3]
    for s, (sc, fresh, age, f, sel) in enumerate(st):
        lo, hi = edges[s + 1], edges[s]                             # band azimuths (hi = left edge)
        if fresh:
            ax.add_patch(Rectangle((lo, el0), hi - lo, el1 - el0, fc="none", ec=SCAN_COL, lw=4, zorder=5))
            ax.text(0.5 * (lo + hi), el0 + 0.6, "SCAN", color=SCAN_COL, fontsize=15, fontweight="bold", ha="center",
                    va="bottom", zorder=6, bbox=dict(fc="white", alpha=0.75, ec="none", pad=1))
        else:
            ax.add_patch(Rectangle((lo, el0), hi - lo, el1 - el0, fc="0.35", alpha=0.22, ec="none", zorder=4))
            ax.text(0.5 * (lo + hi), el0 + 0.6, f"held {age:3.1f} s", color="0.15", fontsize=12, ha="center",
                    va="bottom", zorder=6, bbox=dict(fc="white", alpha=0.75, ec="none", pad=1))
        head = f"{names[s].upper()}  {hz(f)}" + (f"\nselected {hz(sel)}" if sel is not None else "")
        ax.text(0.5 * (lo + hi), el1 + 0.4, head, color=SEC_COL[s % len(SEC_COL)], fontsize=11, fontweight="bold",
                ha="center", va="bottom", zorder=6, linespacing=1.15)
    for e in edges:
        ax.plot([e, e], [el0, el1], color="k", lw=1.6 if e in (edges[0], edges[-1]) else 1.2,
                ls="-" if e in (edges[0], edges[-1]) else "--", zorder=5)
    ax.set_xlim(AZ, -AZ); ax.set_ylim(-EL, EL + 4.2); ax.set_aspect("equal")
    ax.set_facecolor("#f4f4f4")
    ax.tick_params(labelsize=7)
    ax.set_xlabel("azimuth [deg] (left = +)", fontsize=8); ax.set_ylabel("elevation [deg]", fontsize=8)
    ax.set_title("LiDAR point of view at the current pose: the composite point cloud the navigation policy receives\n"
                 f"(range, {'noise-free' if _G['clean'] else 'observed'}; each section = its last accepted scan, drawn "
                 "where it was measured; header: rate in force / selected)", fontsize=9.5)
    fig.colorbar(pc, ax=ax, fraction=0.025, pad=0.01).set_label("range [m]", fontsize=8)

    # ---------------- top-down map
    a3 = fig.add_subplot(gs[0, 1])
    V.draw_walls(a3, ep["geometry"])
    V.draw_goal(a3, meta)
    for x, y, r, _ in obstacles_at(ep, row):
        a3.add_patch(Circle((x, y), r, fc="tab:purple", alpha=0.6, ec="k"))
    a3.plot(T["x"][:row + 1], T["y"][:row + 1], color="tab:blue", lw=1.2)
    fwd = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    for s, (sc, fresh, _, _, _) in enumerate(st):
        col = SEC_COL[s % len(SEC_COL)]
        a3.add_patch(Wedge((o[0], o[1]), 7.0, fwd + edges[s + 1], fwd + edges[s], fc=SCAN_COL if fresh else col,
                           alpha=0.35 if fresh else 0.07, ec=col, lw=0.6, zorder=2))
        pts, _, hit, _ = scan_pts(sc)
        m = (rs == s) & hit & (pts[:, 2] > 0.01)                    # floor returns omitted on the map
        a3.scatter(pts[m, 0], pts[m, 1], s=1.2, c=col, linewidths=0, zorder=3)
    x, y, yaw = float(T["x"][row]), float(T["y"][row]), float(T["yaw"][row])
    a3.add_patch(Circle((x, y), meta["robot"]["footprint_radius_m"], ec="navy", alpha=0.45, zorder=4,
                        fc=V.OUTCOME_COLORS.get(meta["outcome"], "tab:blue") if done else "tab:blue"))
    a3.plot([x, x + 0.25 * math.cos(yaw)], [y, y + 0.25 * math.sin(yaw)], color="navy", lw=2, zorder=5)
    V.setup_map(a3, ep["geometry"], "top-down: section fields of view (green = scanning now),\nheld returns by section",
                fontsize=9)
    a3.text(0.02, 0.98, f"t {T['t_sim'][row]:5.1f} s  v {T['v_mps'][row]:4.2f} m/s\nclr {T['clearance_m'][row]:5.3f} m"
            + (f"\n{meta['outcome'].upper().replace('_', ' ')}" if done else ""), transform=a3.transAxes, fontsize=8,
            family="monospace", va="top", bbox=dict(fc="white", alpha=0.8, ec="none"))

    # ---------------- per-section timelines
    sub = gs[1, :].subgridspec(NS, 1, hspace=0.12)
    t = np.asarray(T["t_sim"], float)
    tc = float(t[row])
    for s in range(NS):
        a = fig.add_subplot(sub[s])
        col = SEC_COL[s % len(SEC_COL)]
        if _G["rates"] is not None:
            f, sel = _G["rates"][0][:n, s], _G["rates"][1][:n, s]
            a.step(t[:n], f, where="post", color=col, lw=1.8, label="in force")
            a.step(t[:n], sel, where="post", color="k", lw=0.8, ls="--", alpha=0.6, label="selected")
        tk = t[np.nonzero(_G["acq"][:n + 1, s])[0]]
        a.vlines(tk, 0.13, 0.17, color=SCAN_COL, lw=1.6)
        a.axvline(tc, color="tab:red", lw=1)
        a.set_yscale("log"); a.set_ylim(0.12, 5.5)
        a.set_yticks(RATE_TICKS); a.set_yticklabels([f"{v:g}" for v in RATE_TICKS])
        a.minorticks_off()
        a.set_xlim(0, max(float(t[n]), 1.0))
        a.grid(lw=0.3)
        a.tick_params(labelsize=7)
        a.set_ylabel(f"{names[s]}\n[Hz]", fontsize=8, color=col)
        n_acq = int(_G["acq"][:row + 1, s].sum())
        a.text(0.995, 0.92, f"{n_acq} scans so far", transform=a.transAxes, ha="right", va="top", fontsize=7.5,
               bbox=dict(fc="white", alpha=0.7, ec="none"))
        if s == 0:
            a.set_title("per-section rate (solid: in force, dashed: selected; green ticks: acquisitions)", fontsize=9)
            if _G["rates"] is not None:
                a.legend(fontsize=7, loc="upper left", ncol=2)
        if s < NS - 1:
            a.tick_params(labelbottom=False)
        else:
            a.set_xlabel("t [s]", fontsize=8)

    fse = float(((_G["acq"][:row + 1] * L["section_rays"]).sum() + L["section_rays"].sum()) / L["section_rays"].sum())
    fig.suptitle(f"{meta.get('exp_id', '')}  {meta.get('protocol', '')}  {meta.get('policy', '')}\n"
                 f"{V.episode_title(meta)}  |  t = {row * _G['dt']:5.1f} s, step {row}  |  full-scan equivalents so far "
                 f"{fse:5.1f} (reset scan incl.)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=_G["dpi"])
    plt.close(fig)


def _work(job):
    render_frame(*job)


def render(ep, out, speed=2.0, depth_max=8.0, clean=False, workers=8, dpi=90):
    prepare(ep, depth_max, clean, dpi)
    dt, n = _G["dt"], _G["n"]
    frames = n + 1 + int(1.5 / dt)
    tmp = Path(tempfile.mkdtemp(prefix="sections_pov_"))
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
                        "-c:v", "libx264", "-crf", "20", str(out)], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out, frames


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("episode_dirs", nargs="*", help="episode folder(s) of a section-gated (STS) evaluation")
    p.add_argument("--eval", help="evaluation folder (with --episodes)")
    p.add_argument("--episodes", type=int, nargs="+", help="episode indices in --eval")
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--depth-max", dest="depth_max", type=float, default=8.0)
    p.add_argument("--clean", action="store_true", help="noise-free ranges")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    p.add_argument("--dpi", type=int, default=90)
    p.add_argument("--out", default=None, help="output file (one episode only)")
    a = p.parse_args()
    dirs = [Path(d) for d in a.episode_dirs]
    if a.eval:
        if not a.episodes:
            p.error("--eval needs --episodes (no video for every episode)")
        dirs += ED.episode_dirs(a.eval, a.episodes)
    if not dirs:
        p.error("give episode folders or --eval <dir> --episodes ...")
    if a.out and len(dirs) > 1:
        p.error("--out only with one episode")
    for d in dirs:
        out = Path(a.out) if a.out else d / f"{d.name}_sections_pov.mp4"
        out, frames = render(ED.load_episode(d), out, a.speed, a.depth_max, a.clean, a.workers, a.dpi)
        print(out, frames, "frames", flush=True)


if __name__ == "__main__":
    main()
