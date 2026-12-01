#!/usr/bin/env python3
"""Compare 3D LiDAR presets at identical robot poses and layouts (outputs of tests/sim/lidar3d_resolution_validation.py,
one .npz per preset, same seed / num_envs). numpy + matplotlib, no simulator.

    python tools/compare_lidar_resolutions.py [--dir tests/sim/results/lidar3d_resolutions]

Per valid pose (footprint clearance > 1 cm) and active pole: horizontal distance / bearing from the sensor, beams hitting
the pole per preset (a ray hits a pole when its hit point lies on the pole surface; cross-checked against the analytic
oracle in the validation run). "Visible" = hit by the 139 x 34 sensor (0.2 deg spacing: the reference for line of sight,
field of view and occlusion). Detection = at least one beam on the pole.
Writes <dir>/compare/report.json and figures: rays.png, detection.png, example_<i>.png (+ _noise).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

PRESETS = ("r4_139x34", "r4_dense_15x10", "r4_sparse_5x10")
LABEL = {"r4_139x34": "139 x 34 (4726)", "r4_dense_15x10": "dense 15 x 10 (150)", "r4_sparse_5x10": "sparse 5 x 10 (50)"}
COLOR = {"r4_139x34": "#6b7280", "r4_dense_15x10": "#1f6fd1", "r4_sparse_5x10": "#2f9e44"}
POLE_HIT = "#e8590c"
HFOV = 14.0


def quat_rot(q, v):
    """Rotate v (..., 3) by unit quaternions q (..., 4) wxyz."""
    w, x, y, z = q[..., 0:1], q[..., 1:2], q[..., 2:3], q[..., 3:4]
    u = np.concatenate([x, y, z], -1)
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def points(D, k, e, noisy=False):
    """(R, 3) env-local hit points of pose k, env e (no-return rays: NaN)."""
    r = (D["noisy"] if noisy else D["clean"])[k, e].astype(np.float64)
    d = quat_rot(np.broadcast_to(D["quat"][k, e], (len(r), 4)), D["dirs_b"])
    p = D["origin"][k, e][None] + d * r[:, None]
    p[r >= 12.0 - 1e-4] = np.nan
    return p


def load(d):
    out = {}
    for p in PRESETS:
        z = np.load(os.path.join(d, f"{p}.npz"))
        out[p] = {k: z[k] for k in z.files}
    return out


def pole_table(Ds):
    """One row per (valid pose, env, active pole): geometry + beams per preset."""
    ref = Ds[PRESETS[0]]
    P, N = ref["valid"].shape
    poles = ref["poles"]                                           # (N, 4, 3) env-local
    rows = []
    yaw = ref["pose"][..., 2]
    x0 = float(ref["x_offset"])
    for k in range(P):
        for e in range(N):
            if not ref["valid"][k, e]:
                continue
            o = ref["origin"][k, e]
            for j in range(poles.shape[1]):
                if poles[e, j, 2] <= 0:
                    continue
                dx, dy = poles[e, j, 0] - o[0], poles[e, j, 1] - o[1]
                b = math.degrees(math.atan2(dy, dx) - yaw[k, e])
                b = (b + 180) % 360 - 180
                rows.append({"pose": k, "env": e, "pole": j, "dist": math.hypot(dx, dy), "bearing": b,
                             "robot_x": float(ref["pose"][k, e, 0] - x0), "ahead": dx > 0,
                             **{p: int((Ds[p]["pole_id"][k, e] == j).sum()) for p in PRESETS}})
    return rows


def region(D, k, e):
    """Region of the robot (corridor frame): start / poles / empty / goal."""
    x = float(D["pose"][k, e, 0] - D["x_offset"])
    lid = str(D["layout_ids"][e])
    if x < 0.8:
        return "start"
    if x >= 5.2:
        return "goal"
    first = lid.endswith("poles_first")
    in_s2 = x < 3.0
    return "poles" if in_s2 == first else "empty"


def stats(rows):
    vis = [r for r in rows if r[PRESETS[0]] > 0]
    out = {"pose_pole_pairs": len(rows), "visible_pairs": len(vis)}
    for p in PRESETS[1:]:
        det = [r for r in vis if r[p] > 0]
        out[p] = {"detected_given_visible": len(det) / max(1, len(vis)),
                  "beams_on_pole_median_when_detected": float(np.median([r[p] for r in det])) if det else 0.0,
                  "beams_on_pole_max": int(max([r[p] for r in vis], default=0))}
    dn = [r for r in vis if r["r4_dense_15x10"] > 0 and r["r4_sparse_5x10"] == 0]
    sd = [r for r in vis if r["r4_sparse_5x10"] > 0 and r["r4_dense_15x10"] == 0]
    out["dense_detects_sparse_misses"] = {"n": len(dn), "fraction_of_visible": len(dn) / max(1, len(vis)),
                                          "median_dist_m": float(np.median([r["dist"] for r in dn])) if dn else None}
    out["sparse_detects_dense_misses"] = {"n": len(sd), "fraction_of_visible": len(sd) / max(1, len(vis))}
    bins = np.arange(0.0, 5.01, 0.25)
    curve = []
    for a, b in zip(bins[:-1], bins[1:]):
        rs = [r for r in vis if a <= r["dist"] < b]
        if len(rs) < 5:
            continue
        curve.append({"dist": [a, b], "n": len(rs),
                      **{p: {"p_detect": float(np.mean([r[p] > 0 for r in rs])),
                             "beams_mean": float(np.mean([r[p] for r in rs]))} for p in PRESETS}})
    out["by_distance"] = curve
    bb = np.arange(0, 15.01, 2.5)
    out["by_abs_bearing"] = [{"abs_bearing_deg": [a, b], "n": len(rs),
                              **{p: float(np.mean([r[p] > 0 for r in rs])) for p in PRESETS[1:]}}
                             for a, b in zip(bb[:-1], bb[1:])
                             for rs in [[r for r in vis if a <= abs(r["bearing"]) < b]] if rs]
    return out


# ----------------------------------------------------------------------------------------------------- figures --
def fig_rays(Ds, path):
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2), sharex=True, sharey=True)
    for ax, p in zip(axs, PRESETS):
        az, el = Ds[p]["azimuths_deg"], Ds[p]["elevations_deg"]
        ax.scatter(az, el, s=2 if len(az) > 1000 else 18, color=COLOR[p])
        ax.add_patch(Rectangle((-14, -7), 28, 14, fill=False, ls="--", color="k", lw=0.8))
        ax.set_title(f"{LABEL[p]}: {len(np.unique(az))} columns x {len(np.unique(el))} rows")
        ax.set_xlim(15.5, -15.5)
        ax.set_ylim(-8, 8)
        ax.set_aspect("equal")
        ax.set_xlabel("azimuth [deg] (sensor frame, left = +)")
        ax.grid(alpha=0.25)
    axs[0].set_ylabel("elevation [deg] (before the 6.75 deg mount pitch)")
    fig.suptitle("Ray directions per acquisition (dashed: 28 x 14 deg field of view)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_detection(st, rows, path):
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    c = st["by_distance"]
    x = [np.mean(b["dist"]) for b in c]
    for p in PRESETS:
        axs[0].plot(x, [b[p]["p_detect"] for b in c], "o-", color=COLOR[p], label=LABEL[p])
        axs[1].plot(x, [b[p]["beams_mean"] for b in c], "o-", color=COLOR[p], label=LABEL[p])
    for d, p in ((2.29, "r4_dense_15x10"), (0.65, "r4_sparse_5x10")):
        axs[0].axvline(d, color=COLOR[p], ls=":", lw=1)
    axs[0].set_title("P(pole detected | visible to the 139 x 34 sensor)\ndotted: horizontal guarantee 2.29 m / 0.65 m")
    axs[0].set_xlabel("horizontal distance sensor -> pole axis [m]")
    axs[0].set_ylim(-0.03, 1.03)
    axs[1].set_yscale("log")
    axs[1].set_title("mean beams on a visible pole")
    axs[1].set_xlabel("distance [m]")
    vis = [r for r in rows if r[PRESETS[0]] > 0]
    for p, mk in (("r4_dense_15x10", "o"), ("r4_sparse_5x10", "x")):
        miss = [r for r in vis if r[p] == 0]
        axs[2].scatter([r["dist"] for r in miss], [r["bearing"] for r in miss], s=8, marker=mk, color=COLOR[p], alpha=0.5,
                       label=f"{LABEL[p]}: missed ({len(miss)} of {len(vis)})")
    axs[2].axhline(14, color="k", lw=0.6, ls="--")
    axs[2].axhline(-14, color="k", lw=0.6, ls="--")
    axs[2].set_title("visible poles missed (distance, bearing)")
    axs[2].set_xlabel("distance [m]")
    axs[2].set_ylabel("bearing of the pole axis [deg]")
    for a in axs:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def range_image(D, k, e, noisy=False):
    img = np.full((int(D["rows"]), int(D["cols"])), np.nan)
    r = (D["noisy"] if noisy else D["clean"])[k, e]
    img[D["grid_row"], D["grid_col"]] = r
    return img


def draw_map(ax, D, e, xlim):
    W = 1.5
    ax.add_patch(Rectangle((xlim[0], -W / 2), xlim[1] - xlim[0], W, color="#f5f6f8", zorder=0))
    for w in D["walls"][e]:
        cx, cy, hx, hy, yaw = w
        if abs(yaw) > 1:
            hx, hy = hy, hx
        ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, color="#3a3f47", zorder=1))
    for pl in D["poles"][e]:
        if pl[2] > 0:
            ax.add_patch(Circle(pl[:2], pl[2], color="k", zorder=3))


def fig_example(Ds, title, k, e, path, noisy=False):
    """One example: rows = presets; columns = range image, top view (hits on the map), 3D point cloud. Same scales."""
    ref = Ds[PRESETS[0]]
    o = ref["origin"][k, e]
    xlim = (o[0] - 0.4, o[0] + 4.4)
    fig = plt.figure(figsize=(20, 10.5))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.0, 2.3, 1.7], hspace=0.32, wspace=0.08)
    for j, p in enumerate(PRESETS):
        D = Ds[p]
        ax = fig.add_subplot(gs[j, 0])
        im = ax.imshow(range_image(D, k, e, noisy), cmap="turbo_r", vmin=0, vmax=6, extent=(14, -14, -7, 7),
                       aspect="equal", interpolation="nearest")
        ax.set_title(f"{LABEL[p]}: range image", fontsize=10)
        ax.set_xlabel("azimuth [deg]", fontsize=8)
        ax.set_ylabel("elevation [deg]", fontsize=8)
        ax.tick_params(labelsize=7)
        pts = points(D, k, e, noisy)
        hp = D["pole_id"][k, e] >= 0
        ok = np.isfinite(pts[:, 0]) & (pts[:, 2] > 0.005)
        big = len(pts) > 1000
        ax2 = fig.add_subplot(gs[j, 1])
        draw_map(ax2, D, e, xlim)
        ax2.scatter(pts[ok & ~hp, 0], pts[ok & ~hp, 1], s=1.5 if big else 16, color=COLOR[p], zorder=4)
        ax2.scatter(pts[hp, 0], pts[hp, 1], s=5 if big else 34, color=POLE_HIT, zorder=5, edgecolors="k" if not big else "none",
                    linewidths=0.4)
        yaw = ref["pose"][k, e, 2]
        for s_ in (-1, 1):
            a = yaw + s_ * math.radians(HFOV)
            ax2.plot([o[0], o[0] + 5 * math.cos(a)], [o[1], o[1] + 5 * math.sin(a)], ":", color="k", lw=0.8)
        ax2.add_patch(Circle(o[:2], float(ref["footprint_radius"]), fill=False, color="#2e9e5b", lw=1.4, zorder=6))
        ax2.set_xlim(*xlim)
        ax2.set_ylim(-0.85, 0.85)
        ax2.set_aspect("equal")
        ax2.set_xticks([])
        ax2.set_yticks([])
        nb = [int((D["pole_id"][k, e] == jj).sum()) for jj in range(4) if D["poles"][e, jj, 2] > 0]
        ax2.set_title(f"top view (wall / floor hits: sensor colour, pole hits: orange, floor-only returns omitted); "
                      f"beams per pole {nb}", fontsize=9)
        ax3 = fig.add_subplot(gs[j, 2], projection="3d")
        ax3.scatter(pts[ok & ~hp, 0], pts[ok & ~hp, 1], pts[ok & ~hp, 2], s=0.8 if big else 14, color=COLOR[p])
        ax3.scatter(pts[hp, 0], pts[hp, 1], pts[hp, 2], s=3 if big else 30, color=POLE_HIT)
        for pl in D["poles"][e]:
            if pl[2] > 0:
                ax3.plot([pl[0], pl[0]], [pl[1], pl[1]], [0, float(D["pole_height"])], color="k", lw=1.8)
        ax3.set_xlim(*xlim)
        ax3.set_ylim(-0.85, 0.85)
        ax3.set_zlim(0, 0.7)
        ax3.set_box_aspect((xlim[1] - xlim[0], 1.7, 0.7), zoom=1.25)
        ax3.view_init(elev=20, azim=-115)
        ax3.tick_params(labelsize=6)
        ax3.set_title("point cloud (black lines: poles)", fontsize=9)
    fig.colorbar(im, ax=fig.axes[0::3], fraction=0.02, pad=0.01, label="range [m]")
    fig.suptitle(title + ("   [noise on: sigma 1 cm]" if noisy else "   [noise off]"), fontsize=13, x=0.02, ha="left")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(__file__), "..", "tests", "sim", "results", "lidar3d_resolutions"))
    a = ap.parse_args()
    Ds = load(a.dir)
    od = os.path.join(a.dir, "compare")
    os.makedirs(od, exist_ok=True)
    ref = Ds[PRESETS[0]]
    rep = {"identical_inputs": {
        "pose_max_abs_diff": max(float(np.abs(Ds[p]["pose"] - ref["pose"]).max()) for p in PRESETS[1:]),
        "origin_max_abs_diff": max(float(np.abs(Ds[p]["origin"] - ref["origin"]).max()) for p in PRESETS[1:]),
        "layouts_equal": all(np.array_equal(Ds[p]["layout_ids"], ref["layout_ids"]) and np.array_equal(Ds[p]["poles"], ref["poles"])
                             for p in PRESETS[1:]),
        "valid_masks_equal": all(np.array_equal(Ds[p]["valid"], ref["valid"]) for p in PRESETS[1:])},
        "valid_poses": int(ref["valid"].sum()), "envs": int(ref["valid"].shape[1])}
    rows = pole_table(Ds)
    rep["poles"] = stats(rows)
    # by robot region: fraction of valid poses with any pole detected
    reg = {}
    P, N = ref["valid"].shape
    for k in range(P):
        for e in range(N):
            if ref["valid"][k, e]:
                g = region(ref, k, e)
                reg.setdefault(g, {p: [] for p in PRESETS})
                for p in PRESETS:
                    reg[g][p].append(bool((Ds[p]["pole_id"][k, e] >= 0).any()))
    rep["any_pole_detected_by_region"] = {g: {"poses": len(v[PRESETS[0]]), **{p: float(np.mean(v[p])) for p in PRESETS}}
                                          for g, v in reg.items()}
    # noise: pole-hit points' distance to the pole surface, clean vs noisy
    nz = {}
    for p in PRESETS:
        D = Ds[p]
        dd = []
        for r in rows[:4000]:
            k, e, j = r["pose"], r["env"], r["pole"]
            m = D["pole_id"][k, e] == j
            if m.any():
                for noisy in (False, True):
                    q = points(D, k, e, noisy)[m]
                    pl = D["poles"][e, j]
                    dd.append((noisy, np.abs(np.hypot(q[:, 0] - pl[0], q[:, 1] - pl[1]) - pl[2])))
        cl = np.concatenate([d for n_, d in dd if not n_]) if dd else np.zeros(0)
        no = np.concatenate([d for n_, d in dd if n_]) if dd else np.zeros(0)
        nz[p] = {"pole_points": int(cl.size), "clean_surface_err_p99_mm": 1e3 * float(np.quantile(cl, 0.99)) if cl.size else None,
                 "noisy_surface_err_p99_mm": 1e3 * float(np.quantile(no, 0.99)) if no.size else None}
    rep["noise"] = nz
    # examples (first matching pose on the systematic grid; nothing positioned for the sparse sensor)
    vis = [r for r in rows if r[PRESETS[0]] > 0]
    ex = []
    empty = next(((k, e) for k in range(P) for e in range(N) if ref["valid"][k, e] and region(ref, k, e) == "empty"
                  and not (ref["pole_id"][k, e] >= 0).any() and abs(ref["pose"][k, e, 2]) < 1e-3), None)
    if empty:
        ex.append((f"empty region, no pole in view (env {empty[1]}, {ref['layout_ids'][empty[1]]})", *empty))
    far = next((r for r in vis if 1.4 < r["dist"] < 2.2 and r["r4_dense_15x10"] > 0 and r["r4_sparse_5x10"] == 0
                and abs(r["bearing"]) < 8), None)
    if far:
        ex.append((f"pole at {far['dist']:.2f} m, bearing {far['bearing']:+.1f} deg: dense detects, sparse misses "
                   f"(env {far['env']}, {ref['layout_ids'][far['env']]})", far["pose"], far["env"]))
    near = next((r for r in vis if r["dist"] < 0.9 and r["r4_sparse_5x10"] > 0 and abs(r["bearing"]) < 10), None)
    if near:
        ex.append((f"pole at {near['dist']:.2f} m, bearing {near['bearing']:+.1f} deg: both detect "
                   f"(env {near['env']}, {ref['layout_ids'][near['env']]})", near["pose"], near["env"]))
    rep["examples"] = [{"title": t, "pose": int(k), "env": int(e)} for t, k, e in ex]
    fig_rays(Ds, os.path.join(od, "rays.png"))
    fig_detection(rep["poles"], rows, os.path.join(od, "detection.png"))
    for i, (t, k, e) in enumerate(ex):
        fig_example(Ds, t, k, e, os.path.join(od, f"example_{i + 1}.png"))
    if far:
        fig_example(Ds, ex[1][0], ex[1][1], ex[1][2], os.path.join(od, "example_2_noise.png"), noisy=True)
    json.dump(rep, open(os.path.join(od, "report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "poles"}, indent=1))
    print(json.dumps({k: v for k, v in rep["poles"].items() if k not in ("by_distance",)}, indent=1))


if __name__ == "__main__":
    main()
