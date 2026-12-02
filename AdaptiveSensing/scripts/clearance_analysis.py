"""Ground-truth clearance analysis of recorded evaluations (no simulation; the evaluation folders are only read).

For every recorded control step of every episode, three surface-to-surface clearances of the robot footprint (circle of
radius footprint_radius_m at base_link, from metadata.json) are computed from the recorded poses and geometry:
    clearance_dynamic_m  nearest active moving obstacle (cylinder of the recorded radius; obstacles.npz, same rows as
                         trajectory.csv)
    clearance_wall_m     nearest wall (oriented box from the episode's world_geometry.json)
    clearance_all_m      min of the two (= the environment's footprint clearance; checked against the recorded
                         trajectory.csv clearance_m on every row)
They are independent of the LiDAR and of the sensing configuration. Moving obstacles are recorded, not reconstructed.

Per episode and signal (equal weight for every recorded row, reset row 0 to terminal row n included):
    <signal>_clearance_min_m   min_t d(t)
    <signal>_clearance_mean_m  mean_t d(t)  (d(t) is already the nearest object's clearance)
    <signal>_clearance_p05_m   5th percentile of d(t) (numpy linear interpolation)
Evaluation level (project convention): mean / population std of the episode metrics over the SUCCESSFUL episodes only,
every episode with equal weight. Cumulative distributions: per successful episode the fraction of its recorded steps
with d <= x, averaged over episodes (equal weight per episode).

    python AdaptiveSensing/scripts/clearance_analysis.py --eval-dir <eval dir> [--eval-dir <eval dir> ...] \
        [--labels A B ...] [--out-dir <dir>] [--ecdf-step 0.001] [--formats png pdf]

Outputs (out dir, default AdaptiveSensing/analysis/clearance/<labels joined by _vs_>/):
    timesteps.csv.gz   every recorded row of every episode (failures included)
    episodes.csv       episode metrics of every episode (failures included; success column)
    summary.csv        mean / std over successful episodes, per label, signal and statistic
    ecdf_<signal>.csv  clearance grid and the episode-averaged cumulative distribution of each label
    figures/boxplot_<signal>.{png,pdf}, figures/ecdf_<signal>.{png,pdf}
    metadata.json      inputs, geometry, conventions, validation
"""
import argparse
import csv
import datetime
import json
import math
import os
import re
import subprocess

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SIGNALS = ("dynamic", "wall", "all")
STATS = ("min", "p05", "mean")
SIGNAL_TITLES = {"dynamic": "Moving-obstacle clearance", "wall": "Wall clearance", "all": "Overall clearance"}
STAT_TITLES = {"min": "Minimum", "p05": "5th percentile", "mean": "Mean (nearest object)"}
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")   # fixed categorical order
CLEARANCE_TOL_M = 1e-5


# ---------------------------------------------------------------------------------------------------- geometry
def wall_distances(p, walls):
    """(N, W) distances from points p (N, 2) to oriented boxes (dicts cx, cy, length, thickness, yaw); 0 inside a box."""
    out = np.empty((p.shape[0], len(walls)))
    for i, w in enumerate(walls):
        c, s = math.cos(w["yaw"]), math.sin(w["yaw"])
        ox, oy = p[:, 0] - w["cx"], p[:, 1] - w["cy"]
        lx, ly = c * ox + s * oy, -s * ox + c * oy
        ex = np.clip(np.abs(lx) - w["length"] / 2.0, 0.0, None)
        ey = np.clip(np.abs(ly) - w["thickness"] / 2.0, 0.0, None)
        out[:, i] = np.hypot(ex, ey)
    return out


def obstacle_distances(p, centres, radii, active):
    """(N, K) distances from points p (N, 2) to circle surfaces (centres (N, K, 2), radii (K,)); negative inside;
    inf for inactive obstacles."""
    d = np.linalg.norm(p[:, None, :] - centres, axis=-1) - np.asarray(radii, float)[None, :]
    return np.where(np.asarray(active, bool)[None, :], d, np.inf)


def episode_stats(d):
    """min / p05 / mean of one episode's clearance series (equal weight per recorded row); NaN if undefined."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {k: math.nan for k in STATS}
    return {"min": float(d.min()), "p05": float(np.percentile(d, 5)), "mean": float(d.mean())}


def mean_ecdf(series, grid):
    """Average over episodes of each episode's fraction of recorded rows with d <= x, at every x of grid."""
    acc = np.zeros(len(grid))
    for d in series:
        d = np.sort(np.asarray(d, float))
        acc += np.searchsorted(d, grid, side="right") / d.size
    return acc / len(series)


# ---------------------------------------------------------------------------------------------------- loading
def rel(p):
    return os.path.relpath(os.path.abspath(p), ROOT)


def default_label(eval_dir, rows):
    m = re.search(r"(TMP\d+|STS\d+|NAV\d+)", os.path.abspath(eval_dir))
    exp = m.group(1) if m else os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(eval_dir))))
    r = rows[0]
    if r.get("policy_type") == "adaptive":
        return f"{exp} fc{float(r['frame_cost']):g}"
    hz = [r[c] for c in r if c.startswith("hz_")]
    return f"{exp} {'-'.join(hz)} Hz" if hz else f"{exp} {r.get('fixed_fps', '')} Hz"


def read_csv_columns(path):
    data = np.genfromtxt(path, delimiter=",", names=True)
    return {k: np.atleast_1d(data[k]) for k in data.dtype.names}


def analyse_episode(ep_dir, tol):
    """Per-row clearances of one recorded episode, checked against the recorded combined clearance."""
    meta = json.load(open(os.path.join(ep_dir, "metadata.json")))
    geom = json.load(open(os.path.join(ep_dir, "world_geometry.json")))
    tr = read_csv_columns(os.path.join(ep_dir, "trajectory.csv"))
    ob = np.load(os.path.join(ep_dir, "obstacles.npz"))
    r_fp = float(meta["robot"]["footprint_radius_m"])
    n = len(tr["t_sim"])
    if len(ob["t_sim"]) != n or np.abs(ob["t_sim"] - tr["t_sim"]).max() > 1e-6:
        raise SystemExit(f"{ep_dir}: obstacles.npz rows do not match trajectory.csv rows")
    if n != int(meta["n_steps"]) + 1:
        raise SystemExit(f"{ep_dir}: {n} trajectory rows for {meta['n_steps']} steps")
    p = np.stack([tr["x"], tr["y"]], 1).astype(float)
    dw = wall_distances(p, geom["walls"]) - r_fp
    do = obstacle_distances(p, np.stack([ob["x"], ob["y"]], -1).astype(float), ob["radius"], ob["active"]) - r_fp
    wall_names = [w["name"] for w in geom["walls"]]
    ob_ids = [str(i) for i in ob["ids"]]
    c_wall, c_dyn = dw.min(1), do.min(1) if do.shape[1] else np.full(n, np.inf)
    c_all = np.minimum(c_wall, c_dyn)
    err = float(np.abs(c_all - tr["clearance_m"]).max())
    if err > tol:
        raise SystemExit(f"{ep_dir}: recomputed clearance differs from the recorded clearance_m by {err:.3g} m")
    nearest_wall = np.array(wall_names)[dw.argmin(1)]
    nearest_dyn = np.array(ob_ids)[do.argmin(1)] if do.shape[1] else np.full(n, "")
    nearest_all = np.where(c_dyn < c_wall, nearest_dyn, nearest_wall)
    cols = {"step": np.arange(n), "t_sim": tr["t_sim"], "x": tr["x"], "y": tr["y"], "yaw": tr["yaw"],
            "clearance_dynamic_m": np.where(np.isfinite(c_dyn), c_dyn, np.nan), "clearance_wall_m": c_wall,
            "clearance_all_m": c_all, "nearest_dynamic": nearest_dyn, "nearest_wall": nearest_wall,
            "nearest_all": nearest_all, "recorded_clearance_m": tr["clearance_m"]}
    for j, oid in enumerate(ob_ids):
        cols[f"clearance_{oid}_m"] = np.where(np.isfinite(do[:, j]), do[:, j], np.nan)
    info = {"footprint_radius_m": r_fp, "max_abs_err_vs_recorded_m": err, "n_rows": n,
            "dt": np.diff(tr["t_sim"]), "n_active_obstacles": int(np.sum(ob["active"])),
            "obstacle_radius_m": [float(r) for r in ob["radius"]], "n_walls": len(wall_names),
            "n_negative": {s: int(np.sum(cols[f"clearance_{s}_m"] < 0)) for s in SIGNALS}}
    return cols, info


def analyse_eval(eval_dir, label, tol):
    rows = list(csv.DictReader(open(os.path.join(eval_dir, "episodes.csv"))))
    missing = [r["episode"] for r in rows
               if not os.path.isfile(os.path.join(eval_dir, f"episode_{int(r['episode']):04d}", "trajectory.csv"))]
    if missing:
        raise SystemExit(f"{eval_dir}: no per-episode recordings for {len(missing)} of {len(rows)} episodes (e.g. "
                         f"episode_{int(missing[0]):04d}); evaluate with --record to analyse it")
    label = label or default_label(eval_dir, rows)
    steps, episodes, infos = [], [], []
    for r in rows:
        ep = int(r["episode"])
        cols, info = analyse_episode(os.path.join(eval_dir, f"episode_{ep:04d}"), tol)
        if info["n_rows"] != int(r["n_steps"]) + 1:
            raise SystemExit(f"{eval_dir} episode {ep}: recording and episodes.csv disagree on the length")
        success = str(r["success"]) == "True"
        steps.append({"label": label, "episode": ep, "success": success, **cols})
        e = {"label": label, "episode": ep, "seed": r["seed"], "outcome": r["outcome"],
             "collision_type": r.get("collision_type", ""), "success": success, "n_steps": int(r["n_steps"]),
             "n_rows": info["n_rows"], "duration_s": float(cols["t_sim"][-1] - cols["t_sim"][0])}
        for s in SIGNALS:
            for k, v in episode_stats(cols[f"clearance_{s}_m"]).items():
                e[f"{s}_clearance_{k}_m"] = v
        episodes.append(e)
        infos.append(info)
    return label, steps, episodes, infos, diagnostic_check(eval_dir, steps)


def diagnostic_check(eval_dir, steps):
    """Reproduce the evaluator's min_clearance_m_mean_min (summary.json) where it exists: per-episode min of the
    combined clearance over rows 1..n (reset row excluded), rounded to 4 decimals, [mean, min] over ALL episodes."""
    sj = os.path.join(eval_dir, "summary.json")
    stored = json.load(open(sj)).get("min_clearance_m_mean_min") if os.path.exists(sj) else None
    per_ep = [round(float(np.min(s["recorded_clearance_m"][1:])), 4) for s in steps]
    recomputed = [float(np.mean(per_ep)), float(np.min(per_ep))]
    out = {"definition": "per-episode min of the combined clearance over rows 1..n (reset row excluded), rounded to "
                         "4 decimals; [mean, min] over all episodes (successes and failures)",
           "stored": stored, "recomputed_from_recorded_clearance": recomputed,
           "recomputed_from_clearance_all": [float(np.mean([np.min(s["clearance_all_m"][1:]) for s in steps])),
                                             float(np.min([np.min(s["clearance_all_m"][1:]) for s in steps]))]}
    if stored is not None:
        out["max_abs_diff"] = float(max(abs(a - b) for a, b in zip(stored, recomputed)))
    return out


# ---------------------------------------------------------------------------------------------------- outputs
def summarize(episodes, labels):
    out = []
    for lab in labels:
        succ = [e for e in episodes if e["label"] == lab and e["success"]]
        n_all = sum(e["label"] == lab for e in episodes)
        for s in SIGNALS:
            for k in STATS:
                v = np.array([e[f"{s}_clearance_{k}_m"] for e in succ], float)
                v = v[np.isfinite(v)]
                out.append({"label": lab, "signal": s, "statistic": k, "metric": f"{s}_clearance_{k}_m",
                            "n_episodes": n_all, "n_success": len(succ), "n_used": int(v.size),
                            "mean_m": float(v.mean()) if v.size else math.nan,
                            "std_m": float(v.std(ddof=0)) if v.size else math.nan})
    return out


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def write_timesteps(path, steps):
    import gzip
    extra = sorted({k for s in steps for k in s if re.fullmatch(r"clearance_.+_m", k)} - {f"clearance_{s}_m" for s in SIGNALS})
    fields = ["label", "episode", "success", "step", "t_sim", "x", "y", "yaw", "clearance_dynamic_m", "clearance_wall_m",
              "clearance_all_m", *extra, "nearest_dynamic", "nearest_wall", "nearest_all", "recorded_clearance_m"]
    with gzip.open(path, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for s in steps:
            n = len(s["step"])
            for i in range(n):
                w.writerow([s[f][i] if isinstance(s.get(f), np.ndarray) else s.get(f, "") for f in fields])


def ecdf_tables(steps, labels, step_m):
    tables = {}
    for sig in SIGNALS:
        per_label = {lab: [s[f"clearance_{sig}_m"][np.isfinite(s[f"clearance_{sig}_m"])] for s in steps
                           if s["label"] == lab and s["success"]] for lab in labels}
        vals = np.concatenate([d for v in per_label.values() for d in v])
        lo = math.floor(vals.min() / step_m) * step_m
        hi = math.ceil(vals.max() / step_m) * step_m
        grid = np.round(np.arange(lo, hi + step_m / 2, step_m), 9)
        tables[sig] = (grid, {lab: mean_ecdf(v, grid) for lab, v in per_label.items()},
                       {lab: len(v) for lab, v in per_label.items()})
    return tables


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#6b6b6b", "axes.linewidth": 0.8,
                         "xtick.color": "#4a4a4a", "ytick.color": "#4a4a4a", "axes.labelcolor": "#222222",
                         "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "savefig.dpi": 300,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    return plt


def save(fig, base, formats):
    for f in formats:
        fig.savefig(f"{base}.{f}", bbox_inches="tight")


def plot_boxplots(plt, episodes, labels, out_dir, formats):
    from matplotlib.patches import Patch
    k = len(labels)
    width = 0.8 / k
    for sig in SIGNALS:
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for i, lab in enumerate(labels):
            succ = [e for e in episodes if e["label"] == lab and e["success"]]
            data = [np.array([e[f"{sig}_clearance_{st}_m"] for e in succ], float) for st in STATS]
            data = [d[np.isfinite(d)] for d in data]
            pos = np.arange(len(STATS)) + (i - (k - 1) / 2) * width
            c = COLORS[i % len(COLORS)]
            ax.boxplot(data, positions=pos, widths=width * 0.8, patch_artist=True, showfliers=True,
                       boxprops=dict(facecolor=c + "55", edgecolor=c, linewidth=1.2),
                       medianprops=dict(color=c, linewidth=2.0), whiskerprops=dict(color=c, linewidth=1.0),
                       capprops=dict(color=c, linewidth=1.0),
                       flierprops=dict(marker="o", markersize=3.5, markerfacecolor="none", markeredgecolor=c,
                                       markeredgewidth=0.8))
        ax.set_xticks(np.arange(len(STATS)), [STAT_TITLES[s] for s in STATS])
        ax.set_xlim(-0.6, len(STATS) - 0.4)
        ax.set_ylabel("Clearance (m)")
        ax.set_title(f"{SIGNAL_TITLES[sig]} per successful episode")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        n = {lab: sum(e["label"] == lab and e["success"] for e in episodes) for lab in labels}
        ax.legend(handles=[Patch(facecolor=COLORS[i % len(COLORS)] + "55", edgecolor=COLORS[i % len(COLORS)],
                                 label=f"{lab} (n = {n[lab]})") for i, lab in enumerate(labels)],
                  frameon=False, loc="best")
        save(fig, os.path.join(out_dir, f"boxplot_{sig}"), formats)
        plt.close(fig)


def plot_ecdfs(plt, tables, labels, out_dir, formats, xmax):
    for sig in SIGNALS:
        grid, curves, n = tables[sig]
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        for i, lab in enumerate(labels):
            ax.step(grid, 100.0 * curves[lab], where="post", color=COLORS[i % len(COLORS)], linewidth=2.0,
                    label=f"{lab} (n = {n[lab]})")
        ax.set_xlabel("Instantaneous clearance (m)")
        ax.set_ylabel("Episode time at or below clearance (%)")
        ax.set_title(f"{SIGNAL_TITLES[sig]}: cumulative distribution")
        ax.set_ylim(0, 100)
        ax.set_xlim(grid[0], xmax if xmax else grid[-1])
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="lower right")
        save(fig, os.path.join(out_dir, f"ecdf_{sig}"), formats)
        plt.close(fig)


def git_commit():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                                              # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eval-dir", action="append", required=True, help="evaluation folder (repeatable)")
    ap.add_argument("--labels", nargs="*", default=None, help="one label per --eval-dir (default from the folder)")
    ap.add_argument("--out-dir", default=None, help="default AdaptiveSensing/analysis/clearance/<labels>")
    ap.add_argument("--ecdf-step", type=float, default=0.001, help="clearance grid of the distributions (m)")
    ap.add_argument("--ecdf-xmax", type=float, default=None, help="upper x limit of the distribution plots (m)")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    ap.add_argument("--clearance-tol", type=float, default=CLEARANCE_TOL_M,
                    help="maximum allowed difference to the recorded clearance_m (m)")
    a = ap.parse_args(argv)
    if a.labels and len(a.labels) != len(a.eval_dir):
        ap.error("give one label per --eval-dir")
    eval_dirs = [os.path.abspath(d) for d in a.eval_dir]

    results = [analyse_eval(d, a.labels[i] if a.labels else None, a.clearance_tol) for i, d in enumerate(eval_dirs)]
    labels = [r[0] for r in results]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"labels must be unique: {labels}")
    out_dir = os.path.abspath(a.out_dir or os.path.join(
        ROOT, "AdaptiveSensing", "analysis", "clearance", "_vs_".join(re.sub(r"[^A-Za-z0-9.+-]+", "-", l) for l in labels)))
    for d in eval_dirs:
        if os.path.commonpath([out_dir, d]) == d:
            raise SystemExit("the output folder must not be inside an evaluation folder")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    steps = [s for r in results for s in r[1]]
    episodes = [e for r in results for e in r[2]]
    infos = {r[0]: r[3] for r in results}

    write_timesteps(os.path.join(out_dir, "timesteps.csv.gz"), steps)
    write_csv(os.path.join(out_dir, "episodes.csv"), episodes)
    summary = summarize(episodes, labels)
    write_csv(os.path.join(out_dir, "summary.csv"), summary)
    tables = ecdf_tables(steps, labels, a.ecdf_step)
    for sig, (grid, curves, n) in tables.items():
        write_csv(os.path.join(out_dir, f"ecdf_{sig}.csv"),
                  [{"clearance_m": float(x), **{f"{lab}_fraction_at_or_below": float(curves[lab][i]) for lab in labels}}
                   for i, x in enumerate(grid)])
    plt = setup_matplotlib()
    plot_boxplots(plt, episodes, labels, fig_dir, a.formats)
    plot_ecdfs(plt, tables, labels, fig_dir, a.formats, a.ecdf_xmax)

    dts = np.concatenate([i["dt"] for v in infos.values() for i in v])
    meta = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
        "command": "python " + rel(__file__) + " " + " ".join(f"--eval-dir {rel(d)}" for d in eval_dirs)
                   + (" --labels " + " ".join(labels) if a.labels else ""),
        "evaluations": [{"label": r[0], "eval_dir": rel(d), "n_episodes": len(r[2]),
                         "n_success": sum(e["success"] for e in r[2])} for r, d in zip(results, eval_dirs)],
        "geometry": {
            "robot_footprint": "circle at base_link, radius footprint_radius_m from each episode's metadata.json "
                               f"(values found: {sorted({i['footprint_radius_m'] for v in infos.values() for i in v})})",
            "walls": "oriented boxes (cx, cy, length, thickness, yaw) from each episode's world_geometry.json; distance "
                     "point-to-box, 0 inside a box",
            "moving_obstacles": "cylinders, centres per row from obstacles.npz (recorded, not reconstructed), radius "
                                f"from obstacles.npz (values found: {sorted({r for v in infos.values() for i in v for r in i['obstacle_radius_m']})}); "
                                "inactive obstacles ignored; orientation irrelevant (rotationally symmetric)",
            "clearance": "surface to surface: distance from the footprint centre to the object surface minus the "
                         "footprint radius; 2D (walls and obstacles are taller than the robot)"},
        "temporal_resolution": {
            "rows": "every recorded control step: trajectory.csv / obstacles.npz row k = state after step k, row 0 = "
                    "reset, row n = terminal state",
            "dt_s_min_max": [float(dts.min()), float(dts.max())],
            "note": "physics runs at 0.01 s but the robot pose is recorded only at control steps; no interpolation"},
        "conventions": {
            "rows_used": "all recorded rows 0..n of each episode, equal weight",
            "min": "min over rows", "mean": "mean over rows of the nearest object's clearance",
            "p05": "numpy.percentile(d, 5), linear interpolation",
            "aggregation": "mean and population std (ddof 0) over the successful episodes of each evaluation, equal "
                           "weight per episode; failures kept in timesteps.csv.gz and episodes.csv only",
            "ecdf": "per successful episode the fraction of its rows with d <= x, then the mean over episodes; grid "
                    f"step {a.ecdf_step} m",
            "dynamic_clearance_without_active_obstacle": "NaN (not used in the statistics)"},
        "validation": {
            "clearance_all_vs_recorded_clearance_m_max_abs_m": {lab: max(i["max_abs_err_vs_recorded_m"] for i in v)
                                                                for lab, v in infos.items()},
            "tolerance_m": a.clearance_tol,
            "rows_with_negative_clearance": {lab: {s: sum(i["n_negative"][s] for i in v) for s in SIGNALS}
                                             for lab, v in infos.items()},
            "min_clearance_m_mean_min": {r[0]: r[4] for r in results}},
        "outputs": {"timesteps.csv.gz": "per-row clearances of every episode",
                    "episodes.csv": "per-episode metrics of every episode (success column)",
                    "summary.csv": "mean / std over successful episodes",
                    "ecdf_<signal>.csv": "episode-averaged cumulative distributions",
                    "figures/": "boxplot_<signal>, ecdf_<signal> (" + ", ".join(a.formats) + ")"},
    }
    json.dump(meta, open(os.path.join(out_dir, "metadata.json"), "w"), indent=1)

    print(f"output: {rel(out_dir)}")
    print(f"{'label':16s} {'metric':30s} {'n':>4s} {'mean (m)':>10s} {'std (m)':>9s}")
    for r in summary:
        print(f"{r['label']:16s} {r['metric']:30s} {r['n_used']:4d} {r['mean_m']:10.4f} {r['std_m']:9.4f}")
    v = meta["validation"]
    print("max |clearance_all - recorded clearance_m| (m):", v["clearance_all_vs_recorded_clearance_m_max_abs_m"])
    for lab, c in v["min_clearance_m_mean_min"].items():
        print(f"{lab}: min_clearance_m_mean_min stored {c['stored']} recomputed {c['recomputed_from_recorded_clearance']}")


if __name__ == "__main__":
    main()
