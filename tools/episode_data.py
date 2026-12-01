"""Evaluation recording format: one folder per episode (layout of the reference simplified environment,
adaptive_sensor_policy AdaptiveFPS/evaluation/results.py), written by Navigation/evaluation/recorder.py and read by the
visualization tools. Pure Python (numpy, csv, json): no st_nav, Isaac Lab or PyTorch.

<eval dir> = <line>/eval/<ID>/<protocol>/<policy>/
    run_config.json        resolved evaluation and environment configuration
    episodes.csv           one row per episode (aggregate metrics)
    summary.json           evaluation summary
    world_geometry.json    static walls of the scene (fixed part; each episode has its own complete copy)
    episode_NNNN/          NNNN = episode index of episodes.csv (0-based), one folder per episode:
        metadata.json        episode, outcome, seeds, robot, actuator, LiDAR, sensing, obstacles, DR, file index
        world_geometry.json  every wall of THIS episode (fixed walls + randomized baffles), moving-obstacle paths
        trajectory.csv       row k = robot state after step k (row 0 = reset state)
        steps.csv            row k = step k (1..n): action, command, rewards, sensing, termination
        lidar.npz            2D (layout per_row): row k = scan of the observation after step k (row 0 = reset)
                             3D (layout per_scan, schema 1.1): one row per ACQUIRED scan + row_scan_index (see below)
        obstacles.npz        moving obstacles, row k = after step k (empty arrays in static scenes)
<line>/eval/<ID>/<protocol>/summary.csv   one row per evaluated policy (same episodes, directly comparable)

Conventions: env-local frame (m), yaw in rad CCW from +x, t_sim = simulated seconds since reset.

lidar.npz per-scan layout (3D sensors; `layout` = "per_scan"; files without `layout` are per_row):
    ranges, ranges_clean (S, R) float32   observed (noisy) / noise-free ranges of the S acquired scans (R rays)
    scan_step (S,), scan_t_sim (S,)       control-step row and time of each acquisition
    origin_xyz (S, 3), base_quat_wxyz (S, 4)   sensor origin (env-local) and base orientation at acquisition
    t_sim, fresh, row_scan_index (rows,)  per control-step row: scan acquired at this step / scan in the observation
    azimuth_deg, elevation_deg, ray_dirs_s (R, 3)   ray table in the sensor frame; ray_dirs_b (R, 3) in base_link
    grid_row, grid_col (R,), grid_shape (2,)        range-image cell of each ray (empty if the ray set is not a grid)
    mount_offset_xyz, mount_rpy_deg, range_max
    end point of ray r of scan i = origin_xyz[i] + range * R(base_quat_wxyz[i]) @ ray_dirs_b[r]
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "1.1"           # 1.1: optional per-scan LiDAR layout (3D); 1.0 files are read unchanged
TRAJECTORY_FIELDS = ["step", "t_sim", "x", "y", "yaw", "v_mps", "w_radps", "goal_distance_m", "clearance_m",
                     "distance_traveled_m"]
STEP_FIELDS = ["step", "t_sim", "action_v", "action_w", "cmd_v_mps", "cmd_w_radps", "act_v_mps", "act_w_radps",
               "reward", "r_progress", "r_proximity", "r_time", "r_goal", "r_collision", "r_timeout", "cumulative_reward",
               "scan_fresh", "beams_acquired", "min_lidar_m", "goal_distance_m", "clearance_m", "done", "outcome",
               "action_raw_v", "action_raw_w"]          # raw policy output before the [-1, 1] clip (blank if not recorded)
FILE_INDEX = {
    "metadata.json": "episode, outcome, seeds, robot, actuator, LiDAR, sensing, moving obstacles, DR flags",
    "world_geometry.json": "all walls of this episode (cx, cy, length, thickness, yaw) and moving-obstacle paths",
    "trajectory.csv": "row k = robot state after step k (row 0 = reset): pose, base_link velocity, goal distance, clearance",
    "steps.csv": "row k = step k: policy action in [-1, 1], command (m/s, rad/s), actuator output, reward terms, sensing, done, "
                 "raw (pre-clip) policy action",
    "lidar.npz": "2D: row k = scan of the observation after step k: ranges (observed, noisy; NaN where not observed), "
                 "ranges_clean, per-beam acquisition time/flag, sensor origin pose at acquisition. 3D (layout per_scan): acquired scans only + row_scan_index (see "
                 "lidar_scans_note)",
    "obstacles.npz": "moving obstacles: ids, radius, active, x/y per row (row k = after step k)",
}


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


def _clean(o):
    """JSON-safe copy: NaN / inf -> null (json.dump would write invalid NaN tokens)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(_clean(obj), f, indent=1, default=_jsonable)


def _write_table(path, fields, cols: dict, n: int):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for i in range(n):
            row = []
            for k in fields:
                v = cols[k][i] if k in cols else ""
                if isinstance(v, (float, np.floating)):
                    v = "" if not math.isfinite(float(v)) else repr(round(float(v), 6))
                elif isinstance(v, (bool, np.bool_)):
                    v = int(v)
                elif isinstance(v, np.integer):
                    v = int(v)
                row.append(v)
            w.writerow(row)


def episode_dir_name(index: int) -> str:
    return f"episode_{index:04d}"


def write_episode(ep_dir, meta: dict, geometry: dict, traj: dict, steps: dict, lidar: dict, obstacles: dict):
    """Write one episode folder. traj / steps: column name -> 1-D array (TRAJECTORY_FIELDS / STEP_FIELDS);
    lidar / obstacles: arrays stored as-is in the npz files."""
    ep_dir = Path(ep_dir)
    ep_dir.mkdir(parents=True, exist_ok=True)
    n_rows = len(traj["step"])
    meta = {"schema_version": SCHEMA_VERSION, **meta, "files": FILE_INDEX, "rows": {
        "trajectory": n_rows, "steps": len(steps["step"]),
        ("lidar_scans" if "layout" in lidar else "lidar"): int(np.asarray(lidar["ranges"]).shape[0]),
        "obstacles": int(np.asarray(obstacles["x"]).shape[0])}}
    write_json(ep_dir / "metadata.json", meta)
    write_json(ep_dir / "world_geometry.json", geometry)
    _write_table(ep_dir / "trajectory.csv", TRAJECTORY_FIELDS, traj, n_rows)
    _write_table(ep_dir / "steps.csv", STEP_FIELDS, steps, len(steps["step"]))
    np.savez_compressed(ep_dir / "lidar.npz", **{k: np.asarray(v) for k, v in lidar.items()})
    np.savez_compressed(ep_dir / "obstacles.npz", **{k: np.asarray(v) for k, v in obstacles.items()})


def update_protocol_summary(protocol_dir, row: dict):
    """<protocol>/summary.csv: one row per policy (replaces the policy's previous row)."""
    path = Path(protocol_dir) / "summary.csv"
    rows = []
    if path.exists():
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if r.get("policy") != row["policy"]]
    rows.append({k: v for k, v in row.items()})
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------------------------- reading
def _read_table(path) -> dict:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for k in (rows[0].keys() if rows else []):
        vals = [r[k] for r in rows]
        try:
            out[k] = np.array([float(v) if v != "" else np.nan for v in vals])
        except ValueError:
            out[k] = np.array(vals)
    return out


def load_episode(ep_dir) -> dict:
    """Everything needed to reconstruct one episode: meta, geometry, traj, steps, lidar, obstacles."""
    d = Path(ep_dir)
    lidar = dict(np.load(d / "lidar.npz"))
    obst = dict(np.load(d / "obstacles.npz"))
    return {"dir": d, "meta": json.load(open(d / "metadata.json")), "geometry": json.load(open(d / "world_geometry.json")),
            "traj": _read_table(d / "trajectory.csv"), "steps": _read_table(d / "steps.csv"), "lidar": lidar,
            "obstacles": obst}


def episode_dirs(eval_dir, episodes=None) -> list:
    d = Path(eval_dir)
    if episodes is None:
        return sorted(p for p in d.glob("episode_*") if p.is_dir())
    return [d / episode_dir_name(int(i)) for i in episodes]


def load_eval(eval_dir) -> dict:
    """Evaluation-level files: run_config, summary, episodes.csv rows (as dicts of strings), episode folders."""
    d = Path(eval_dir)
    with open(d / "episodes.csv") as f:
        rows = list(csv.DictReader(f))
    rc = d / "run_config.json"
    return {"dir": d, "run_config": json.load(open(rc)) if rc.exists() else {},
            "summary": json.load(open(d / "summary.json")), "episodes": rows, "episode_dirs": episode_dirs(d)}


# --------------------------------------------------------------------------------------------- geometry helpers
def wall_polygon(w: dict) -> np.ndarray:
    """(4, 2) corners of a wall {cx, cy, length, thickness, yaw}."""
    c, s = math.cos(w["yaw"]), math.sin(w["yaw"])
    hl, ht = w["length"] / 2, w["thickness"] / 2
    pts = [(-hl, -ht), (hl, -ht), (hl, ht), (-hl, ht)]
    return np.array([(w["cx"] + c * x - s * y, w["cy"] + s * x + c * y) for x, y in pts])


def lidar_points(ep: dict, row: int):
    """World (env-local) end points of the beams of lidar row `row`, from the sensor pose at acquisition.
    Returns (origin (2,), ends (B, 2), hit (B,) bool). Per-scan (3D) layout: the scan in the observation at control
    step `row`, projected top-down (x, y of the 3D end points; see lidar_scan for z)."""
    L = ep["lidar"]
    if is_per_scan(ep):
        sc = lidar_scan(ep, max(scan_index(ep, row), 0))
        return sc["origin"][:2], sc["points"][:, :2], sc["hit"]
    ranges = L["ranges"][row]
    if not np.isfinite(ranges).any():
        ranges = L["ranges_clean"][row]
    ox, oy, oyaw = L["origin_x"][row], L["origin_y"][row], L["origin_yaw"][row]
    ang = oyaw + L["beam_angle_rad"]
    ends = np.stack([ox + ranges * np.cos(ang), oy + ranges * np.sin(ang)], -1)
    return np.array([ox, oy]), ends, ranges < float(L["range_max"]) - 1e-6


# --------------------------------------------------------------------------------------------- 3D (per-scan) helpers
def is_per_scan(ep: dict) -> bool:
    return "layout" in ep["lidar"] and str(ep["lidar"]["layout"]) == "per_scan"


def quat_apply(q, v):
    """Rotate vectors v (..., 3) by unit quaternions q (..., 4) (w, x, y, z)."""
    q, v = np.asarray(q, dtype=np.float64), np.asarray(v, dtype=np.float64)
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def scan_index(ep: dict, row: int) -> int:
    """Per-scan layout: index of the scan in the observation at control-step row `row` (-1 before the first)."""
    return int(ep["lidar"]["row_scan_index"][row])


def lidar_scan(ep: dict, scan: int, clean: bool = False) -> dict:
    """Per-scan layout: 3D end points of scan `scan` (env-local frame).
    Returns {origin (3,), points (R, 3), ranges (R,), hit (R,) bool, t_sim, step}."""
    L = ep["lidar"]
    r = (L["ranges_clean"] if clean else L["ranges"])[scan].astype(np.float64)
    d_w = quat_apply(L["base_quat_wxyz"][scan][None], L["ray_dirs_b"])
    o = L["origin_xyz"][scan].astype(np.float64)
    return {"origin": o, "points": o + r[:, None] * d_w, "ranges": r, "hit": r < float(L["range_max"]) - 1e-6,
            "t_sim": float(L["scan_t_sim"][scan]), "step": int(L["scan_step"][scan])}


def range_image(ep: dict, scan: int, clean: bool = False) -> np.ndarray:
    """Per-scan layout: (rows, cols) range image of scan `scan` (row 0 = top, col 0 = left; NaN = no ray in the cell)."""
    L = ep["lidar"]
    shape = tuple(int(v) for v in L["grid_shape"])
    if len(shape) != 2:
        raise ValueError("this ray set has no grid (grid_shape empty)")
    img = np.full(shape, np.nan, dtype=np.float32)
    img[L["grid_row"], L["grid_col"]] = (L["ranges_clean"] if clean else L["ranges"])[scan]
    return img
