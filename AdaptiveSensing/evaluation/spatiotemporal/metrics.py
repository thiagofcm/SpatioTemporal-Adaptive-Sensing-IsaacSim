"""Evaluation tables of the spatiotemporal evaluations: fixed sections (STS01) and the learned policy (STS02).

STS02 (scripts/spatiotemporal/evaluate_adaptive.py): the clean reference schema (EPISODE_FIELDS below: 24 columns,
order and decimals, as the temporal tables) with
    policy_type          adaptive (fixed_sections for the --force_sections validation, then as STS01 below)
    mean_fps             ray-weighted sum_s w_s mean_fps_s, mean_fps_s = mean over the control steps of section s's
                         rate in force (reference mean_fps, per section)
    episode_frame_count  full-scan equivalents (as STS01)
followed only by two ordered section tuples (left, center, right), e.g. "(1.7, 3.2, 1.1)":
    section_mean_fps     (mean_fps_L, mean_fps_C, mean_fps_R)
    section_frame_count  acquisitions per section incl. the reset scan (FSE = sum_s w_s n_s)
Every other sensing diagnostic is in the run's summary.json. summary.csv: summarize_reference + the two tuples (means
over the successful episodes, as every performance metric).

STS01 (evaluate_fixed_sections.py):

episodes.csv = the reference schema (EPISODE_FIELDS, same columns, order and decimals), with
    policy_type          fixed_sections
    fixed_fps            the common rate when every section has the same rate (synchronized), else empty
    mean_fps             ray-weighted rate sum_s w_s f_s
    episode_frame_count  full-scan equivalents FSE = rays acquired (reset scan incl.) / total rays (6 decimals; an
                         integer when synchronized, then identical to the temporal frame count)
    adaptive_return      nav_return - frame_cost * (FSE - 1) - budget_penalty * [FSE > budget]
followed by section columns (per section s, left to right):
    hz_<s>, acq_<s> (acquisitions incl. the reset scan), mean_interval_s_<s>, mean_obs_age_s_<s>, max_obs_age_s_<s>,
    accepted_scans (native scans accepted by >= 1 section), native_scans, mean_obs_age_s (ray-weighted),
    max_obs_age_s (max over sections), start_pose_index, ob<j>_speed_mps, ob<j>_path_y_m.
The terminal pose and collision type are computed from the recorder's in-memory terminal state with exactly the inputs
the temporal metrics.collision_type reads from a recording (trajectory.csv values rounded to 6 decimals, the episode's walls,
obstacle circles), so no per-episode files are needed.

summarize_reference: aggregation convention (project convention since 2026-12-02): every navigation and sensing
performance metric (mean_fps, mean / std FSE, returns, n_steps, final goal distance, distance travelled, STS01 per-section
acquisitions and observation ages, STS02 section tuples) over the SUCCESSFUL episodes only (NaN without successes);
success_rate, n_episodes and the outcome counts over all episodes. (Before 2026-12-02 only mean_fps, FSE and the
section tuples were over successes; earlier tables are kept in legacy_v2/.)
summary.csv (protocol folder, one row per configuration) = summarize_reference + section columns; updated under a file
lock (several evaluations may finish at the same time). Torch / NumPy only (no Isaac Sim).
"""
from __future__ import annotations

import csv
import fcntl
import os

import numpy as np
import torch

# reference schema (adaptive_sensor_policy@dc5b53f eval_adaptive_fps.py EPISODE_FIELDS / SUMMARY_FIELDS / summarize),
# the same definitions as the temporal tables (AdaptiveSensing/evaluation/temporal/metrics.py), kept here independently
EPISODE_FIELDS = ["episode", "seed", "policy_type", "fixed_fps", "mean_fps", "success", "outcome", "collision_type",
                  "n_steps", "adaptive_return", "nav_return", "episode_frame_count", "final_goal_distance_m",
                  "distance_traveled_m", "final_x", "final_y", "final_theta", "start_x", "start_y", "start_theta",
                  "goal_x", "goal_y", "frame_cost", "budget"]
SUMMARY_FIELDS = ["run_name", "mean_fps", "n_episodes", "success_rate", "mean_adaptive_return", "std_adaptive_return",
                  "mean_nav_return", "std_nav_return", "mean_n_steps", "std_n_steps", "mean_final_goal_distance_m",
                  "mean_distance_traveled_m", "std_distance_traveled_m", "mean_frame_count", "std_frame_count",
                  "n_success", "n_collision", "n_timeout", "policy_type", "frame_cost", "budget"]
# env outcome names (st_nav.tasks.nav2d.corridor_env.OUTCOME_NAMES) -> reference outcomes
OUTCOME_MAP = {"goal": "success", "physical_collision": "collision", "safety_violation": "collision",
               "timeout": "timeout"}
# fixed decimals of the written values (identical whether a row comes from a live evaluation or from recordings)
DECIMALS = {"mean_fps": 6, "adaptive_return": 3, "nav_return": 3, "final_goal_distance_m": 4,
            "distance_traveled_m": 3, "final_x": 6, "final_y": 6, "final_theta": 6, "start_x": 6, "start_y": 6,
            "start_theta": 5, "goal_x": 6, "goal_y": 6}



def summarize_reference(rows, run_name):
    """Summary row (SUMMARY_FIELDS). Every performance metric over the successful episodes only (population std, NaN
    without successes), success rate and outcome counts over all episodes (= temporal metrics.summarize)."""
    succ = [r for r in rows if str(r["success"]) == "True"]
    col = lambda k: np.array([float(r[k]) for r in succ]) if succ else np.array([np.nan])  # noqa: E731
    ret, nav, steps, dist = col("adaptive_return"), col("nav_return"), col("n_steps"), col("distance_traveled_m")
    frames, fps = col("episode_frame_count"), col("mean_fps")
    outcomes = [r["outcome"] for r in rows]
    return {"run_name": run_name, "mean_fps": float(fps.mean()), "n_episodes": len(rows),
            "success_rate": float(np.mean([str(r["success"]) == "True" for r in rows])),
            "mean_adaptive_return": float(ret.mean()), "std_adaptive_return": float(ret.std()),
            "mean_nav_return": float(nav.mean()), "std_nav_return": float(nav.std()),
            "mean_n_steps": float(steps.mean()), "std_n_steps": float(steps.std()),
            "mean_final_goal_distance_m": float(col("final_goal_distance_m").mean()),
            "mean_distance_traveled_m": float(dist.mean()), "std_distance_traveled_m": float(dist.std()),
            "mean_frame_count": float(frames.mean()), "std_frame_count": float(frames.std()),
            "n_success": outcomes.count("success"), "n_collision": outcomes.count("collision"),
            "n_timeout": outcomes.count("timeout"), "policy_type": rows[0]["policy_type"],
            "frame_cost": rows[0]["frame_cost"], "budget": rows[0]["budget"]}



def episode_fields(names, n_obstacles):
    sec = [f"{k}_{s}" for k in ("hz", "acq", "mean_interval_s", "mean_obs_age_s", "max_obs_age_s") for s in names]
    obs = [f"ob{j + 1}_{k}" for j in range(n_obstacles) for k in ("speed_mps", "path_y_m")]
    return EPISODE_FIELDS + sec + ["accepted_scans", "native_scans", "mean_obs_age_s", "max_obs_age_s",
                                     "start_pose_index"] + obs


def summary_fields(names):
    return SUMMARY_FIELDS + [f"hz_{s}" for s in names] + [f"mean_acq_{s}" for s in names] + [
        "mean_fse_success", "mean_obs_age_s", "max_obs_age_s", "config"]


def collision_type_mem(x, y, walls: list, ob_xy=None, ob_active=None, ob_radius=None):
    """= the temporal metrics.collision_type on the values a recording would hold. x, y: terminal position (already rounded to 6
    decimals as in trajectory.csv); walls: episode_geometry()["walls"]; ob_xy (K, 2) float32 terminal obstacle centres,
    ob_active (K,), ob_radius (scalar). Returns (kind, clearance + footprint radius)."""
    from st_nav.geometry.analytic2d import circle_clearance, wall_clearance

    p = torch.tensor([[float(x), float(y)]], dtype=torch.float32)
    wt = torch.tensor([[w["cx"], w["cy"], w["length"] / 2.0, w["thickness"] / 2.0, w["yaw"]] for w in walls],
                      dtype=torch.float32)
    d_wall = float(wall_clearance(p, wt)[0])
    d_obs = float("inf")
    if ob_xy is not None and len(ob_xy):
        r = np.where(np.asarray(ob_active).astype(bool), ob_radius, 0.0)
        circles = torch.tensor(np.stack([ob_xy[:, 0], ob_xy[:, 1], r], -1)[None], dtype=torch.float32)
        d_obs = float(circle_clearance(p, circles)[0])
    return ("obstacle" if d_obs < d_wall else "wall"), min(d_wall, d_obs)


SECTION_TUPLE_FIELDS = ["section_mean_fps", "section_frame_count"]
ADAPTIVE_EPISODE_FIELDS = EPISODE_FIELDS + SECTION_TUPLE_FIELDS
ADAPTIVE_SUMMARY_FIELDS = SUMMARY_FIELDS + ["section_mean_fps", "section_mean_frame_count"]


def section_tuple(values, decimals=4) -> str:
    """Ordered section tuple (left, center, right) as written in the tables, e.g. "(4.0, 1.0, 0.2)"."""
    return "(" + ", ".join(repr(int(v)) if isinstance(v, (int, np.integer)) else repr(round(float(v), decimals))
                           for v in values) + ")"


def episode_row(*, episode, seed, hz, fse, env_outcome, n_steps, nav_return, final_goal_distance_m,
                distance_traveled_m, final_pose, collision_kind, start, goal, frame_cost, budget, budget_penalty,
                weights, extra: dict, policy_type="fixed_sections", mean_fps=None):
    """One episodes.csv row. Fixed sections (STS01): hz = the section rates (fixed_fps / mean_fps from them).
    Adaptive (STS02): policy_type "adaptive", hz = None, mean_fps = the ray-weighted mean rate in force."""
    outcome = OUTCOME_MAP[env_outcome]
    same = hz is not None and len(set(hz)) == 1
    fse_v = int(round(fse)) if abs(fse - round(fse)) < 1e-12 else round(float(fse), 6)
    if mean_fps is None:
        mean_fps = float(hz[0]) if same else float(sum(w * h for w, h in zip(weights, hz)))
    row = {"episode": int(episode), "seed": int(seed), "policy_type": policy_type,
           "fixed_fps": float(hz[0]) if same else "", "mean_fps": float(mean_fps),
           "success": outcome == "success", "outcome": outcome,
           "collision_type": collision_kind if outcome == "collision" else "", "n_steps": int(n_steps),
           "adaptive_return": float(nav_return) - float(frame_cost) * (fse - 1.0)
           - (float(budget_penalty) if fse > budget else 0.0),
           "nav_return": float(nav_return), "episode_frame_count": fse_v,
           "final_goal_distance_m": float(final_goal_distance_m), "distance_traveled_m": float(distance_traveled_m),
           "final_x": float(final_pose[0]), "final_y": float(final_pose[1]), "final_theta": float(final_pose[2]),
           "start_x": float(start[0]), "start_y": float(start[1]), "start_theta": float(start[2]),
           "goal_x": float(goal[0]), "goal_y": float(goal[1]), "frame_cost": float(frame_cost), "budget": budget}
    for k, d in DECIMALS.items():
        if row[k] != "":
            row[k] = round(row[k], d)
    row.update(extra)
    return row


def write_episodes(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def summarize_adaptive(rows, run_name):
    """summarize_reference + the means of the two section tuples over the successful episodes (STS02)."""
    import ast

    s = summarize_reference(rows, run_name)
    succ = [r for r in rows if str(r["success"]) == "True"]
    tup = lambda x: ast.literal_eval(x) if isinstance(x, str) else x  # noqa: E731
    for k_row, k_sum in zip(SECTION_TUPLE_FIELDS, ADAPTIVE_SUMMARY_FIELDS[-2:]):
        n_sec = len(tup(rows[0][k_row]))
        v = np.array([tup(r[k_row]) for r in succ], dtype=float) if succ else np.full((1, n_sec), np.nan)
        s[k_sum] = section_tuple(v.mean(0))
    return s


def summarize(rows, run_name, names, hz, config):
    """STS01 summary row: summarize_reference + the configured section rates, and the per-section acquisitions and
    observation ages over the successful episodes (max_obs_age_s: maximum over the successful episodes; NaN without
    successes). mean_fse_success (= mean_frame_count) kept for compatibility."""
    s = summarize_reference(rows, run_name)
    succ = [r for r in rows if str(r["success"]) == "True"]
    col = lambda k: np.array([float(r[k]) for r in succ]) if succ else np.array([np.nan])  # noqa: E731
    s.update({**{f"hz_{n}": h for n, h in zip(names, hz)},
              **{f"mean_acq_{n}": float(col(f"acq_{n}").mean()) for n in names},
              "mean_fse_success": float(col("episode_frame_count").mean()),
              "mean_obs_age_s": float(col("mean_obs_age_s").mean()), "max_obs_age_s": float(col("max_obs_age_s").max()),
              "config": config})
    return s


def update_summary_csv(path, row, fields):
    """Replace the run's row (by run_name), keep the others, sort by (mean_fps, config); under an exclusive lock."""
    with open(path + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        rows = []
        if os.path.exists(path):
            with open(path, newline="") as f:
                rows = [r for r in csv.DictReader(f) if r["run_name"] != row["run_name"]]
        rows.append(row)
        rows.sort(key=lambda r: (np.isnan(float(r["mean_fps"])), float(r["mean_fps"]),     # NaN (no success) last
                                 str(r.get("config", r["run_name"]))))
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
