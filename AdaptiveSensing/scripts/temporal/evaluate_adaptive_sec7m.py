"""Evaluation of a trained temporal sensing policy (TMP04 checkpoint) over the frozen sectioned-corridor navigation
policy (NAV18), on the sectioned evaluation protocol (sec3p_c180: the same 180 episodes, seeds and recordings as the
TMP03 fixed-rate evaluations and the NAV18 evaluation).

Two parts, both copied, nothing new:
  * sensing exactly as AdaptiveSensing/scripts/temporal/evaluate_adaptive.py (TMP02, unchanged) and as in training
    (AdaptiveSensing/training/temporal/temporal_sensing.py: real-robot gate, the decision at each control instant gates
    that instant's native scan, set_target_fps on acceptance, reset rate 4 Hz); the sensing policy acts
    deterministically (argmax) with its LSTM state reset at every episode start;
  * env, protocol episodes and navigation policy exactly as AdaptiveSensing/scripts/temporal/evaluate_fixed_rate_sectioned.py
    (TMP03) builds them: the navigation run's own task and env settings (AdaptiveSensing/common/nav_policy_sec7m.py),
    Navigation/evaluation/sectioned_protocol.py episodes with explicit pole positions, 60 s timeout, env seed 42.

    bin/isaacrun -g <gpu> -- python AdaptiveSensing/scripts/temporal/evaluate_adaptive_sec7m.py --headless \\
        --checkpoint <run>/checkpoints/model_00762.pt
    --force_fps <hz>: constant action <hz> and gate reset rate <hz> instead of the policy (equivalence check: must
                      reproduce the TMP03 fixed-rate evaluation at <hz>)

Output: AdaptiveSensing/eval/temporal/<exp_id>/<protocol>/<run>_model_<iteration>[_forced<hz>Hz]/
  episode_NNNN/        recording (steps.csv scan_fresh and lidar.npz = ACCEPTED scans, the navigation policy's input)
  episodes.csv         reference schema (AdaptiveSensing/evaluation/temporal/metrics.py; adaptive_return with the
                       checkpoint's training frame cost unless --frame_cost, the reset frame free)
  episodes_detail.csv  TMP03's sectioned columns (category, group, pool entry, ...) + the adaptive sensing columns
  summary.json, run_config.json
and in the protocol folder summary.csv (reference schema) and summary_sectioned.csv (TMP03's columns + adaptive ones).
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from Navigation.evaluation.sectioned_protocol import PROTOCOLS, layout_episodes, protocol_episodes, protocol_for_run  # noqa: E402
from tools import experiments as X  # noqa: E402

NATIVE_PERIOD_S = 0.25

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True, help="TMP04 checkpoint (train_temporal_ppo_sec7m.py model_<iteration>.pt)")
p.add_argument("--protocol", default=None, choices=sorted(PROTOCOLS), help="default: the navigation run's protocol (sec3p_c180)")
p.add_argument("--seed", type=int, default=42)                  # env seed: LiDAR noise keys (as TMP03 / evaluate_dense.py)
p.add_argument("--frame_cost", type=float, default=None, help="default: the checkpoint's training frame cost")
p.add_argument("--budget", type=int, default=None, help="default: the checkpoint's budget")
p.add_argument("--budget_penalty", type=float, default=None, help="default: the checkpoint's budget penalty")
p.add_argument("--force_fps", type=float, default=None, help="validation: constant sensing rate instead of the policy")
p.add_argument("--out_dir", default=None)
p.add_argument("--overwrite", action="store_true")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
ck_path = os.path.abspath(args.checkpoint)
run_dir = os.path.dirname(os.path.dirname(ck_path))
t_start = time.time()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import st_nav.tasks.nav2d  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from st_nav.tasks.nav2d.corridor_env import OUTCOME_NAMES  # noqa: E402
from AdaptiveSensing.evaluation.temporal import metrics as M  # noqa: E402
from AdaptiveSensing.training.temporal.sensing_agent_sec7m import SensingAgentSec7m  # noqa: E402
from AdaptiveSensing.common.nav_policy_sec7m import load_nav_policy, nav_run_cfgs_sec7m  # noqa: E402
from AdaptiveSensing.training.temporal.temporal_sensing import TemporalSensing  # noqa: E402
from Navigation.evaluation.recorder import EpisodeRecorder  # noqa: E402
from tools import episode_data as ED  # noqa: E402

ck = torch.load(ck_path, map_location="cpu", weights_only=False)
A_ = ck["args"]
exp_id = ck.get("exp_id", "TMP04_sec7m-pstart_adaptive-nav18")
frame_cost = float(A_["frame_cost"] if args.frame_cost is None else args.frame_cost)
budget = int(A_["budget"] if args.budget is None else args.budget)
budget_penalty = float(A_["budget_penalty"] if args.budget_penalty is None else args.budget_penalty)
fps_choices = [float(f) for f in ck["fps_choices"]]
if args.force_fps is not None and args.force_fps not in fps_choices:
    raise SystemExit(f"--force_fps must be one of {fps_choices}")
nav_ck = A_["nav_checkpoint"] if os.path.isabs(A_["nav_checkpoint"]) else os.path.join(X.REPO_ROOT, A_["nav_checkpoint"])
policy_name = os.path.basename(run_dir) + f"_model_{int(ck['iteration']):05d}" + (
    f"_forced{args.force_fps:g}Hz" if args.force_fps is not None else "")

# ---------------------------------------------------------------- env, protocol, navigation policy: as TMP03
dev = args.device
nav_agent_cfg, nav_run_exp, cfg = nav_run_cfgs_sec7m(nav_ck, dev)     # the navigation run's task + env settings
run_env = {**X.flatten(nav_run_exp.get("env") or {}), **((nav_run_exp.get("set") or {}).get("env") or {})}
args.protocol = args.protocol or protocol_for_run(run_env)
pr = PROTOCOLS[args.protocol]
if args.out_dir is None:
    args.out_dir = str(X.paths(exp_id)["eval"] / args.protocol / policy_name)
if os.path.exists(os.path.join(args.out_dir, "episodes.csv")) and not args.overwrite:
    raise SystemExit(f"{args.out_dir} already has results; pass --overwrite")
task = nav_run_exp["task"]
eps = protocol_episodes(cfg.layout.to_layout_cfg(), args.protocol)
n = len(eps)
cfg.layout.episodes = layout_episodes(eps)
cfg.scene.num_envs, cfg.sim.device, cfg.seed, cfg.episode_length_s = n, dev, args.seed, pr["timeout_s"]
if cfg.sensor != "lidar3d" or cfg.obs_layout != "image":
    raise SystemExit("expects a 3D-LiDAR run (env sensor lidar3d, obs_layout image)")
genv = gym.make(task, cfg=cfg)
env = RslRlVecEnvWrapper(genv, clip_actions=nav_agent_cfg.clip_actions)
nav = load_nav_policy(env, nav_agent_cfg, nav_ck, dev)
nav_sha = hashlib.sha256(open(nav_ck, "rb").read()).hexdigest()


def nav_digest():
    return hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in nav.state_dict().values())).hexdigest()


nav_digest0 = nav_digest()
u = genv.unwrapped
corr = u.corr
if abs(u.scan_period - NATIVE_PERIOD_S) > 1e-9 or abs(u.step_dt - 0.2) > 1e-9:
    raise SystemExit(f"unexpected timing: native period {u.scan_period} s, control step {u.step_dt} s")

# ---------------------------------------------------------------- sensing policy and loop: as evaluate_adaptive.py
agent = SensingAgentSec7m(tuple(ck["img_shape"]), 3, len(fps_choices), A_["lstm_hidden_size"], tuple(A_["cnn_channels"]),
                          A_["cnn_kernel"], tuple(A_["cnn_strides"]), A_["cnn_padding"], A_["cnn_padding_mode"],
                          A_["cnn_projection_dim"]).to(dev)
agent.load_state_dict(ck["model_state_dict"])
agent.eval()
sense = TemporalSensing(env, nav, fps_choices, frame_cost, budget, budget_penalty, reset_hz=args.force_fps)
gate = sense.gate
t_setup = time.time() - t_start
torch.set_grad_enabled(False)

lstm = agent.initial_state(n, dev)
force_idx = None if args.force_fps is None else torch.full((n,), fps_choices.index(args.force_fps), device=dev)


def decide(img, aux, done):
    """Sensing action of this instant (argmax; LSTM reset where done)."""
    global lstm
    if force_idx is not None:
        return force_idx
    a, _, _, _, lstm = agent.get_action_and_value(img, aux, lstm, done, deterministic=True)
    return a


def nav_obs():
    o = sense.obs.clone()
    o["lidar"] = gate.last_obs.clone()
    return o


rec = EpisodeRecorder(u)
img, aux = sense.reset()
rec.record_reset(nav_obs())
img_shape = tuple(sense.obs["lidar"].shape[1:])
chk_layout = all(a == e["layout_id"] for a, e in zip(corr.layout_ids(), eps))
p0, _ = corr.robot_pose2d()
chk_start = float((p0 - corr.start[:, :2]).norm(dim=1).max())
exp_poles = [e.get("poles") for e in eps]
chk_poles = None
if any(exp_poles):
    _P = corr.poles.cpu().numpy()
    chk_poles = max(float(np.abs(_P[i, :len(pp), :2] - (np.asarray(pp) + [corr.x_offset, 0.0])).max())
                    for i, pp in enumerate(exp_poles) if pp)
done_once = torch.zeros(n, dtype=torch.bool, device=dev)
ret = torch.zeros(n, device=dev)
path = torch.zeros(n, device=dev)
minc = torch.full((n,), float("inf"), device=dev)
res = {k: torch.zeros(n, device=dev) for k in ("outcome", "steps", "final_dist", "min_clear", "ret", "path")}
SN = ("frames", "native_scans", "causal", "fps_inforce_sum", "fps_applied_sum", "return", "age_ticks_sum", "age_ticks_max",
      "length", "budget_exceeded")
sens = {k: torch.zeros(n, device=dev) for k in SN + ("last_forward", "int_min", "int_max")}
applied_hist = torch.zeros(n, len(fps_choices), device=dev)
forward_ticks = [[0] for _ in range(n)]                         # accepted-scan times of the first episode (ticks)
a = decide(img, aux, torch.zeros(n, device=dev))
fwd = sense.gate_step(a)                                         # tick 0 (the reset scan is not new)
prev = p0.clone()
t_loop = time.time()
for k in range(int(u.max_episode_length) + 2):
    alive = ~done_once
    applied_hist += torch.nn.functional.one_hot(sense._tick[0], len(fps_choices)).float() * (
        sense._tick[2] & alive).float()[:, None]
    for i in torch.nonzero(fwd & alive).flatten().tolist():
        forward_ticks[i].append(int(gate.last_forward[i]))
    (img, aux), r, d, info = sense.advance()
    term = rec.end_state
    new_end = d & alive
    if bool(new_end.any()):                                          # first episode ends: freeze its sensing record
        for key in SN:
            sens[key] = torch.where(new_end, info["episode"][key].float(), sens[key])
        for key in ("last_forward", "int_min", "int_max"):
            sens[key] = torch.where(new_end, info["gate_end"][key].float(), sens[key])
    a = decide(img, aux, d.float())                                  # next instant: decide and gate its scan, so the
    fwd = sense.gate_step(a)                                         # recorded next observation is what NAV18 sees
    rew, dones, ext = info["r_env"], info["dones"], info["extras"]
    rec.record_step(info["nav_action"], rew, dones, ext, nav_obs(), fresh=fwd,
                    t_scan=gate.last_forward.float() * u.physics_dt)
    pos_end = torch.stack([term["x"], term["y"]], 1)
    path += torch.where(alive, (pos_end - prev).norm(dim=1), torch.zeros_like(path))
    ret += torch.where(alive, rew, torch.zeros_like(rew))
    minc = torch.where(alive, torch.minimum(minc, term["clear"]), minc)
    if bool(new_end.any()):
        res["outcome"][new_end] = ext["outcome"][new_end].float()
        res["steps"][new_end] = float(k + 1)
        res["final_dist"][new_end] = term["goal_d"][new_end]
        res["min_clear"][new_end], res["ret"][new_end], res["path"][new_end] = minc[new_end], ret[new_end], path[new_end]
        done_once |= new_end
    prev = corr.robot_pose2d()[0].clone()
    if bool(done_once.all()):
        break
t_eval = time.time() - t_loop
nav_frozen = nav_digest() == nav_digest0

# ---------------------------------------------------------------- outputs
R = {k: v.cpu().numpy() for k, v in res.items()}
SE = {k: v.cpu().numpy() for k, v in sens.items()}
H = applied_hist.cpu().numpy()
dtp = u.physics_dt
rays = int(np.prod(img_shape))
out_dir = args.out_dir
os.makedirs(out_dir, exist_ok=True)
sensing_cfg = {"policy": "forced constant rate (validation)" if force_idx is not None else
               "trained sensing policy, deterministic (argmax), LSTM reset per episode",
               "checkpoint": os.path.relpath(ck_path, X.REPO_ROOT), "iteration": int(ck["iteration"]),
               "global_step": int(ck["global_step"]), "fps_choices": fps_choices,
               "reset_hz": sense.reset_hz, "frame_cost": frame_cost, "budget": budget, "budget_penalty": budget_penalty,
               "gate": "real-robot gate + set_target_fps (AdaptiveSensing/evaluation/temporal/scan_gate.py), decision at each "
                       "control instant gates that instant's native scan (temporal_sensing.py)",
               "scope": "whole range image (all rays of the FoV gated together)",
               "native_lidar_period_s": u.scan_period, "control_dt_s": u.step_dt, "physics_dt_s": dtp,
               "rays_per_scan": rays, "lidar_image_shape": list(img_shape)}
with open(os.path.join(out_dir, "run_config.json"), "w") as f:
    json.dump({"exp_id": exp_id, "protocol": args.protocol, "protocol_settings": {k: v for k, v in pr.items() if k != "layout"},
               "sensing": sensing_cfg, "nav_checkpoint": os.path.relpath(nav_ck, X.REPO_ROOT), "nav_checkpoint_sha256": nav_sha,
               "training_run": os.path.relpath(run_dir, X.REPO_ROOT),
               "settings": {"episodes": n, "timeout_s": pr["timeout_s"], "seed": args.seed, "force_fps": args.force_fps,
                            "deterministic_policy": True},
               "command": sys.argv, "repo": X.git_state(X.REPO_ROOT), "recording_schema": ED.SCHEMA_VERSION,
               "env_cfg_resolved": cfg.to_dict()}, f, indent=1, default=str)
rows = []
for i, e in enumerate(eps):
    oc = OUTCOME_NAMES.get(int(R["outcome"][i]), "running")
    dur = R["steps"][i] * u.step_dt
    nf, nn, L = int(SE["frames"][i]), int(SE["native_scans"][i]), max(int(SE["length"][i]), 1)
    rows.append({"episode": i, "layout_id": e["layout_id"], "category": e.get("category", ""), "group": e.get("group", ""),
                 "jitter_index": e.get("jitter_index", -1), "start_x": e["start"][0], "start_y": e["start"][1],
                 "start_theta": e["start"][2], "goal_x": e["goal"][0], "goal_y": e["goal"][1],
                 "success": oc == "goal", "outcome": oc, "n_steps": int(R["steps"][i]), "duration_s": round(dur, 2),
                 "episode_return": round(float(R["ret"][i]), 3), "final_goal_distance_m": round(float(R["final_dist"][i]), 4),
                 "distance_traveled_m": round(float(R["path"][i]), 3), "min_clearance_m": round(float(R["min_clear"][i]), 4),
                 # sensing (first episode; counts include the reset scan, rates and intervals exclude it)
                 "mean_fps": float(SE["fps_inforce_sum"][i]) / L, "sensing_return": float(SE["return"][i]),
                 "native_scans": nn, "accepted_scans": nf, "charged_frames": int(SE["causal"][i]),
                 "accepted_points": nf * rays,
                 "native_hz": round((nn - 1) / dur, 4) if dur > 0 else None,
                 "measured_hz": round((nf - 1) / dur, 4) if dur > 0 else None,
                 "mean_applied_fps": round(float(SE["fps_applied_sum"][i]) / SE["causal"][i], 4) if SE["causal"][i] else None,
                 "applied_decisions_by_fps": {f"{f:g}": int(H[i, j]) for j, f in enumerate(fps_choices)},
                 "mean_interval_s": round(SE["last_forward"][i] * dtp / (nf - 1), 4) if nf > 1 else None,
                 "min_interval_s": round(SE["int_min"][i] * dtp, 4) if nf > 1 else None,
                 "max_interval_s": round(SE["int_max"][i] * dtp, 4) if nf > 1 else None,
                 "mean_obs_age_s": round(SE["age_ticks_sum"][i] * dtp / R["steps"][i], 4) if R["steps"][i] > 0 else None,
                 "max_obs_age_s": round(SE["age_ticks_max"][i] * dtp, 4),
                 "accepted_scan_times_s": " ".join(f"{t * dtp:.2f}" for t in forward_ticks[i][:nf])})
DIAG = ("mean_fps", "sensing_return", "native_scans", "accepted_scans", "charged_frames", "accepted_points", "native_hz",
        "measured_hz", "mean_applied_fps", "applied_decisions_by_fps", "mean_interval_s", "min_interval_s",
        "max_interval_s", "mean_obs_age_s", "max_obs_age_s", "accepted_scan_times_s")


def episode_meta(e, row):
    m = {"episode_index": e, "exp_id": exp_id, "protocol": args.protocol, "policy": policy_name,
         "checkpoint": os.path.relpath(ck_path, X.REPO_ROOT), "nav_checkpoint": os.path.relpath(nav_ck, X.REPO_ROOT),
         "layout_id": row["layout_id"], "category": row["category"], "group": row["group"],
         "jitter_index": row["jitter_index"], "seeds": {"env_seed": args.seed, "protocol_seed": pr["seed"]},
         "start": {"x": row["start_x"], "y": row["start_y"], "yaw": row["start_theta"]},
         "goal": {"x": row["goal_x"], "y": row["goal_y"]}, "frame": "start / goal: corridor frame (x from the start wall)",
         "deterministic_policy": True,
         "scan_gate": {**sensing_cfg, **{k: row[k] for k in DIAG},
                       "note": "lidar.npz and steps.csv scan_fresh hold the ACCEPTED scans (the navigation policy's input)"}}
    m.update({k: row[k] for k in ("outcome", "success", "n_steps", "duration_s", "episode_return", "final_goal_distance_m",
                                  "distance_traveled_m", "min_clearance_m")})
    return m


rec.export(out_dir, R["steps"], rows, rec.static_metadata(cfg), episode_meta)
ED.write_json(os.path.join(out_dir, "world_geometry.json"), rec.fixed_geometry())
table = []
chk = {"adaptive_return_vs_reward_sum_max_diff": 0.0, "charged_ne_accepted_minus_reset": 0}
for r in rows:
    epd = os.path.join(out_dir, f"episode_{r['episode']:04d}")
    seed_ep = json.load(open(os.path.join(epd, "metadata.json")))["random_seeds"]["episode_seed"]
    row = M.episode_row(epd, episode=r["episode"], seed=seed_ep,
                        policy_type="fixed" if force_idx is not None else "adaptive",
                        fixed_fps=args.force_fps, mean_fps=r["mean_fps"], env_outcome=r["outcome"], n_steps=r["n_steps"],
                        nav_return=r["episode_return"], frame_count=r["accepted_scans"],
                        final_goal_distance_m=r["final_goal_distance_m"], distance_traveled_m=r["distance_traveled_m"],
                        start=(r["start_x"], r["start_y"], r["start_theta"]), goal=(r["goal_x"], r["goal_y"]),
                        frame_cost=frame_cost, budget=budget, budget_penalty=budget_penalty,
                        footprint_radius=float(corr.cfg.footprint_radius))
    chk["adaptive_return_vs_reward_sum_max_diff"] = max(chk["adaptive_return_vs_reward_sum_max_diff"],
                                                        abs(row["adaptive_return"] - r["sensing_return"]))
    chk["charged_ne_accepted_minus_reset"] += int(r["charged_frames"] != r["accepted_scans"] - 1)
    r["collision_type"] = row["collision_type"]
    table.append(row)
M.write_episodes(os.path.join(out_dir, "episodes.csv"), table)
with open(os.path.join(out_dir, "episodes_detail.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def ms(x):
    x = [v for v in x if v is not None]
    return [float(np.mean(x)), float(np.std(x))] if len(x) else [float("nan"), float("nan")]


def by(key):
    return {v: [int(sum(r["success"] for r in rows if r[key] == v)), int(sum(r[key] == v for r in rows))]
            for v in sorted({r[key] for r in rows})}


def by_mean(key, col):
    return {v: float(np.mean([r[col] for r in rows if r[key] == v and r[col] is not None]))
            for v in sorted({r[key] for r in rows})}


succ = np.array([r["success"] for r in rows])
oc_counts = {name: int(sum(r["outcome"] == name for r in rows)) for name in list(OUTCOME_NAMES.values()) + ["running"]}
dur_all = np.array([r["duration_s"] for r in rows])
nf_all = np.array([r["accepted_scans"] for r in rows])
sensing_summary = {
    "measured_hz_pooled": float((nf_all - 1).sum() / dur_all.sum()),
    "native_hz_pooled": float(sum(r["native_scans"] - 1 for r in rows) / dur_all.sum()),
    "accepted_scans_total": int(nf_all.sum()), "charged_frames_total": int(sum(r["charged_frames"] for r in rows)),
    "accepted_scans_per_episode_mean_std": ms(list(nf_all)),
    "applied_decisions_by_fps": {f"{f:g}": int(H[:, j].sum()) for j, f in enumerate(fps_choices)},
    "mean_fps_by_group": by_mean("group", "mean_fps"), "measured_hz_by_group": by_mean("group", "measured_hz"),
    "obs_age_s_mean": float(sum(r["mean_obs_age_s"] * r["n_steps"] for r in rows) / sum(r["n_steps"] for r in rows)),
    "obs_age_s_max": float(max(r["max_obs_age_s"] for r in rows))}
S_ = {"checkpoint": os.path.relpath(ck_path, X.REPO_ROOT), "protocol": args.protocol, "episodes": n,
      "timeout_s": pr["timeout_s"], "sensing_policy": sensing_cfg, "sensing": sensing_summary,
      "success_rate": float(succ.mean()), "outcomes": oc_counts,
      "rates": {k: oc_counts[k] / n for k in ("goal", "physical_collision", "safety_violation", "timeout")},
      "return_mean_std": ms([r["episode_return"] for r in rows]),
      "distance_m_mean_std": ms([r["distance_traveled_m"] for r in rows]),
      "duration_s_mean_std": ms([r["duration_s"] for r in rows]),
      "success_distance_m_mean_std": ms([r["distance_traveled_m"] for r in rows if r["success"]]),
      "success_duration_s_mean_std": ms([r["duration_s"] for r in rows if r["success"]]),
      "min_clearance_m_mean_min": [float(np.mean([r["min_clearance_m"] for r in rows])), float(np.min([r["min_clearance_m"] for r in rows]))],
      "success_by_category": by("category"), "success_by_group": by("group"),
      "collision_types": {t: int(sum(r["collision_type"] == t for r in rows)) for t in ("wall", "pole", "obstacle")},
      "checks": {"layouts_as_protocol": chk_layout, "max_start_placement_err_m": chk_start, "max_pole_placement_err_m": chk_poles,
                 "nav_policy_frozen": nav_frozen, **chk},
      "timing_s": {"launch_and_setup": round(t_setup, 1), "episodes": round(t_eval, 1), "total": round(time.time() - t_start, 1)}}
S_["summary"] = M.summarize(table, policy_name)
S_["tables_schema"] = "AdaptiveSensing/evaluation/temporal/metrics.py (reference schema)"
json.dump(S_, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
proto_dir = os.path.dirname(os.path.normpath(out_dir))
M.update_summary_csv(os.path.join(proto_dir, "summary.csv"), S_["summary"])
row = {"policy": policy_name, "frame_cost": frame_cost, "forced_hz": args.force_fps, "episodes": n,
       "success_rate": round(S_["success_rate"], 4),
       **{f"success_{k}": round(s / m, 4) for k, (s, m) in S_["success_by_category"].items() if k and m},
       **{f"success_{k}": round(s / m, 4) for k, (s, m) in S_["success_by_group"].items() if k and m},
       **{f"rate_{k}": round(v, 4) for k, v in S_["rates"].items() if k != "goal"},
       "mean_adaptive_return": round(S_["summary"]["mean_adaptive_return"], 3),
       "distance_m_mean": round(S_["distance_m_mean_std"][0], 3), "duration_s_mean": round(S_["duration_s_mean_std"][0], 2),
       "accepted_scans_per_episode": round(sensing_summary["accepted_scans_per_episode_mean_std"][0], 2),
       "measured_hz_pooled": round(sensing_summary["measured_hz_pooled"], 4),
       **{f"measured_hz_{k}": round(v, 4) for k, v in sensing_summary["measured_hz_by_group"].items() if k},
       "obs_age_s_mean": round(sensing_summary["obs_age_s_mean"], 4), "min_clearance_m_mean": round(S_["min_clearance_m_mean_min"][0], 4)}
sp = os.path.join(proto_dir, "summary_sectioned.csv")
old = [r for r in csv.DictReader(open(sp))] if os.path.exists(sp) else []
old = [r for r in old if r["policy"] != policy_name] + [row]
fields = list(dict.fromkeys(k for r in old for k in r))
with open(sp, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(old)
print("[EVAL-ADAPTIVE-SEC7M]", json.dumps({"success_rate": S_["success_rate"], "success_by_group": S_["success_by_group"],
                                           "sensing": sensing_summary, "checks": S_["checks"]}), flush=True)
os._exit(0)
