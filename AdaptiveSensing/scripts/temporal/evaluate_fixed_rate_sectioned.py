"""Fixed-rate sensing evaluation of a frozen 3D-LiDAR navigation policy in the sectioned corridor (TMP03).

TMP01's evaluator (AdaptiveSensing/scripts/temporal/evaluate_fixed_rate.py: real-robot scan gate between env and policy)
for the sectioned-corridor policies (NAV18+) and their evaluation protocol (Navigation/evaluation/sectioned_protocol.py,
default sec3p_c180). Environment, protocol episodes and policy are built exactly as Navigation/scripts/dense/
evaluate_dense.py builds them (so the 4 Hz condition reproduces the policy's own evaluation); the gate, its rule and its
checks are TMP01's:

  * the env and its native LiDAR are unchanged: 4 Hz scans (lidar3d.period_s = 0.25, taken at the 5 Hz control
    instants and held in between), navigation policy at 5 Hz;
  * every genuinely NEW native scan (env scan_t changed) goes through the gate (AdaptiveSensing/evaluation/temporal/
    scan_gate.py): forwarded into last_sampled_obs when its time has reached next_sample_time (then next_sample_time
    advances by whole periods), otherwise ignored; the reset scan is always forwarded;
  * the gate acts on the WHOLE range image (every ray of the FoV at once; no section-wise gating);
  * the policy receives {"policy": the env's current navigation features, "lidar": last_sampled_obs}, deterministic
    actions (mean); the policy is frozen (inference mode, parameters checked unchanged after the run).

    bin/isaacrun -g 0 -- python AdaptiveSensing/scripts/temporal/evaluate_fixed_rate_sectioned.py --headless --fixed 2

Output: AdaptiveSensing/eval/temporal/<exp_id>/<protocol>/<run>_<checkpoint>_fixed<hz>Hz/
  episode_NNNN/            recording (steps.csv scan_fresh and lidar.npz = FORWARDED scans, i.e. the policy's input;
                           metadata.json scan_gate = sensing diagnostics of the episode)
  episodes.csv             reference schema (AdaptiveSensing/evaluation/temporal/metrics.py)
  episodes_detail.csv      the sectioned evaluation's columns (category, group, pool entry, outcome, distance, duration,
                           clearance; as Navigation/scripts/dense/evaluate_dense.py) + sensing per episode
  summary.json             everything (per category / group, outcomes, sensing statistics, checks)
  run_config.json          resolved settings and env config
and in the protocol folder: summary.csv (reference schema) and summary_sectioned.csv (one row per rate: the
sectioned metrics and sensing statistics).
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

NAV18 = ("Navigation/runs_3d/NAV18_sectioned7m-pstart_lidar3d-dense15x10_cnn/2026-12-01_00-56-49_ppo_cnn_dense_n4096_s42/"
         "model_1999.pt")
NATIVE_PERIOD_S = 0.25                                           # native LiDAR: 4 Hz in every condition
AGENTS = {15: ("dense", "NavDenseCNNPPORunnerCfg"), 5: ("sparse", "NavSparseCNNPPORunnerCfg"),   # grid columns -> pipeline
          4: ("sparse4", "NavSparse4CNNPPORunnerCfg"), 3: ("sparse3", "NavSparse3CNNPPORunnerCfg"),
          2: ("sparse2", "NavSparse2CNNPPORunnerCfg")}

p = argparse.ArgumentParser()
p.add_argument("--fixed", type=float, required=True, help="requested sensing rate (Hz) of the scan gate: 4, 2, 1, 0.5, 0.2")
p.add_argument("--checkpoint", default=NAV18)
p.add_argument("--exp_id", default="TMP03_sectioned7m-pstart_fixed-rate-nav18")
p.add_argument("--protocol", default=None, choices=sorted(PROTOCOLS), help="default: the run's corridor protocol (sec3p_c180)")
p.add_argument("--seed", type=int, default=42)                  # env seed: LiDAR noise keys (as evaluate_dense.py)
p.add_argument("--frame_cost", type=float, default=0.0, help="sensing cost per charged frame in adaptive_return")
p.add_argument("--budget", type=int, default=500, help="frame budget of adaptive_return (TMP01 / TMP02 value)")
p.add_argument("--budget_penalty", type=float, default=15.0)
p.add_argument("--out_dir", default=None)
p.add_argument("--overwrite", action="store_true")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
run_dir = os.path.dirname(os.path.abspath(args.checkpoint))
run_cfg_path = os.path.join(run_dir, "params", "config.yaml")
if not os.path.exists(run_cfg_path):
    raise SystemExit(f"{run_cfg_path} not found: the checkpoint must come from a training run folder")
run_exp = X.yaml.safe_load(open(run_cfg_path))
run_env = {**X.flatten(run_exp.get("env") or {}), **((run_exp.get("set") or {}).get("env") or {})}
args.protocol = args.protocol or protocol_for_run(run_env)
pr = PROTOCOLS[args.protocol]
hz_tag = f"fixed{args.fixed:g}Hz"
if args.out_dir is None:
    policy_name = os.path.basename(run_dir) + "_" + os.path.basename(args.checkpoint).replace(".pt", "") + "_" + hz_tag
    args.out_dir = str(X.paths(args.exp_id)["eval"] / args.protocol / policy_name)
if os.path.exists(os.path.join(args.out_dir, "episodes.csv")) and not args.overwrite:
    raise SystemExit(f"{args.out_dir} already has results; pass --overwrite (and note why in the experiment card)")
t_start = time.time()
app = AppLauncher(args).app

import importlib  # noqa: E402
from importlib.metadata import version  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import st_nav.tasks.nav2d  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from st_nav.tasks.nav2d.corridor_env import OUTCOME_NAMES  # noqa: E402
from AdaptiveSensing.evaluation.temporal import metrics as M  # noqa: E402
from AdaptiveSensing.evaluation.temporal.scan_gate import FixedRateScanGate  # noqa: E402
from Navigation.evaluation.recorder import EpisodeRecorder  # noqa: E402
from tools import episode_data as ED  # noqa: E402

# ---------------------------------------------------------------- env, protocol, policy: as evaluate_dense.py
task = run_exp["task"]
cfg, _ = X.task_cfgs(task)
X.apply_overrides(cfg, run_env, "env")                         # the training run's env settings
eps = protocol_episodes(cfg.layout.to_layout_cfg(), args.protocol)
n = len(eps)
cfg.layout.episodes = layout_episodes(eps)
cfg.scene.num_envs = n
cfg.sim.device = args.device
cfg.seed = args.seed
cfg.episode_length_s = pr["timeout_s"]
if cfg.sensor != "lidar3d" or cfg.obs_layout != "image":
    raise SystemExit("expects a 3D-LiDAR run (env sensor lidar3d, obs_layout image)")
if abs(cfg.lidar3d.period_s - NATIVE_PERIOD_S) > 1e-9:
    raise SystemExit(f"native LiDAR period is {cfg.lidar3d.period_s} s; this study keeps it at {NATIVE_PERIOD_S} s (4 Hz)")
cols = int(cfg.lidar3d.cols)
if cols not in AGENTS:
    raise SystemExit(f"no agent pipeline for a {cols}-column grid")
mode, agent_cls = AGENTS[cols]
genv = gym.make(task, cfg=cfg)
agent = getattr(importlib.import_module(f"Navigation.training.{mode}.agent_cfg_{mode}"), agent_cls)()
run_agent = {**X.flatten(run_exp.get("agent") or {}), **((run_exp.get("set") or {}).get("agent") or {})}
X.apply_overrides(agent, {k: v for k, v in run_agent.items() if k not in ("seed", "max_iterations")}, "agent")
agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
agent.device = args.device
env = RslRlVecEnvWrapper(genv, clip_actions=agent.clip_actions)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=args.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=args.device)
ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
ck_sha = hashlib.sha256(open(args.checkpoint, "rb").read()).hexdigest()


def actor_digest():
    return hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in runner.alg.actor.state_dict().values())).hexdigest()


digest0 = actor_digest()
loaded_equal = all(torch.equal(runner.alg.actor.state_dict()[k].cpu(), v.cpu()) for k, v in ck["actor_state_dict"].items())
t_setup = time.time() - t_start
u = genv.unwrapped
corr, dev = u.corr, u.device
if abs(u.scan_period - NATIVE_PERIOD_S) > 1e-9 or abs(u.step_dt - 0.2) > 1e-9:
    raise SystemExit(f"unexpected timing: native period {u.scan_period} s, control step {u.step_dt} s")
_IM = torch.inference_mode()
_IM.__enter__()

gate = FixedRateScanGate(n, args.fixed, u.physics_dt, device=dev)
all_ids = torch.arange(n, device=dev)


def gated(o):
    """Policy input: the env's current navigation features + last_sampled_obs (the whole range image)."""
    g = o.clone()
    g["lidar"] = gate.last_obs.clone()
    return g


rec = EpisodeRecorder(u)
obs = env.get_observations()
gate.reset(all_ids, obs["lidar"], u.scan_t)
rec.record_reset(gated(obs))
img_shape = tuple(obs["lidar"].shape[1:])
ids0 = corr.layout_ids()
chk_layout = all(a == e["layout_id"] for a, e in zip(ids0, eps))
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
i64 = dict(dtype=torch.int64, device=dev)
age_sum, age_max = torch.zeros(n, **i64), torch.zeros(n, **i64)
iv_sum, iv_sq = torch.zeros(n, dtype=torch.float64, device=dev), torch.zeros(n, dtype=torch.float64, device=dev)
sens = {k: torch.zeros(n, **i64) for k in ("n_native", "n_forward", "last_forward", "int_min", "int_max", "age_sum", "age_max")}
sens_iv = {k: torch.zeros(n, dtype=torch.float64, device=dev) for k in ("iv_sum", "iv_sq")}
forward_ticks = [[0] for _ in range(n)]                         # accepted-scan times of the first episode (ticks)
chk = {"native_interval_violations": 0, "native_intervals_ticks": set(), "forward_ne_new_4hz": 0,
       "gated_ne_native_4hz": 0, "held_changed_without_forward": 0, "nav_features_not_current": 0,
       "forward_without_new_scan": 0, "accepted_interval_not_multiple_of_native": 0, "accepted_interval_below_period": 0}
prev = p0.clone()
t_loop = time.time()
for k in range(int(u.max_episode_length) + 2):
    g_obs = gated(obs)
    alive = ~done_once
    age = gate.ticks(u.ep_time) - gate.last_forward
    age_sum += torch.where(alive, age, torch.zeros_like(age))
    age_max = torch.where(alive, torch.maximum(age_max, age), age_max)
    if not torch.equal(g_obs["policy"], obs["policy"]):
        chk["nav_features_not_current"] += 1
    act = policy(g_obs)
    obs, rew, dones, ext = env.step(act)
    d = dones.bool()
    term = rec.end_state
    new_end = d & alive
    if new_end.any():                                                   # first episode ends: freeze its sensing record
        for key, v in (("n_native", gate.n_native), ("n_forward", gate.n_forward), ("last_forward", gate.last_forward),
                       ("int_min", gate.int_min), ("int_max", gate.int_max), ("age_sum", age_sum), ("age_max", age_max)):
            sens[key][new_end] = v[new_end]
        sens_iv["iv_sum"][new_end], sens_iv["iv_sq"][new_end] = iv_sum[new_end], iv_sq[new_end]
    held_before, native_before, fwd_before = gate.last_obs.clone(), gate.last_native.clone(), gate.last_forward.clone()
    new, fwd = gate.step(obs["lidar"], u.scan_t)                       # done envs: overwritten by the reset below
    live = alive & ~d
    gap = gate.last_native - native_before
    bad = live & new & (gap != 20) & (gap != 40)                        # native 4 Hz on the 5 Hz grid: 0.2 / 0.4 s
    chk["native_interval_violations"] += int(bad.sum())
    chk["native_intervals_ticks"] |= set(gap[live & new].unique().tolist())
    chk["forward_without_new_scan"] += int((live & fwd & ~new).sum())
    chk["held_changed_without_forward"] += int((live & ~fwd).sum()) - int(
        (gate.last_obs[live & ~fwd] == held_before[live & ~fwd]).flatten(1).all(1).sum())
    ivt = (gate.last_forward - fwd_before).double()                     # accepted interval (ticks) where forwarded
    m_iv = live & fwd
    iv_sum += torch.where(m_iv, ivt, torch.zeros_like(ivt))
    iv_sq += torch.where(m_iv, ivt * ivt, torch.zeros_like(ivt))
    chk["accepted_interval_not_multiple_of_native"] += int((m_iv & (ivt.long() % 20 != 0)).sum())
    chk["accepted_interval_below_period"] += int((m_iv & (ivt.long() < gate.period)).sum())
    for i in torch.nonzero(m_iv).flatten().tolist():
        forward_ticks[i].append(int(gate.last_forward[i]))
    if args.fixed == 4.0:
        chk["forward_ne_new_4hz"] += int((live & (fwd != new)).sum())
        chk["gated_ne_native_4hz"] += int(live.sum()) - int(
            (gate.last_obs[live] == obs["lidar"][live]).flatten(1).all(1).sum())
    if d.any():                                                         # auto-reset envs: new episode, reset scan forwarded
        gate.reset(torch.nonzero(d).squeeze(1), obs["lidar"], u.scan_t)
        age_sum[d], age_max[d] = 0, 0
        iv_sum[d], iv_sq[d] = 0, 0
    rec.record_step(act, rew, dones, ext, gated(obs), fresh=fwd, t_scan=gate.last_forward.float() * u.physics_dt)
    pos_end = torch.stack([term["x"], term["y"]], 1)
    path += torch.where(alive, (pos_end - prev).norm(dim=1), torch.zeros_like(path))
    ret += torch.where(alive, rew, torch.zeros_like(rew))
    minc = torch.where(alive, torch.minimum(minc, term["clear"]), minc)
    if new_end.any():
        res["outcome"][new_end] = ext["outcome"][new_end].float()
        res["steps"][new_end] = float(k + 1)
        res["final_dist"][new_end] = term["goal_d"][new_end]
        res["min_clear"][new_end], res["ret"][new_end], res["path"][new_end] = minc[new_end], ret[new_end], path[new_end]
        done_once |= new_end
    prev = corr.robot_pose2d()[0].clone()
    if bool(done_once.all()):
        break
t_eval = time.time() - t_loop
chk["native_intervals_ticks"] = sorted(chk["native_intervals_ticks"])
frozen = actor_digest() == digest0

# ---------------------------------------------------------------- outputs
R = {k: v.cpu().numpy() for k, v in res.items()}
SE = {k: v.cpu().numpy() for k, v in sens.items()}
SIV = {k: v.cpu().numpy() for k, v in sens_iv.items()}
dtp = u.physics_dt
rays = int(np.prod(img_shape))
out_dir = args.out_dir
os.makedirs(out_dir, exist_ok=True)
sensing_cfg = {"gate": "real-robot fixed-rate scan gate (Sim2Real real_eval_fixed.py _on_raw_scan), "
                       "AdaptiveSensing/evaluation/temporal/scan_gate.py (as TMP01)",
               "scope": "whole range image (all rays of the FoV gated together; no section-wise gating)",
               "requested_hz": args.fixed, "period_s": 1.0 / args.fixed, "period_physics_ticks": gate.period,
               "native_lidar_period_s": u.scan_period, "control_dt_s": u.step_dt, "physics_dt_s": dtp,
               "rays_per_scan": rays, "lidar_image_shape": list(img_shape),
               "rule": "every new native scan: forward if t >= next_sample_time, then next_sample_time += period until "
                       "> t; reset scan always forwarded, next_sample_time = t0 + period",
               "policy_input": "{'policy': current env navigation features, 'lidar': last_sampled_obs}"}
with open(os.path.join(out_dir, "run_config.json"), "w") as f:
    json.dump({"exp_id": args.exp_id, "protocol": args.protocol, "protocol_settings": {k: v for k, v in pr.items() if k != "layout"},
               "sensing": sensing_cfg, "checkpoint": os.path.relpath(os.path.abspath(args.checkpoint), X.REPO_ROOT),
               "checkpoint_sha256": ck_sha, "checkpoint_iteration": int(ck.get("iter", -1)),
               "navigation_pipeline": f"Navigation/training/{mode}/agent_cfg_{mode}.py:{agent_cls}",
               "settings": {"fixed_hz": args.fixed, "episodes": n, "timeout_s": pr["timeout_s"], "seed": args.seed,
                            "deterministic_policy": True, "frame_cost": args.frame_cost, "budget": args.budget},
               "training_run_config": run_cfg_path, "command": sys.argv, "repo": X.git_state(X.REPO_ROOT),
               "recording_schema": ED.SCHEMA_VERSION, "env_cfg_resolved": cfg.to_dict()}, f, indent=1, default=str)
rows = []
for i, e in enumerate(eps):
    oc = OUTCOME_NAMES.get(int(R["outcome"][i]), "running")
    dur = R["steps"][i] * u.step_dt
    nf, nn = int(SE["n_forward"][i]), int(SE["n_native"][i])
    ni = nf - 1                                                         # accepted intervals (excl. the reset scan)
    iv_mean = SIV["iv_sum"][i] / ni * dtp if ni > 0 else None
    iv_std = float(np.sqrt(max(SIV["iv_sq"][i] / ni - (SIV["iv_sum"][i] / ni) ** 2, 0.0))) * dtp if ni > 0 else None
    rows.append({"episode": i, "layout_id": e["layout_id"], "category": e.get("category", ""), "group": e.get("group", ""),
                 "jitter_index": e.get("jitter_index", -1), "start_x": e["start"][0], "start_y": e["start"][1],
                 "start_theta": e["start"][2], "goal_x": e["goal"][0], "goal_y": e["goal"][1],
                 "success": oc == "goal", "outcome": oc, "n_steps": int(R["steps"][i]), "duration_s": round(dur, 2),
                 "episode_return": round(float(R["ret"][i]), 3), "final_goal_distance_m": round(float(R["final_dist"][i]), 4),
                 "distance_traveled_m": round(float(R["path"][i]), 3), "min_clearance_m": round(float(R["min_clear"][i]), 4),
                 # sensing (first episode; counts include the reset scan, rates and intervals exclude it)
                 "requested_hz": args.fixed, "native_scans": nn, "accepted_scans": nf, "accepted_points": nf * rays,
                 "native_hz": round((nn - 1) / dur, 4) if dur > 0 else None,
                 "measured_hz": round((nf - 1) / dur, 4) if dur > 0 else None,
                 "mean_interval_s": round(iv_mean, 4) if iv_mean is not None else None,
                 "std_interval_s": round(iv_std, 4) if iv_std is not None else None,
                 "min_interval_s": round(SE["int_min"][i] * dtp, 4) if ni > 0 else None,
                 "max_interval_s": round(SE["int_max"][i] * dtp, 4) if ni > 0 else None,
                 "mean_obs_age_s": round(SE["age_sum"][i] * dtp / R["steps"][i], 4) if R["steps"][i] > 0 else None,
                 "max_obs_age_s": round(SE["age_max"][i] * dtp, 4),
                 "accepted_scan_times_s": " ".join(f"{t * dtp:.2f}" for t in forward_ticks[i][:nf])})
policy_name = os.path.basename(os.path.normpath(out_dir))


def episode_meta(e, row):
    m = {"episode_index": e, "exp_id": args.exp_id, "protocol": args.protocol, "policy": policy_name,
         "checkpoint": os.path.relpath(os.path.abspath(args.checkpoint), X.REPO_ROOT), "layout_id": row["layout_id"],
         "category": row["category"], "group": row["group"], "jitter_index": row["jitter_index"],
         "seeds": {"env_seed": args.seed, "protocol_seed": pr["seed"]},
         "start": {"x": row["start_x"], "y": row["start_y"], "yaw": row["start_theta"]},
         "goal": {"x": row["goal_x"], "y": row["goal_y"]}, "frame": "start / goal: corridor frame (x from the start wall)",
         "deterministic_policy": True,
         "scan_gate": {**sensing_cfg, **{k: row[k] for k in ("native_scans", "accepted_scans", "accepted_points", "native_hz",
                                                             "measured_hz", "mean_interval_s", "std_interval_s",
                                                             "min_interval_s", "max_interval_s", "mean_obs_age_s",
                                                             "max_obs_age_s", "accepted_scan_times_s")},
                       "note": "lidar.npz and steps.csv scan_fresh hold the FORWARDED scans (the policy's observation)"}}
    m.update({k: row[k] for k in ("outcome", "success", "n_steps", "duration_s", "episode_return", "final_goal_distance_m",
                                  "distance_traveled_m", "min_clearance_m")})
    return m


rec.export(out_dir, R["steps"], rows, rec.static_metadata(cfg), episode_meta)
ED.write_json(os.path.join(out_dir, "world_geometry.json"), rec.fixed_geometry())
table = []
for r in rows:
    epd = os.path.join(out_dir, f"episode_{r['episode']:04d}")
    seed_ep = json.load(open(os.path.join(epd, "metadata.json")))["random_seeds"]["episode_seed"]
    table.append(M.episode_row(epd, episode=r["episode"], seed=seed_ep, policy_type="fixed", fixed_fps=args.fixed,
                               mean_fps=args.fixed, env_outcome=r["outcome"], n_steps=r["n_steps"],
                               nav_return=r["episode_return"], frame_count=r["accepted_scans"],
                               final_goal_distance_m=r["final_goal_distance_m"], distance_traveled_m=r["distance_traveled_m"],
                               start=(r["start_x"], r["start_y"], r["start_theta"]), goal=(r["goal_x"], r["goal_y"]),
                               frame_cost=args.frame_cost, budget=args.budget, budget_penalty=args.budget_penalty,
                               footprint_radius=float(corr.cfg.footprint_radius)))
    r["collision_type"] = table[-1]["collision_type"]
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


succ = np.array([r["success"] for r in rows])
oc_counts = {name: int(sum(r["outcome"] == name for r in rows)) for name in list(OUTCOME_NAMES.values()) + ["running"]}
dur_all = np.array([r["duration_s"] for r in rows])
nf_all, nn_all = np.array([r["accepted_scans"] for r in rows]), np.array([r["native_scans"] for r in rows])
iv_tot = float(SIV["iv_sum"].sum())
iv_n = int((nf_all - 1).sum())
iv_pooled_mean = iv_tot / iv_n * dtp if iv_n else None
iv_pooled_std = float(np.sqrt(max(SIV["iv_sq"].sum() / iv_n - (iv_tot / iv_n) ** 2, 0.0))) * dtp if iv_n else None
sensing_summary = {
    "requested_hz": args.fixed, "native_lidar_hz": 1.0 / u.scan_period, "control_hz": 1.0 / u.step_dt, "rays_per_scan": rays,
    "measured_hz_pooled": float((nf_all - 1).sum() / dur_all.sum()),
    "measured_hz_mean_std": ms([r["measured_hz"] for r in rows]),
    "native_hz_pooled": float((nn_all - 1).sum() / dur_all.sum()),
    "accepted_scans_total": int(nf_all.sum()), "native_scans_total": int(nn_all.sum()),
    "accepted_scans_per_episode_mean_std": ms(list(nf_all)),
    "accepted_points_per_episode_mean_std": ms([r["accepted_points"] for r in rows]),
    "interval_s_pooled_mean_std": [iv_pooled_mean, iv_pooled_std],
    "interval_s_min_max": [min([r["min_interval_s"] for r in rows if r["min_interval_s"] is not None], default=None),
                           max([r["max_interval_s"] for r in rows if r["max_interval_s"] is not None], default=None)],
    "obs_age_s_mean": float(sum(r["mean_obs_age_s"] * r["n_steps"] for r in rows) / sum(r["n_steps"] for r in rows)),
    "obs_age_s_max": float(max(r["max_obs_age_s"] for r in rows))}
S_ = {"checkpoint": args.checkpoint, "checkpoint_sha256": ck_sha, "checkpoint_iteration": int(ck.get("iter", -1)),
      "protocol": args.protocol, "episodes": n, "timeout_s": pr["timeout_s"], "sensing": sensing_summary,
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
                 "checkpoint_loaded_exactly": loaded_equal, "policy_frozen": frozen, "lidar_image_shape": list(img_shape),
                 "sensing": chk},
      "timing_s": {"launch_and_setup": round(t_setup, 1), "episodes": round(t_eval, 1), "total": round(time.time() - t_start, 1)}}
S_["summary"] = M.summarize(table, policy_name)                 # reference schema (= this run's summary.csv row)
S_["tables_schema"] = "AdaptiveSensing/evaluation/temporal/metrics.py (reference schema)"
json.dump(S_, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
proto_dir = os.path.dirname(os.path.normpath(out_dir))
M.update_summary_csv(os.path.join(proto_dir, "summary.csv"), S_["summary"])
row = {"policy": policy_name, "requested_hz": args.fixed, "episodes": n, "success_rate": round(S_["success_rate"], 4),
       **{f"success_{k}": round(s / m, 4) for k, (s, m) in S_["success_by_category"].items() if k and m},
       **{f"success_{k}": round(s / m, 4) for k, (s, m) in S_["success_by_group"].items() if k and m},
       **{f"rate_{k}": round(v, 4) for k, v in S_["rates"].items() if k != "goal"},
       "distance_m_mean": round(S_["distance_m_mean_std"][0], 3), "duration_s_mean": round(S_["duration_s_mean_std"][0], 2),
       "success_distance_m_mean": round(S_["success_distance_m_mean_std"][0], 3),
       "success_duration_s_mean": round(S_["success_duration_s_mean_std"][0], 2),
       "accepted_scans_per_episode": round(sensing_summary["accepted_scans_per_episode_mean_std"][0], 2),
       "accepted_points_per_episode": round(sensing_summary["accepted_points_per_episode_mean_std"][0], 1),
       "measured_hz_pooled": round(sensing_summary["measured_hz_pooled"], 4),
       "interval_s_mean": round(iv_pooled_mean, 4) if iv_pooled_mean is not None else None,
       "interval_s_std": round(iv_pooled_std, 4) if iv_pooled_std is not None else None,
       "obs_age_s_mean": round(sensing_summary["obs_age_s_mean"], 4), "min_clearance_m_mean": round(S_["min_clearance_m_mean_min"][0], 4)}
sp = os.path.join(proto_dir, "summary_sectioned.csv")
old = [r for r in csv.DictReader(open(sp))] if os.path.exists(sp) else []
old = [r for r in old if r["policy"] != policy_name] + [row]
old.sort(key=lambda r: -float(r["requested_hz"]))
fields = list(dict.fromkeys(k for r in old for k in r))
with open(sp, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(old)
print("[EVAL]", json.dumps(S_), flush=True)
os._exit(0)
