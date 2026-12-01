"""Transfer evaluation: a policy trained in another scene (NAV04 static S-corridor, NAV05 dynamic S-corridor, ...) run
in the sectioned pole corridor under a sectioned-corridor protocol (Navigation/evaluation/sectioned_protocol.py), on
the same episodes as the NAV06 / NAV07 evaluations. No retraining, no change to the policy.

Environment = the sectioned-corridor scene of --scene_config (default NAV06: layout, start / goal randomization,
rewards, terminations, timeout) + the POLICY'S OWN sensor and observation settings, taken from its training run
(sensor, obs_layout, lidar_noise, every lidar3d.* key, goal_distance_norm). The resolved LiDAR config is checked to be
identical to the training run's. Policy = the training run's agent config (model class, CNN), deterministic (mean).
Same recording format and summaries as Navigation/scripts/{dense,sparse}/evaluate_*.py (episode_NNNN/ folders,
episodes.csv, summary.json, protocol summary.csv), so tools/make_video.py works on the output.

    isaacrun -g <gpu> -- python Navigation/scripts/evaluate_sectioned_transfer.py --headless \
        --checkpoint Navigation/runs_3d/<ID>/<run>/model_<N>.pt [--protocol sec_c120] [--episodes 120]

Output (default): Navigation/eval_3d/<ID>/<protocol>/<run>_<checkpoint>/  (the policy's own experiment folder)
"""
import argparse
import csv
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))   # repo root
from Navigation.evaluation.sectioned_protocol import PROTOCOLS, layout_episodes, protocol_episodes, protocol_for_run  # noqa: E402
from tools import experiments as X  # noqa: E402

MODE = "transfer"
POLICY_KEYS = ("sensor", "obs_layout", "lidar_noise", "goal_distance_norm")   # + every lidar3d.* key
p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--scene_config", default="Navigation/configs_3d/NAV06_sectioned_lidar3d-dense15x10_cnn.yaml",
               help="experiment config that defines the sectioned-corridor scene (its sensor / observation keys are ignored)")
p.add_argument("--protocol", default=None, choices=sorted(PROTOCOLS), help="default: the scene config's corridor protocol")
p.add_argument("--episodes", type=int, default=None, help="first N protocol episodes (default: all)")
p.add_argument("--timeout_s", type=float, default=None)
p.add_argument("--seed", type=int, default=42)                  # env seed: LiDAR noise keys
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
scene_exp = X.load_config(os.path.join(X.REPO_ROOT, args.scene_config))


def is_policy_key(k):
    return k in POLICY_KEYS or k.startswith("lidar3d.")


scene_env = {k: v for k, v in scene_exp["env"].items() if not is_policy_key(k)}
policy_env = {k: v for k, v in run_env.items() if is_policy_key(k)}
exp_id = X.exp_id_from_run_path_3d(args.checkpoint) or run_exp.get("exp_id")
args.protocol = args.protocol or protocol_for_run(scene_env)
pr = PROTOCOLS[args.protocol]
timeout_s = pr["timeout_s"] if args.timeout_s is None else args.timeout_s
if args.out_dir is None:
    policy_name = os.path.basename(run_dir) + "_" + os.path.basename(args.checkpoint).replace(".pt", "")
    args.out_dir = str(X.paths_3d(exp_id)["eval"] / args.protocol / policy_name)
if os.path.exists(os.path.join(args.out_dir, "episodes.csv")) and not args.overwrite:
    raise SystemExit(f"{args.out_dir} already has results; pass --overwrite (and note why in the experiment card)")
t_start = time.time()
app = AppLauncher(args).app

from importlib.metadata import version  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import st_nav.tasks.nav2d  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from st_nav.tasks.nav2d.corridor_env import OUTCOME_NAMES  # noqa: E402
from Navigation.evaluation.recorder import EpisodeRecorder  # noqa: E402
from tools import episode_data as ED  # noqa: E402

task = scene_exp["task"]
cfg, _ = X.task_cfgs(task)
X.apply_overrides(cfg, scene_env, "env")                       # scene, randomization, rewards, terminations
X.apply_overrides(cfg, policy_env, "env")                      # the policy's sensor and observation settings
if cfg.scene_name != "sectioned_corridor":
    raise SystemExit(f"{args.scene_config} does not define the sectioned corridor (scene_name {cfg.scene_name})")
train_cfg, train_agent = X.task_cfgs(run_exp["task"])          # the training run's resolved env (for the checks) and agent
X.apply_overrides(train_cfg, run_env, "env")
lidar_same = cfg.lidar3d.to_dict() == train_cfg.lidar3d.to_dict()
obs_same = {k: getattr(cfg, k) == getattr(train_cfg, k) for k in POLICY_KEYS}
if not lidar_same or not all(obs_same.values()):
    raise SystemExit(f"sensor / observation differ from the training run: lidar3d equal {lidar_same}, {obs_same}")
eps = protocol_episodes(cfg.layout.to_layout_cfg(), args.protocol)
if args.episodes is not None:
    eps = eps[:args.episodes]
n = len(eps)
cfg.layout.episodes = layout_episodes(eps)
cfg.scene.num_envs = n
cfg.sim.device = args.device
cfg.seed = args.seed
cfg.episode_length_s = timeout_s
genv = gym.make(task, cfg=cfg)
agent = train_agent
run_agent = {**X.flatten(run_exp.get("agent") or {}), **((run_exp.get("set") or {}).get("agent") or {})}
X.apply_overrides(agent, {k: v for k, v in run_agent.items() if k not in ("seed", "max_iterations")}, "agent")
agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
agent.device = args.device
env = RslRlVecEnvWrapper(genv, clip_actions=agent.clip_actions)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=args.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=args.device)
t_setup = time.time() - t_start
u = genv.unwrapped
corr, dev = u.corr, u.device
_IM = torch.inference_mode()
_IM.__enter__()

rec = EpisodeRecorder(u)
obs = env.get_observations()
rec.record_reset(obs)
ids0 = corr.layout_ids()
chk_layout = all(a == e["layout_id"] for a, e in zip(ids0, eps))
p0, _ = corr.robot_pose2d()
chk_start = float((p0 - corr.start[:, :2]).norm(dim=1).max())
exp_poles = [e.get("poles") for e in eps]                       # sec3p_c180: displaced poles of every episode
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
prev = p0.clone()
t_loop = time.time()
for k in range(int(u.max_episode_length) + 2):
    act = policy(obs)
    obs, rew, dones, ext = env.step(act)
    rec.record_step(act, rew, dones, ext, obs)
    term = rec.end_state
    alive = ~done_once
    d = dones.bool()
    pos_end = torch.stack([term["x"], term["y"]], 1)
    path += torch.where(alive, (pos_end - prev).norm(dim=1), torch.zeros_like(path))
    ret += torch.where(alive, rew, torch.zeros_like(rew))
    minc = torch.where(alive, torch.minimum(minc, term["clear"]), minc)
    new = d & alive
    if new.any():
        res["outcome"][new] = ext["outcome"][new].float()
        res["steps"][new] = float(k + 1)
        res["final_dist"][new] = term["goal_d"][new]
        res["min_clear"][new], res["ret"][new], res["path"][new] = minc[new], ret[new], path[new]
        done_once |= new
    prev = corr.robot_pose2d()[0].clone()
    if bool(done_once.all()):
        break
t_eval = time.time() - t_loop

R = {k: v.cpu().numpy() for k, v in res.items()}
out_dir = args.out_dir
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "run_config.json"), "w") as f:
    json.dump({"exp_id": exp_id, "protocol": args.protocol, "protocol_settings": pr, "mode": MODE,
               "checkpoint": os.path.relpath(os.path.abspath(args.checkpoint), X.REPO_ROOT),
               "settings": {"episodes": n, "timeout_s": timeout_s, "seed": args.seed},
               "training_run_config": run_cfg_path, "scene_config": args.scene_config,
               "scene_env_overrides": scene_env, "policy_env_overrides_from_training_run": policy_env,
               "training_task": run_exp["task"], "eval_task": task, "command": sys.argv, "repo": X.git_state(X.REPO_ROOT),
               "recording_schema": ED.SCHEMA_VERSION, "env_cfg_resolved": cfg.to_dict()}, f, indent=1, default=str)
rows = []
for i, e in enumerate(eps):
    oc = OUTCOME_NAMES.get(int(R["outcome"][i]), "running")
    rows.append({"episode": i, "layout_id": e["layout_id"], "family": e["family"], "variant": e["variant"],
                 "order": e["order"], "category": e.get("category", ""),
                 "group": e.get("group", ""), "jitter_index": e.get("jitter_index", -1), "start_x": e["start"][0], "start_y": e["start"][1], "start_theta": e["start"][2],
                 "goal_x": e["goal"][0], "goal_y": e["goal"][1], "success": oc == "goal", "outcome": oc,
                 "n_steps": int(R["steps"][i]), "duration_s": round(R["steps"][i] * u.step_dt, 2),
                 "episode_return": round(float(R["ret"][i]), 3), "final_goal_distance_m": round(float(R["final_dist"][i]), 4),
                 "distance_traveled_m": round(float(R["path"][i]), 3), "min_clearance_m": round(float(R["min_clear"][i]), 4)})
with open(os.path.join(out_dir, "episodes.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
policy_name = os.path.basename(os.path.normpath(out_dir))


def episode_meta(e, row):
    m = {"episode_index": e, "exp_id": exp_id, "protocol": args.protocol, "policy": policy_name,
         "checkpoint": os.path.relpath(os.path.abspath(args.checkpoint), X.REPO_ROOT), "layout_id": row["layout_id"],
         "seeds": {"env_seed": args.seed, "protocol_seed": pr["seed"]},
         "start": {"x": row["start_x"], "y": row["start_y"], "yaw": row["start_theta"]},
         "goal": {"x": row["goal_x"], "y": row["goal_y"]}, "frame": "start / goal: corridor frame (x from the start wall)",
         "deterministic_policy": True, "transfer_scene": "sectioned_corridor"}
    m.update({k: row[k] for k in ("category", "outcome", "success", "n_steps", "duration_s", "episode_return", "final_goal_distance_m",
                                  "distance_traveled_m", "min_clearance_m")})
    return m


rec.export(out_dir, R["steps"], rows, rec.static_metadata(cfg), episode_meta)
ED.write_json(os.path.join(out_dir, "world_geometry.json"), rec.fixed_geometry())
succ = np.array([r["success"] for r in rows])
oc_counts = {name: int(sum(r["outcome"] == name for r in rows)) for name in list(OUTCOME_NAMES.values()) + ["running"]}


def ms(x):
    return [float(np.mean(x)), float(np.std(x))] if len(x) else [float("nan"), float("nan")]


def by(key):
    return {v: [int(sum(r["success"] for r in rows if r[key] == v)), int(sum(r[key] == v for r in rows))]
            for v in sorted({r[key] for r in rows})}


S_ = {"checkpoint": args.checkpoint, "mode": MODE, "training_task": run_exp["task"], "scene_config": args.scene_config, "protocol": args.protocol, "episodes": n, "timeout_s": timeout_s,
      "success_rate": float(succ.mean()), "outcomes": oc_counts,
      "return_mean_std": ms([r["episode_return"] for r in rows]),
      "success_duration_s_mean_std": ms([r["duration_s"] for r in rows if r["success"]]),
      "success_path_m_mean_std": ms([r["distance_traveled_m"] for r in rows if r["success"]]),
      "min_clearance_m_mean_min": [float(np.mean([r["min_clearance_m"] for r in rows])), float(np.min([r["min_clearance_m"] for r in rows]))],
      "success_by_family": by("family"), "success_by_order": by("order"), "success_by_category": by("category"), "success_by_group": by("group"), "success_by_layout": by("layout_id"),
      "checks": {"layouts_as_protocol": chk_layout, "max_start_placement_err_m": chk_start,
                 "max_pole_placement_err_m": chk_poles,
                 "lidar3d_equals_training": lidar_same, "observation_settings_equal_training": obs_same},
      "timing_s": {"launch_and_setup": round(t_setup, 1), "episodes": round(t_eval, 1), "total": round(time.time() - t_start, 1)}}
json.dump(S_, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
ED.update_protocol_summary(os.path.dirname(os.path.normpath(out_dir)), {
    "policy": policy_name, "checkpoint": S_["checkpoint"], "episodes": n, "success_rate": S_["success_rate"],
    **{f"n_{k}": v for k, v in oc_counts.items() if k != "running"}, "return_mean": S_["return_mean_std"][0],
    "success_duration_s_mean": S_["success_duration_s_mean_std"][0], "min_clearance_m_mean": S_["min_clearance_m_mean_min"][0],
    "min_clearance_m_min": S_["min_clearance_m_mean_min"][1],
    **{f"success_{k}": round(s / m, 4) for k, (s, m) in S_["success_by_category"].items() if k and m},
    **{f"success_{k}": round(s / m, 4) for k, (s, m) in S_["success_by_group"].items() if k and m}})
print("[EVAL]", json.dumps(S_), flush=True)
os._exit(0)
