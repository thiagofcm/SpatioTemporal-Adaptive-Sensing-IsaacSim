"""DIAG01: evaluation of a dense (15 x 10) or sparse (2 x 10) 3D-LiDAR navigation policy on a DIAG01 episode set
(conditions.py), optionally with the LiDAR observation replaced. Diagnostic copy of Navigation/scripts/dense/
evaluate_dense.py (same env construction from the training run, deterministic policy, recorder, episodes.csv /
summary.json fields); the training environment, the policies and the stored evaluations are not touched.

    bin/isaacrun -g <gpu> -- python Navigation/diagnostics/DIAG01_perception_reliance/evaluate_diag.py --headless \
        --checkpoint <run>/model_<N>.pt --episode_set reference|mirrored|wide_lateral \
        [--lidar normal|const|mean] [--lidar_const 1.0] [--lidar_mean <npz>] [--save_lidar_mean] --out_dir <dir>

LiDAR modes (the policy input only; the env, its LiDAR, rewards, terminations and the recordings are unchanged):
    normal   the env's observation
    const    every cell of the LiDAR image = --lidar_const at every step (normalized range r / range_max, range_max
             12 m: 1.0 = every ray at maximum range, i.e. no return within 12 m, which is also the value the env gives a
             cell without a ray). Navigation features (goal distance / bearing, previous action, velocities) unchanged.
    mean     every step the same image: the per-cell mean of the policy's own LiDAR observations over all control steps
             of its reference run (--lidar_mean, written by --save_lidar_mean): an input inside the training range that
             carries no information about the current episode.
"""
import argparse
import csv
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))   # repo root
from Navigation.evaluation.sectioned_protocol import layout_episodes  # noqa: E402
from tools import experiments as X  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--episode_set", required=True, choices=("reference", "mirrored", "wide_lateral"))
p.add_argument("--lidar", default="normal", choices=("normal", "const", "mean"))
p.add_argument("--lidar_const", type=float, default=1.0)
p.add_argument("--lidar_mean", default=None)
p.add_argument("--save_lidar_mean", action="store_true")
p.add_argument("--seed", type=int, default=42)                  # env seed: LiDAR noise keys (as the stored evaluations)
p.add_argument("--out_dir", required=True)
p.add_argument("--overwrite", action="store_true")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
run_dir = os.path.dirname(os.path.abspath(args.checkpoint))
run_cfg_path = os.path.join(run_dir, "params", "config.yaml")
run_exp = X.yaml.safe_load(open(run_cfg_path))
run_env = {**X.flatten(run_exp.get("env") or {}), **((run_exp.get("set") or {}).get("env") or {})}
exp_id = X.exp_id_from_run_path_3d(args.checkpoint) or run_exp.get("exp_id")
eset = json.load(open(os.path.join(HERE, "episodes", f"{args.episode_set}.json")))
eps = eset["episodes"]
timeout_s = eset["protocol_settings"]["timeout_s"]
if os.path.exists(os.path.join(args.out_dir, "episodes.csv")) and not args.overwrite:
    raise SystemExit(f"{args.out_dir} already has results; pass --overwrite")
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

task = run_exp["task"]
cfg, _ = X.task_cfgs(task)
X.apply_overrides(cfg, run_env, "env")                         # the training run's env settings
grid = (int(cfg.lidar3d.rows), int(cfg.lidar3d.cols))
if grid == (10, 15):
    from Navigation.training.dense.agent_cfg_dense import NavDenseCNNPPORunnerCfg as AgentCfg  # noqa: E402
    MODE = "dense"
elif grid == (10, 2):
    from Navigation.training.sparse2.agent_cfg_sparse2 import NavSparse2CNNPPORunnerCfg as AgentCfg  # noqa: E402
    MODE = "sparse2"
else:
    raise SystemExit(f"unsupported LiDAR grid {grid}")
n = len(eps)
cfg.layout.episodes = layout_episodes(eps)
cfg.scene.num_envs = n
cfg.sim.device = args.device
cfg.seed = args.seed
cfg.episode_length_s = timeout_s
genv = gym.make(task, cfg=cfg)
agent = AgentCfg()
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

img_shape = tuple(env.get_observations()["lidar"].shape[1:])
if args.lidar == "const":
    fixed_img = torch.full(img_shape, float(args.lidar_const), device=dev)
elif args.lidar == "mean":
    fixed_img = torch.tensor(np.load(args.lidar_mean)["mean"], dtype=torch.float32, device=dev).view(img_shape)
else:
    fixed_img = None


def policy_input(obs):
    if fixed_img is None:
        return obs
    o = obs.clone(recurse=False)
    o["lidar"] = fixed_img.expand(obs["lidar"].shape[0], *img_shape).clone()
    return o


rec = EpisodeRecorder(u)
obs = env.get_observations()
rec.record_reset(obs)
p0, _ = corr.robot_pose2d()
chk_start = float((p0 - corr.start[:, :2]).norm(dim=1).max())
_P = corr.poles.cpu().numpy()
chk_poles = max(float(np.abs(_P[i, :len(e["poles"]), :2] - (np.asarray(e["poles"]) + [corr.x_offset, 0.0])).max())
                for i, e in enumerate(eps))
done_once = torch.zeros(n, dtype=torch.bool, device=dev)
ret = torch.zeros(n, device=dev)
path = torch.zeros(n, device=dev)
minc = torch.full((n,), float("inf"), device=dev)
res = {k: torch.zeros(n, device=dev) for k in ("outcome", "steps", "final_dist", "min_clear", "ret", "path")}
lsum = torch.zeros(img_shape, device=dev, dtype=torch.float64)
lcnt = 0
prev = p0.clone()
t_loop = time.time()
for k in range(int(u.max_episode_length) + 2):
    alive = ~done_once
    if args.save_lidar_mean and alive.any():
        lsum += obs["lidar"][alive].double().sum(0)
        lcnt += int(alive.sum())
    act = policy(policy_input(obs))
    obs, rew, dones, ext = env.step(act)
    rec.record_step(act, rew, dones, ext, obs)
    term = rec.end_state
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
lidar_desc = {"mode": args.lidar}
if args.lidar == "const":
    lidar_desc.update(value=args.lidar_const, meaning=f"normalized range r / range_max (range_max {cfg.lidar3d.range_max} m): "
                      f"{args.lidar_const} = {args.lidar_const * cfg.lidar3d.range_max:g} m on every ray")
if args.lidar == "mean":
    lidar_desc.update(source=args.lidar_mean, image=fixed_img.cpu().numpy().round(4).tolist())
if args.save_lidar_mean:
    np.savez(os.path.join(out_dir, "lidar_mean.npz"), mean=(lsum / max(lcnt, 1)).float().cpu().numpy(), count=lcnt)
with open(os.path.join(out_dir, "run_config.json"), "w") as f:
    json.dump({"diagnostic": "DIAG01_perception_reliance", "exp_id": exp_id, "mode": MODE, "episode_set": args.episode_set,
               "lidar_input": lidar_desc, "checkpoint": os.path.relpath(os.path.abspath(args.checkpoint), X.REPO_ROOT),
               "settings": {"episodes": n, "timeout_s": timeout_s, "seed": args.seed},
               "training_run_config": run_cfg_path, "command": sys.argv, "repo": X.git_state(X.REPO_ROOT),
               "recording_schema": ED.SCHEMA_VERSION, "env_cfg_resolved": cfg.to_dict()}, f, indent=1, default=str)
rows = []
for i, e in enumerate(eps):
    oc = OUTCOME_NAMES.get(int(R["outcome"][i]), "running")
    rows.append({"episode": i, "layout_id": e["layout_id"], "variant": e["variant"], "perturbation": e.get("perturbation", ""),
                 "category": e["category"], "group": e["group"], "jitter_index": e.get("jitter_index", -1),
                 "start_x": e["start"][0], "start_y": e["start"][1], "start_theta": e["start"][2],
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
    m = {"episode_index": e, "exp_id": exp_id, "diagnostic_set": args.episode_set, "lidar_input": args.lidar,
         "policy": policy_name, "checkpoint": os.path.relpath(os.path.abspath(args.checkpoint), X.REPO_ROOT),
         "layout_id": row["layout_id"], "seeds": {"env_seed": args.seed},
         "start": {"x": row["start_x"], "y": row["start_y"], "yaw": row["start_theta"]},
         "goal": {"x": row["goal_x"], "y": row["goal_y"]}, "frame": "start / goal: corridor frame (x from the start wall)",
         "deterministic_policy": True}
    m.update({k: row[k] for k in ("category", "outcome", "success", "n_steps", "duration_s", "episode_return",
                                  "final_goal_distance_m", "distance_traveled_m", "min_clearance_m")})
    return m


rec.export(out_dir, R["steps"], rows, rec.static_metadata(cfg), episode_meta)
ED.write_json(os.path.join(out_dir, "world_geometry.json"), rec.fixed_geometry())
succ = np.array([r["success"] for r in rows])
oc_counts = {name: int(sum(r["outcome"] == name for r in rows)) for name in list(OUTCOME_NAMES.values()) + ["running"]}


def by(key):
    return {v: [int(sum(r["success"] for r in rows if r[key] == v)), int(sum(r[key] == v for r in rows))]
            for v in sorted({r[key] for r in rows})}


S_ = {"checkpoint": args.checkpoint, "mode": MODE, "episode_set": args.episode_set, "lidar_input": lidar_desc,
      "episodes": n, "timeout_s": timeout_s, "success_rate": float(succ.mean()), "outcomes": oc_counts,
      "success_by_category": by("category"), "success_by_group": by("group"),
      "min_clearance_m_mean_min": [float(np.mean([r["min_clearance_m"] for r in rows])), float(np.min([r["min_clearance_m"] for r in rows]))],
      "checks": {"max_start_placement_err_m": chk_start, "max_pole_placement_err_m": chk_poles},
      "timing_s": {"launch_and_setup": round(t_setup, 1), "episodes": round(t_eval, 1), "total": round(time.time() - t_start, 1)}}
json.dump(S_, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
print("[DIAG]", json.dumps({k: S_[k] for k in ("mode", "episode_set", "success_rate", "outcomes", "success_by_group", "checks")}), flush=True)
os._exit(0)
