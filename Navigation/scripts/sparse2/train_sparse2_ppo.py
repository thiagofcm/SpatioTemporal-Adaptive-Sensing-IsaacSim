"""Sparse 3D-LiDAR navigation (2 x 10 range image): PPO training of the sparse CNN policy (RSL-RL OnPolicyRunner) from
a 3D experiment config (NAV07). Copied from Navigation/scripts/train_3d.py (unchanged) and made self-contained for
this experiment: the agent config is Navigation/training/sparse2/agent_cfg_sparse2.py (not the task's registered CNN agent),
and the env must use the 2-column sparse grid (2 columns x 10 rows). Copy of Navigation/scripts/sparse/train_sparse_ppo.py
(spatial-resolution study); no dependency on the other experiments' files.

    isaacrun -g <gpu> -- python Navigation/scripts/sparse2/train_sparse2_ppo.py --headless --config Navigation/configs_3d/<ID>.yaml
        [--set agent.max_iterations=3 --set env.scene.num_envs=256 ...] [--run_tag <tag>] [--out_root <dir>]
        [--init_from <checkpoint> [--resume]]

Initialization (as train_3d.py): training starts from scratch unless `init_from` (config) or --init_from is given:
weights = actor / critic weights incl. normalizer and action std, fresh optimizer; resume = also optimizer state,
iteration counter and learning rate. Loading is strict and every tensor is compared with the checkpoint.

Output: Navigation/runs_3d/<ID>/<date>_<run_name>[_<tag>]/  TensorBoard events, model_*.pt,
    params/env.yaml, params/agent.yaml (resolved), params/config.yaml (YAML + --set), params/run_info.json,
    params/layout.json (sectioned corridor layout as resolved by the env: regions, categories, layout sampling),
    params/model.txt (actor / critic structure and parameter counts)
"""
import argparse
import json
import os
import socket
import sys
import time
from datetime import datetime

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))   # repo root
from tools import experiments as X  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", required=True, help="3D experiment YAML (Navigation/configs_3d/<ID>.yaml)")
p.add_argument("--set", action="append", default=[], metavar="SECTION.PATH=VALUE",
               help="override, e.g. --set agent.seed=43 --set env.scene.num_envs=1024 (applied after the YAML)")
p.add_argument("--run_tag", default=None, help="suffix of the run folder name (e.g. smoke)")
p.add_argument("--out_root", default=None, help="parent folder of the run folder (default Navigation/runs_3d/<ID>)")
p.add_argument("--init_from", default=None, metavar="CHECKPOINT",
               help="start from this checkpoint's weights (overrides the config's init_from)")
p.add_argument("--resume", action="store_true", help="with --init_from: also restore optimizer, iteration and learning rate")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
exp = X.load_config(args.config)
if exp["sweep"]:
    raise SystemExit("this config has a sweep: section; run one member per call with --set")
sets = X.parse_set(args.set)
init = dict(exp.get("init_from") or {})
if args.init_from:
    init = {"checkpoint": args.init_from, "mode": "resume" if args.resume else "weights"}
elif args.resume:
    raise SystemExit("--resume needs --init_from <checkpoint>")
if init:
    init.setdefault("mode", "weights")
    if init["mode"] not in ("weights", "resume") or not init.get("checkpoint"):
        raise SystemExit(f"init_from must be {{checkpoint: <path>, mode: weights | resume}}, got {init}")
    ck = init["checkpoint"]
    init["checkpoint_abs"] = os.path.abspath(ck if os.path.exists(ck) else os.path.join(X.REPO_ROOT, ck))  # cwd or repo
    if not os.path.isfile(init["checkpoint_abs"]):
        raise SystemExit(f"init_from checkpoint not found: {ck}")
app = AppLauncher(args).app

from importlib.metadata import version  # noqa: E402

import gymnasium as gym  # noqa: E402
import hashlib  # noqa: E402

import torch  # noqa: E402

import st_nav.tasks.nav2d  # noqa: E402,F401  (registers the navigation Gym tasks)
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from Navigation.training.sparse2.agent_cfg_sparse2 import NavSparse2CNNPPORunnerCfg  # noqa: E402
from Navigation.training import warmstart as W  # noqa: E402

GRID = (10, 2)                                  # rows, cols of the 2-column sparse sensor
TAG = "TRAIN-SPARSE2"

exp_id, task = exp["exp_id"], exp["task"]
if "Lidar3D" not in task:
    raise SystemExit(f"train_sparse2_ppo.py is for the 3D-LiDAR tasks, got {task}")
env_cfg, _ = X.task_cfgs(task)                       # env config of the task; agent: this experiment's own config
agent = NavSparse2CNNPPORunnerCfg()
for section, cfg_obj in (("env", env_cfg), ("agent", agent)):
    X.apply_overrides(cfg_obj, exp[section], section)
    X.apply_overrides(cfg_obj, sets[section], section)
if env_cfg.sensor != "lidar3d" or env_cfg.obs_layout != "image":
    raise SystemExit("train_sparse2_ppo.py expects env.sensor = lidar3d and env.obs_layout = image")
if (int(env_cfg.lidar3d.rows), int(env_cfg.lidar3d.cols)) != GRID or env_cfg.lidar3d.ray_table or env_cfg.lidar3d.azimuths_deg:
    raise SystemExit(f"train_sparse2_ppo.py expects the 2-column sparse grid {GRID[1]} x {GRID[0]} (lidar3d.cols / rows), got "
                     f"{env_cfg.lidar3d.cols} x {env_cfg.lidar3d.rows}")
agent.device = args.device
env_cfg.seed = agent.seed
env_cfg.sim.device = args.device
agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))   # strips legacy model fields (rsl-rl 5)
run_name = exp.get("run_name") or f"ppo_cnn_sparse2_n{env_cfg.scene.num_envs}_s{agent.seed}"
run_name += f"_{args.run_tag}" if args.run_tag else ""
root = args.out_root or str(X.paths_3d(exp_id)["runs"])
log_dir = os.path.join(root, f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{run_name}")
env_cfg.log_dir = log_dir
print(f"[{TAG}] {exp_id} task {task} -> {log_dir}", flush=True)
t0 = time.time()
env = gym.make(task, cfg=env_cfg)
env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=log_dir, device=agent.device)
if init:
    resume = init["mode"] == "resume"
    try:
        runner.load(init["checkpoint_abs"], load_cfg={"actor": True, "critic": True, "optimizer": resume,
                                                      "iteration": resume}, strict=True, map_location=agent.device)
    except RuntimeError as e:
        raise SystemExit(f"init_from: the checkpoint does not match this network (same ray grid, features and sizes "
                         f"needed):\n{e}")
    ck = torch.load(init["checkpoint_abs"], map_location=agent.device, weights_only=False)
    n_t, same = 0, True
    for key, m in (("actor_state_dict", runner.alg.actor), ("critic_state_dict", runner.alg.critic)):
        sd = m.state_dict()
        same &= sd.keys() == ck[key].keys()
        for k, v in ck[key].items():
            n_t += 1
            same &= bool(torch.equal(sd[k], v.to(sd[k].device)))
    if not same:
        raise SystemExit("init_from: loaded parameters differ from the checkpoint")
    if resume:
        runner.alg.learning_rate = float(runner.alg.optimizer.param_groups[0]["lr"])
    with open(init["checkpoint_abs"], "rb") as fh:
        init["sha256"] = hashlib.sha256(fh.read()).hexdigest()
    init.update(source_iteration=int(ck.get("iter", -1)), tensors_loaded=n_t, tensors_identical=True,
                start_iteration=int(runner.current_learning_iteration), learning_rate_start=float(runner.alg.learning_rate))
    print(f"[{TAG}] init_from ({init['mode']}): {init['checkpoint']} (iteration {init['source_iteration']}); "
          f"{n_t} tensors loaded, identical to the checkpoint; start iteration {init['start_iteration']}, "
          f"learning rate {init['learning_rate_start']:.3g}", flush=True)
    if init.get("action_std") is not None:                        # e.g. [0.5, null]: reset the linear-velocity std
        std_before, std_after = W.set_action_std(runner, init["action_std"])
        init.update(action_std_loaded=std_before, action_std_start=std_after)
        print(f"[{TAG}] init_from: action std {std_before} -> {std_after}", flush=True)
if exp.get("action_std_init") is not None:                       # from scratch: initial std per action
    if init:
        raise SystemExit("action_std_init is for runs from scratch; use init_from.action_std with init_from")
    _std0 = W.current_action_std(runner)
    _, _std1 = W.set_action_std(runner, exp["action_std_init"])
    print(f"[{TAG}] action_std_init: action std {_std0} -> {_std1}", flush=True)
W.log_action_std(runner)                                          # Policy/std_linear_v, Policy/std_angular_w
dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
_corr = getattr(env.unwrapped, "corr", None)
if getattr(_corr, "layout", None) is not None:                  # sectioned corridor: the layout as resolved by the env
    with open(os.path.join(log_dir, "params", "layout.json"), "w") as f:   # (corridor-dependent defaults filled in)
        json.dump({**_corr.layout.to_dict(), "cfg_digest": _corr.layout.digest()}, f, indent=1)
dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent)
with open(os.path.join(log_dir, "params", "config.yaml"), "w") as f:
    X.yaml.safe_dump({"source": os.path.relpath(os.path.abspath(args.config), X.REPO_ROOT), **exp,
                      "init_from": {k: init[k] for k in ("checkpoint", "mode", "action_std") if k in init} if init else None,
                      "set": {s: v for s, v in sets.items() if v}}, f, sort_keys=False)
with open(os.path.join(log_dir, "params", "model.txt"), "w") as f:
    for name, m in (("actor", runner.alg.actor), ("critic", runner.alg.critic)):
        f.write(f"{name}: {sum(p.numel() for p in m.parameters())} parameters\n{m}\n\n")
with open(os.path.join(log_dir, "params", "run_info.json"), "w") as f:
    json.dump({"exp_id": exp_id, "task": task, "run_name": run_name, "command": sys.argv, "host": socket.gethostname(),
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "repo": X.git_state(X.REPO_ROOT),
               "init_from": init or None, "action_std_start": W.current_action_std(runner),
               "versions": {k: version(k) for k in ("rsl-rl-lib", "torch", "isaaclab")}}, f, indent=1)
print(f"[{TAG}] setup {time.time() - t0:.0f} s; starting {agent.max_iterations} iterations", flush=True)
t1 = time.time()
runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=True)
print(f"[{TAG}] training time {time.time() - t1:.0f} s", flush=True)
os._exit(0)
