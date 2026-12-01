"""Smoke test of the dense / sparse navigation setups in the simulator (one mode per process).

    isaacrun -g <gpu> -- python tests/sim/nav_dense_sparse_smoke.py --headless --mode dense|sparse|sparse4|sparse3|sparse2

N1 observation: {"policy": (N, 7), "lidar": (N, 1, 10, cols)}; every pixel is one acquired ray (ray i -> cell
   (grid_row[i], grid_col[i]), bijective, no filled cells), image == the env's normalized scan, no-return rays = 1
N2 model on real observations: the mode's agent config builds actor / critic through the RSL-RL runner (the same path
   as training), forward passes are finite, the actor's deterministic actions drive the env for 20 steps
Training, PPO updates, checkpoint save / load and evaluation are exercised by the train / evaluate scripts themselves.
"""
import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
p = argparse.ArgumentParser()
p.add_argument("--mode", choices=("dense", "sparse", "sparse4", "sparse3", "sparse2"), required=True)
p.add_argument("--num_envs", type=int, default=32)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

from importlib.metadata import version  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import st_nav.tasks.nav2d  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from tools import experiments as X  # noqa: E402

CONFIG = {"dense": "Navigation/configs_3d/NAV06_sectioned_lidar3d-dense15x10_cnn.yaml",
          "sparse": "Navigation/configs_3d/NAV07_sectioned_lidar3d-sparse5x10_cnn.yaml",
          "sparse4": "Navigation/configs_3d/NAV23_sectioned7m-pstart_lidar3d-sparse4x10_cnn.yaml",
          "sparse3": "Navigation/configs_3d/NAV22_sectioned7m-pstart_lidar3d-sparse3x10_cnn.yaml",
          "sparse2": "Navigation/configs_3d/NAV24_sectioned7m-pstart_lidar3d-sparse2x10_cnn.yaml"}[args.mode]
import importlib  # noqa: E402
_cls = {"dense": "NavDenseCNNPPORunnerCfg", "sparse": "NavSparseCNNPPORunnerCfg"}.get(
    args.mode, f"NavSparse{args.mode[-1]}CNNPPORunnerCfg")
AgentCfg = getattr(importlib.import_module(f"Navigation.training.{args.mode}.agent_cfg_{args.mode}"), _cls)
exp = X.load_config(os.path.join(ROOT, CONFIG))
cfg, _ = X.task_cfgs(exp["task"])
X.apply_overrides(cfg, exp["env"], "env")
cfg.scene.num_envs, cfg.sim.device = args.num_envs, args.device
genv = gym.make(exp["task"], cfg=cfg)
u = genv.unwrapped
N, dev = u.num_envs, u.device
checks = {}


def ok(name, cond, detail=None):
    checks[name] = {"pass": bool(cond), "detail": detail}
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {json.dumps(detail, default=str) if detail is not None else ''}", flush=True)


rows, cols = int(cfg.lidar3d.rows), int(cfg.lidar3d.cols)
agent = AgentCfg()
X.apply_overrides(agent, exp["agent"], "agent")
agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
agent.device = args.device
env = RslRlVecEnvWrapper(genv, clip_actions=agent.clip_actions)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=args.device)
obs = env.get_observations()
lc = u.corr.lidar.cfg
cells = sorted(zip(lc.grid_row, lc.grid_col))
bij = cells == [(r, c) for r in range(rows) for c in range(cols)] and len(set(cells)) == lc.num_rays == rows * cols
img = obs["lidar"].reshape(N, -1)
same = torch.equal(img[:, u._img_idx], u.scan) and torch.equal(u.lidar_block(obs), u.scan)
noret = (u.scan_clean >= 1.0 - 1e-6)
ok("N1_observation_shapes", tuple(obs["lidar"].shape) == (N, 1, rows, cols) and tuple(obs["policy"].shape) == (N, 7),
   {"lidar": list(obs["lidar"].shape), "policy": list(obs["policy"].shape)})
ok("N1_pixel_is_one_acquired_ray", bij and same and lc.num_rays == img.shape[1],
   {"rays": lc.num_rays, "pixels": img.shape[1], "bijective": bij, "image_equals_scan": same,
    "no_return_rays_equal_1": bool((u.scan[noret] == 1.0).all()), "range_min_max": [float(img.min()), float(img.max())]})
actor, critic = runner.alg.actor, runner.alg.critic
enc = actor.cnns["lidar"]
pc = {"actor": sum(p.numel() for p in actor.parameters()), "critic": sum(p.numel() for p in critic.parameters()),
      "encoder": sum(p.numel() for p in enc.parameters())}
ok("N2_model_built_from_agent_config", type(enc).__name__ == f"{args.mode.capitalize()}RangeEncoder"
   and actor.cnn_latent_dim == 128, {"encoder": type(enc).__name__, "feature_map": enc.feature_map, "params": pc})
policy = runner.get_inference_policy(device=args.device)
fin, amax = True, 0.0
with torch.inference_mode():
    for k in range(20):
        a = policy(obs)
        v = critic(obs)
        fin &= bool(torch.isfinite(a).all() and torch.isfinite(v).all())
        amax = max(amax, float(a.abs().max()))
        obs, _, _, _ = env.step(a)
ok("N2_forward_and_actions", fin and tuple(a.shape) == (N, 2), {"action_shape": list(a.shape), "max_abs_action": amax})
res = {"mode": args.mode, "checks": checks, "all_pass": all(c["pass"] for c in checks.values()), "params": pc}
out = os.path.join(ROOT, "tests", "sim", "results", "nav_dense_sparse")
os.makedirs(out, exist_ok=True)
json.dump(res, open(os.path.join(out, f"smoke_{args.mode}.json"), "w"), indent=1, default=str)
print("ALL PASS" if res["all_pass"] else "SOME CHECKS FAILED", flush=True)
os._exit(0)
