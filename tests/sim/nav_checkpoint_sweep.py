"""Deterministic evaluation of every saved checkpoint of a 3D-LiDAR navigation run under its evaluation protocol, with
the policy's RAW (pre-clip) mean actions recorded (training logs only the clipped behaviour and the mean std).

    isaacrun -g <gpu> -- python tests/sim/nav_checkpoint_sweep.py --headless --run <run_dir> [--every 100]

Protocols (identical episodes to the official evaluations: episode seeds are reset to episode 1 before every
checkpoint, so layouts / obstacles / LiDAR noise do not change between checkpoints):
  NAV04 (static S-corridor)   ref_static_c10: 100 episodes, as Navigation/scripts/evaluate_3d.py
  NAV05 (dynamic S-corridor)  ref_chase_c10:  100 episodes, as evaluate_3d.py
  sectioned corridor: sec_c120 (4 sections, NAV06-NAV13) / sec3_c120 (3 sections): 120 episodes, as Navigation/scripts/{dense,sparse}/
Per checkpoint (first episode of every env, steps while the episode runs): success / outcomes, net progress, and
action statistics: raw mean |mu_v|, |mu_w|, fraction of steps with |mu_w| > 1 (beyond the clip), steering-sign flips
per step of the clipped action, mean |clipped w action|, mean clipped v action.
Writes <out>/<exp_id>.json.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

from isaaclab.app import AppLauncher

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools import experiments as X  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--every", type=int, default=100)
p.add_argument("--min_iter", type=int, default=0, help="skip checkpoints before this iteration")
p.add_argument("--out", default=os.path.join(ROOT, "tests", "sim", "results", "nav_std_investigation"))
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

from importlib.metadata import version  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import st_nav.tasks.nav2d  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from st_nav.scenes import corridor_static_random as S  # noqa: E402
from st_nav.tasks.nav2d.corridor_env import OUTCOME_NAMES  # noqa: E402

run = os.path.abspath(args.run)
exp = X.yaml.safe_load(open(os.path.join(run, "params", "config.yaml")))
exp_id, task = exp["exp_id"], exp["task"]
run_env = {**X.flatten(exp.get("env") or {}), **((exp.get("set") or {}).get("env") or {})}
run_agent = {**X.flatten(exp.get("agent") or {}), **((exp.get("set") or {}).get("agent") or {})}
cfg, agent = X.task_cfgs(task)
X.apply_overrides(cfg, run_env, "env")
sectioned = cfg.scene_name == "sectioned_corridor"
if sectioned:                                                    # sec_c120 (Navigation/evaluation/sectioned_protocol.py)
    from Navigation.evaluation.sectioned_protocol import PROTOCOLS, default_protocol, layout_episodes, protocol_episodes
    protocol = default_protocol(cfg.layout.to_layout_cfg())        # sec3p_c180 (3 sections) / sec_c120 (4)
    eps = protocol_episodes(cfg.layout.to_layout_cfg(), protocol)
    cfg.layout.episodes = layout_episodes(eps)
    n, timeout = len(eps), PROTOCOLS[protocol]["timeout_s"]
    import importlib
    AGENTS = {15: ("dense", "NavDenseCNNPPORunnerCfg"), 5: ("sparse", "NavSparseCNNPPORunnerCfg"),   # grid columns -> pipeline
              4: ("sparse4", "NavSparse4CNNPPORunnerCfg"), 3: ("sparse3", "NavSparse3CNNPPORunnerCfg"),
              2: ("sparse2", "NavSparse2CNNPPORunnerCfg")}
    if int(cfg.lidar3d.cols) not in AGENTS:
        raise SystemExit(f"no agent pipeline for a {cfg.lidar3d.cols}-column grid (known: {sorted(AGENTS)})")
    mode, cls = AGENTS[int(cfg.lidar3d.cols)]
    agent = getattr(importlib.import_module(f"Navigation.training.{mode}.agent_cfg_{mode}"), cls)()
else:                                                            # ref_static_c10 / ref_chase_c10 (evaluate_3d.py)
    dynamic = cfg.scene_name != "corridor_static_random"
    protocol = "ref_chase_c10" if dynamic else "ref_static_c10"
    n, timeout = 100, 70.0

    def reference_start_pose(seed):
        rng = np.random.default_rng(seed)
        i = int(rng.integers(len(S.START_POSE_LIST)))
        dyaw = float(rng.uniform(-S.START_YAW_NOISE, S.START_YAW_NOISE))
        return (*S.START_POSE_LIST[i], (S.START_YAW_CENTER + dyaw + math.pi) % (2 * math.pi) - math.pi)
    if not dynamic:
        cfg.bank_seed, cfg.bank_size = 3000, n
        cfg.bank_assignment, cfg.offsets_from_bank = "sequential", True
    cfg.start_poses = tuple(reference_start_pose(4000 + i) for i in range(n))
    cfg.goals = ((-2.0, -2.0),)
cfg.scene.num_envs, cfg.sim.device, cfg.seed, cfg.episode_length_s = n, args.device, 42, timeout
genv = gym.make(task, cfg=cfg)
X.apply_overrides(agent, {k: v for k, v in run_agent.items() if k not in ("seed", "max_iterations")}, "agent")
agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
agent.device = args.device
env = RslRlVecEnvWrapper(genv, clip_actions=agent.clip_actions)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=args.device)
u = genv.unwrapped
corr, dev = u.corr, u.device
cks = sorted(glob.glob(os.path.join(run, "model_*.pt")), key=lambda q: int(re.search(r"model_(\d+)", q).group(1)))
cks = [c for c in cks if int(re.search(r"model_(\d+)", c).group(1)) % args.every == 0 or c == cks[-1]]
cks = [c for c in cks if int(re.search(r"model_(\d+)", c).group(1)) >= args.min_iter]
results = []
for ck in cks:
    it = int(re.search(r"model_(\d+)", ck).group(1))
    runner.load(ck)
    policy = runner.get_inference_policy(device=dev)
    std = runner.alg.actor.distribution.std_param.detach().cpu().tolist() if hasattr(runner.alg.actor.distribution, "std_param") else None
    with torch.inference_mode():
        corr.episode_count.zero_()                                 # every checkpoint: episode 1 of every env (same seeds)
        obs, _ = genv.reset()
        obs = env.get_observations()
        d0 = corr.goal_distance().clone()
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        outcome = torch.zeros(n, dtype=torch.long, device=dev)
        dfin = d0.clone()
        mu_all, a_all, alive_all = [], [], []
        for k in range(int(u.max_episode_length) + 2):
            mu = policy(obs)
            a = torch.clamp(mu, -1.0, 1.0)
            alive = ~done
            mu_all.append(mu.clone()); a_all.append(a.clone()); alive_all.append(alive.clone())
            obs, rew, dones, ext = env.step(mu)
            d = dones.bool()
            new = d & alive
            if new.any():
                outcome[new] = ext["outcome"][new]
                dfin[new] = u._goal_dist[new]                     # goal distance at the end of the step (before auto-reset)
                done |= new
            if bool(done.all()):
                break
    MU, AA, AL = torch.stack(mu_all), torch.stack(a_all), torch.stack(alive_all)          # (T, N, 2), (T, N)
    m = AL
    muv, muw = MU[..., 0][m].abs(), MU[..., 1][m].abs()
    aw = AA[..., 1]
    sgn = torch.sign(aw) * (aw.abs() > 0.05)
    flip = ((sgn[1:] * sgn[:-1]) < 0) & AL[1:] & AL[:-1]
    oc = {nm: int((outcome == code).sum()) for code, nm in OUTCOME_NAMES.items()}
    r = {"iteration": it, "std": std, "success": float((outcome == 1).float().mean()), "outcomes": oc,
         "progress_m": float((d0 - dfin).mean()),
         "raw_abs_mu_v": float(muv.mean()), "raw_abs_mu_w": float(muw.mean()), "raw_mu_w_median": float(muw.median()),
         "frac_raw_mu_w_gt1": float((muw > 1).float().mean()), "frac_raw_mu_v_gt1": float((muv > 1).float().mean()),
         "clipped_abs_w": float(AA[..., 1][m].abs().mean()), "clipped_v": float(AA[..., 0][m].mean()),
         "steer_flips_per_step": float(flip.sum() / (AL[1:] & AL[:-1]).sum())}
    results.append(r)
    print(f"[SWEEP] {exp_id[:5]} it {it:5d} std {['%.2f' % s for s in std] if std else None} success {r['success']:.2f} "
          f"progress {r['progress_m']:.2f} m | raw |mu_w| {r['raw_abs_mu_w']:.2f} (>1: {r['frac_raw_mu_w_gt1']:.0%}) "
          f"| flips {r['steer_flips_per_step']:.2f} | clipped v {r['clipped_v']:.2f}", flush=True)
os.makedirs(args.out, exist_ok=True)
json.dump({"exp_id": exp_id, "run": os.path.relpath(run, ROOT), "protocol": protocol, "episodes": n, "results": results},
          open(os.path.join(args.out, f"{exp_id[:5]}.json"), "w"), indent=1)
os._exit(0)
