"""Frozen NAV05 navigation policy: the settings of its training run and the frozen inference policy, shared by every
sensing approach (temporal TMP, spatiotemporal STS). Navigation infrastructure only; no sensing algorithm. Moved
unchanged from AdaptiveSensing/training/temporal/temporal_sensing.py (2026-11-26).
"""
from __future__ import annotations

NAV_CONTRACT = ("sensor", "obs_layout", "lidar3d", "goal_distance_norm", "v_max", "w_max", "decimation", "sim.dt")


def _get(cfg, path):
    for p in path.split("."):
        cfg = getattr(cfg, p)
    return cfg.to_dict() if hasattr(cfg, "to_dict") else cfg


def nav_contract_mismatches(train_cfg, nav_cfg) -> list[str]:
    """Env settings that define NAV05's input (sensor, image layout, normalizations, timing) that differ."""
    return [k for k in NAV_CONTRACT if _get(train_cfg, k) != _get(nav_cfg, k)]


def nav_run_cfgs(checkpoint: str, device):
    """Settings of the navigation checkpoint's training run, resolved as in TMP01 / evaluate_3d.py: (RSL-RL agent cfg,
    run config dict, env cfg of the run). The agent cfg also gives the env wrapper's clip_actions."""
    import os
    from importlib.metadata import version

    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from st_nav.tasks.nav2d.agents.rsl_rl_ppo_cnn_cfg import CorridorNavCNNPPORunnerCfg
    from st_nav.tasks.nav2d.corridor_env_lidar3d_cfg import CorridorNavLidar3DEnvCfg
    from tools import experiments as X

    run_dir = os.path.dirname(os.path.abspath(checkpoint))
    run_exp = X.yaml.safe_load(open(os.path.join(run_dir, "params", "config.yaml")))
    run_env = {**X.flatten(run_exp.get("env") or {}), **((run_exp.get("set") or {}).get("env") or {})}
    run_agent = {**X.flatten(run_exp.get("agent") or {}), **((run_exp.get("set") or {}).get("agent") or {})}
    nav_env_cfg = CorridorNavLidar3DEnvCfg()
    X.apply_overrides(nav_env_cfg, run_env, "env")
    agent = CorridorNavCNNPPORunnerCfg()
    X.apply_overrides(agent, {k: v for k, v in run_agent.items() if k not in ("seed", "max_iterations")}, "agent")
    agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
    agent.device = str(device)
    return agent, run_exp, nav_env_cfg


def load_nav_policy(env, agent_cfg, checkpoint: str, device):
    """Frozen navigation policy (OnPolicyRunner.load + get_inference_policy, as TMP01); no parameter needs grad."""
    from rsl_rl.runners import OnPolicyRunner

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=str(device))
    runner.load(checkpoint, map_location=str(device))
    policy = runner.get_inference_policy(device=str(device))
    policy.eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    runner.alg.storage = None                     # NAV05's rollout storage is never used
    return policy
