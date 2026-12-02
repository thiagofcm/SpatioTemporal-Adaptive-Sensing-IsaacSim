"""Frozen navigation policy of the sectioned corridor (7.0 m; NAV18 and later), for the sensing experiments (TMP04+).

Sectioned-corridor counterpart of AdaptiveSensing/common/nav_policy.py (which stays unchanged for TMP02 / STS02):
`nav_run_cfgs_sec7m` resolves the navigation run's settings from the run itself, as the sectioned evaluators do
(Navigation/scripts/dense/evaluate_dense.py, AdaptiveSensing/scripts/temporal/evaluate_fixed_rate_sectioned.py):

  * env config: the run's own task (X.task_cfgs(run_exp["task"]), e.g. STNav-TB4-SectionedCorridor-Lidar3D-v0) with
    the run's env overrides (config.yaml env + --set env);
  * agent config: the copied CNN pipeline of the run's LiDAR grid (15 columns -> Navigation/training/dense, 5 ->
    sparse, 4 / 3 / 2 -> sparse4 / sparse3 / sparse2) with the run's agent overrides except seed / max_iterations.

The generic functions are imported unchanged from nav_policy.py: `load_nav_policy` (RSL-RL runner load + frozen
inference policy) and `nav_contract_mismatches` (env settings that define the navigation policy's input).
"""
from __future__ import annotations

import importlib
import os

from AdaptiveSensing.common.nav_policy import NAV_CONTRACT, load_nav_policy, nav_contract_mismatches  # noqa: F401

AGENTS = {15: ("dense", "NavDenseCNNPPORunnerCfg"), 5: ("sparse", "NavSparseCNNPPORunnerCfg"),   # grid columns -> pipeline
          4: ("sparse4", "NavSparse4CNNPPORunnerCfg"), 3: ("sparse3", "NavSparse3CNNPPORunnerCfg"),
          2: ("sparse2", "NavSparse2CNNPPORunnerCfg")}


def nav_run_cfgs_sec7m(checkpoint: str, device):
    """(RSL-RL agent cfg, run config dict, env cfg of the run) of a sectioned-corridor navigation checkpoint; same
    return values as nav_policy.nav_run_cfgs."""
    from importlib.metadata import version

    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from tools import experiments as X

    run_dir = os.path.dirname(os.path.abspath(checkpoint))
    run_exp = X.yaml.safe_load(open(os.path.join(run_dir, "params", "config.yaml")))
    run_env = {**X.flatten(run_exp.get("env") or {}), **((run_exp.get("set") or {}).get("env") or {})}
    run_agent = {**X.flatten(run_exp.get("agent") or {}), **((run_exp.get("set") or {}).get("agent") or {})}
    nav_env_cfg, _ = X.task_cfgs(run_exp["task"])
    X.apply_overrides(nav_env_cfg, run_env, "env")
    cols = int(nav_env_cfg.lidar3d.cols)
    if cols not in AGENTS:
        raise SystemExit(f"{checkpoint}: no navigation pipeline for a {cols}-column LiDAR grid (known: {sorted(AGENTS)})")
    mode, cls = AGENTS[cols]
    agent = getattr(importlib.import_module(f"Navigation.training.{mode}.agent_cfg_{mode}"), cls)()
    X.apply_overrides(agent, {k: v for k, v in run_agent.items() if k not in ("seed", "max_iterations")}, "agent")
    agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
    agent.device = str(device)
    return agent, run_exp, nav_env_cfg
