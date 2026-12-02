"""Warm-start helpers shared by the dense / sparse training scripts (rsl-rl OnPolicyRunner, Gaussian actor).

* set_action_std: overwrite selected entries of the actor's action standard deviation after loading a checkpoint
  (config init_from.action_std: one value per action, null = keep the loaded value).
* log_action_std: TensorBoard scalars Policy/std_<action> per action dimension every iteration (rsl-rl only logs the
  mean over the dimensions as Policy/mean_std).
"""
from __future__ import annotations

import torch

ACTION_NAMES = ("linear_v", "angular_w")


def _std_param(runner):
    dist = runner.alg.actor.distribution
    if getattr(dist, "std_param", None) is not None:
        return dist.std_param, False
    if getattr(dist, "log_std_param", None) is not None:
        return dist.log_std_param, True
    raise RuntimeError("actor distribution has neither std_param nor log_std_param")


def current_action_std(runner) -> list:
    p, is_log = _std_param(runner)
    v = p.detach()
    return (torch.exp(v) if is_log else v).cpu().tolist()


def set_action_std(runner, values) -> tuple:
    """values: sequence with one entry per action (None = keep). Returns (std before, std after)."""
    p, is_log = _std_param(runner)
    before = current_action_std(runner)
    if len(values) != p.numel():
        raise ValueError(f"init_from.action_std: {len(values)} values for {p.numel()} actions")
    with torch.no_grad():
        for i, v in enumerate(values):
            if v is None:
                continue
            if float(v) <= 0:
                raise ValueError("init_from.action_std: values must be > 0")
            p[i] = torch.log(torch.tensor(float(v))) if is_log else float(v)
    return before, current_action_std(runner)


def log_action_std(runner, names=ACTION_NAMES):
    """Wrap runner.logger.log to add Policy/std_<name> per action dimension."""
    lg = runner.logger
    orig = lg.log

    def log(*args, **kw):
        orig(*args, **kw)
        std, it = kw.get("action_std"), kw.get("it")
        if lg.writer is None or std is None or it is None:
            return
        s = std.detach()
        s = s.reshape(-1, s.shape[-1]).mean(0) if s.dim() > 1 else s
        for i, nm in enumerate(names[:s.numel()]):
            lg.writer.add_scalar(f"Policy/std_{nm}", float(s[i]), it)

    lg.log = log
