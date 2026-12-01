"""Evaluation protocols of the sectioned corridor (shared by every policy evaluated on it, e.g. the dense and sparse
3D-LiDAR navigation policies), Kit-free.

sec_c120: 120 episodes = every active structural configuration (12: zigzag / diagonal / triangle variants x 2 section
orders) x 10 episodes, in a fixed order (episode i -> configuration i // 10). Start lateral position / yaw and goal
lateral position of episode i are the layout sampler's draws for the key crng.key(PROTOCOL_SEED, i), i.e. from the
training distribution, fixed once and for all. LiDAR noise: keyed by the env seed (--seed, default 42) per episode,
acquisition tick and ray. Every policy evaluated under the same protocol and seed sees identical episodes.
"""
from __future__ import annotations

import torch

from st_nav import crng
from st_nav.scenes.sectioned.config import LayoutCfg
from st_nav.scenes.sectioned.geometry import enumerate_keys, sample_episodes

PROTOCOLS = {"sec_c120": {"per_config": 10, "seed": 5000, "timeout_s": 50.0}}


def protocol_episodes(layout: LayoutCfg, name: str = "sec_c120") -> list:
    """[{index, layout_id, family, variant, order, start: (x, y, yaw), goal: (x, y)}] in the corridor frame."""
    pr = PROTOCOLS[name]
    keys = enumerate_keys(layout)
    n = len(keys) * pr["per_config"]
    d = sample_episodes(layout, crng.key(int(pr["seed"]), torch.arange(n, dtype=torch.int64)))
    out = []
    for i in range(n):
        k = keys[i // pr["per_config"]]
        out.append({"index": i, "layout_id": k.id, "family": k.family, "variant": k.variant, "order": k.order,
                    "start": tuple(round(float(v), 6) for v in d["start"][i]),
                    "goal": tuple(round(float(v), 6) for v in d["goal"][i])})
    return out


def layout_episodes(episodes: list) -> tuple:
    """Protocol episodes -> the env's per-env override (SectionedLayoutEnvCfg.episodes)."""
    return tuple((e["layout_id"], *e["start"], *e["goal"]) for e in episodes)
