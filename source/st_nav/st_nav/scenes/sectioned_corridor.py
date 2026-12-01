"""Scenario `sectioned_corridor`: straight corridor (1.5 m wide) with fixed walls and one predefined pole arrangement
per episode (st_nav.scenes.sectioned: templates, validation, sampler). Environment default: empty A | poles | empty B,
2.4 | 2.2 | 2.4 m (7.0 m); the 4-section 6.0 m corridor start | poles/empty | empty/poles | goal (NAV06-NAV13) is
selected by its section_lengths.

Env-local frame: the corridor is centred in the env cell, x along the corridor (towards the goal), y lateral (+ left);
env-local x = corridor-frame x - length / 2.

Runtime: st_nav.envs.sectioned_corridor_scene.SectionedCorridorScene (fixed pool of MAX_POLES kinematic pole bodies,
posed at every reset from the crng-keyed layout draw, unused poles parked below the floor). The layout comes from
CorridorSceneCfg.layout (LayoutCfg; default LAYOUT below); walls are derived from it.
"""
from __future__ import annotations

import math

from .sectioned.config import LayoutCfg
from .sectioned.geometry import MAX_POLES, boundary_walls  # noqa: F401

NAME = "sectioned_corridor"
HAS_BAFFLES = False
MOVING_OBSTACLES = ()
RUNTIME = "st_nav.envs.sectioned_corridor_scene:SectionedCorridorScene"
LAYOUT = LayoutCfg()
WALL_NAMES = ["wall_left", "wall_right", "wall_start", "wall_goal"]


def walls_env_local(cfg: LayoutCfg) -> list:
    """Wall specs (cx, cy, length, yaw) in the env-local frame (thickness cfg.wall_thickness)."""
    boxes, names = boundary_walls(cfg)
    assert names == WALL_NAMES
    out = []
    for cx, cy, hx, hy in boxes:
        if hx >= hy:
            out.append((float(cx - cfg.length / 2), float(cy), float(2 * hx), 0.0))
        else:
            out.append((float(cx - cfg.length / 2), float(cy), float(2 * hy), math.pi / 2))
    return out


def extent_env_local(cfg: LayoutCfg) -> list:
    """[x0, x1, y0, y1] of the outer wall faces, env-local."""
    th = cfg.wall_thickness
    return [-cfg.length / 2 - th, cfg.length / 2 + th, -cfg.width / 2 - th, cfg.width / 2 + th]


WALLS = walls_env_local(LAYOUT)
