"""Structural layout -> explicit geometry, enumeration of the structural configurations and per-episode sampling.

A structural configuration (LayoutKey) is (order, family, variant): which intermediate section holds the poles, and
which predefined arrangement. Walls are fixed (four boundary walls). Geometry: axis-aligned boxes [cx, cy, hx, hy]
and poles [x, y, r] in the corridor frame (config.py).

Per-episode sampling (sample_episodes) is a pure function of an episode seed, with st_nav.crng counter-based keys (the
same scheme as the obstacle / LiDAR-noise streams of the env), so a (seed, env, episode) always gives the same layout,
start and goal; dense and sparse policies evaluated on the same seeds see identical episodes.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from st_nav import crng

from .config import ORDERS, LayoutCfg
from .templates import FAMILIES, all_variants, variants

LAYOUT_STREAM = 3      # crng stream id after the episode seed (OBSTACLES = 1, LIDAR_NOISE = 2); move to crng at integration
MAX_POLES = max(len(f["points"]) for f in FAMILIES.values())


@dataclass(frozen=True)
class LayoutKey:
    order: str              # "poles_first" | "poles_second"
    family: str
    variant: str

    @property
    def id(self) -> str:
        return f"{self.family}-{self.variant}_{self.order}"

    @property
    def pole_section(self) -> int:
        return 1 if self.order == "poles_first" else 2


@dataclass
class Geometry:
    cfg: LayoutCfg
    key: LayoutKey
    boxes: np.ndarray        # (4, 4) boundary walls
    box_names: list
    poles: np.ndarray        # (P, 3)


def boundary_walls(cfg: LayoutCfg):
    L, W, th = cfg.length, cfg.width, cfg.wall_thickness
    boxes = np.array([(L / 2, W / 2 + th / 2, L / 2 + th, th / 2), (L / 2, -W / 2 - th / 2, L / 2 + th, th / 2),
                      (-th / 2, 0.0, th / 2, W / 2 + th), (L + th / 2, 0.0, th / 2, W / 2 + th)])
    return boxes, ["wall_left", "wall_right", "wall_start", "wall_goal"]


def pole_section_center(cfg: LayoutCfg, order: str) -> float:
    x0, x1 = cfg.section_bounds[1 if order == "poles_first" else 2]
    return (x0 + x1) / 2


def build_geometry(key: LayoutKey, cfg: LayoutCfg, points: np.ndarray | None = None) -> Geometry:
    """Geometry of a structural configuration. points: optional (P, 2) override of the template (design studies)."""
    boxes, names = boundary_walls(cfg)
    p = variants(key.family)[key.variant] if points is None else np.asarray(points, float)
    p = p + np.array([pole_section_center(cfg, key.order), 0.0])
    poles = np.concatenate([p, np.full((len(p), 1), cfg.pole_radius)], 1)
    return Geometry(cfg, key, boxes, names, poles)


def enumerate_keys(cfg: LayoutCfg) -> list:
    """Every structural configuration with non-zero probability under cfg.family_probs, fixed order."""
    probs = dict(cfg.family_probs)
    return [LayoutKey(o, f, v) for f, v, _ in all_variants() if probs.get(f, 0.0) > 0 for o in ORDERS]


def key_probabilities(cfg: LayoutCfg) -> dict:
    """Probability of every structural configuration: P(family) * 1/(#variants) * P(order)."""
    probs = dict(cfg.family_probs)
    out = {}
    for k in enumerate_keys(cfg):
        po = cfg.p_poles_first if k.order == "poles_first" else 1 - cfg.p_poles_first
        out[k.id] = probs[k.family] / len(variants(k.family)) * po
    return out


# ----------------------------------------------------------------------------------------- pole displacement bank --
_REPO_ROOT = Path(__file__).resolve().parents[5]
_BANKS: dict = {}
_TRANSFORM_SIGN = {"base": (1.0, 1.0), "mirror": (1.0, -1.0), "reverse": (-1.0, 1.0), "mirror_reverse": (-1.0, -1.0)}


def load_jitter_bank(cfg: LayoutCfg) -> dict:
    """The validated displacement bank of cfg.pole_jitter_bank (tools/zigzag_randomization_study.py bank):
    {"family", "disp": (M, P, 2) base-variant displacements, "path"}. Cached; the bank must have been validated for
    this corridor / robot / pole geometry and the family's current template."""
    p = Path(cfg.pole_jitter_bank)
    if not p.is_absolute() and not p.exists():
        p = _REPO_ROOT / p
    key = (str(p.resolve()) if p.exists() else str(p), cfg.section_lengths, cfg.width, cfg.wall_thickness,
           cfg.footprint_radius, cfg.safety_margin, cfg.pole_radius)
    if key in _BANKS:
        return _BANKS[key]
    if not p.exists():
        raise FileNotFoundError(f"pole_jitter_bank not found: {cfg.pole_jitter_bank}")
    d = json.loads(p.read_text())
    if d.get("format") != "st_nav.pole_jitter_bank/1":
        raise ValueError(f"{p}: not a pole jitter bank (format {d.get('format')!r})")
    g = d["geometry"]
    want = {"section_lengths": list(cfg.section_lengths), "width": cfg.width, "wall_thickness": cfg.wall_thickness,
            "footprint_radius": cfg.footprint_radius, "safety_margin": cfg.safety_margin, "pole_radius": cfg.pole_radius}
    bad = {k: (g.get(k), v) for k, v in want.items() if not np.allclose(np.asarray(g.get(k), float), np.asarray(v, float))}
    if bad:
        raise ValueError(f"{p}: validated for a different geometry (bank, current): {bad}")
    fam = d["family"]
    if fam not in FAMILIES or not np.allclose(np.asarray(d["nominal_points"]), variants(fam)[d["reference_variant"]]):
        raise ValueError(f"{p}: validated for a different {fam!r} template")
    disp = np.asarray(d["displacements"], float)
    if disp.ndim != 3 or disp.shape[1:] != (len(FAMILIES[fam]["points"]), 2) or not len(disp):
        raise ValueError(f"{p}: displacements must be (M, {len(FAMILIES[fam]['points'])}, 2), got {disp.shape}")
    _BANKS[key] = {"family": fam, "disp": disp, "path": os.path.relpath(p, _REPO_ROOT) if str(p).startswith(str(_REPO_ROOT)) else str(p)}
    return _BANKS[key]


# ------------------------------------------------------------------------------------------- per-episode sampling --
def _variant_table(cfg: LayoutCfg):
    fams = [f for f, p in cfg.family_probs if p > 0]
    cum = np.cumsum([dict(cfg.family_probs)[f] for f in fams])
    cum[-1] = 1.0
    table = [list(variants(f)) for f in fams]
    return fams, cum, table


def sample_episodes(cfg: LayoutCfg, episode_seed: torch.Tensor) -> dict:
    """Vectorized per-episode draws from episode seeds (N,) int64 (crng keys; GPU or CPU, bit-identical):
    family (explicit probabilities), variant (uniform within the family), order, start (x, y, yaw), goal (x, y).
    Returns tensors plus the pole table (N, MAX_POLES, 3) with inactive rows r = 0 (to be parked)."""
    dev = episode_seed.device
    s = crng.key(episode_seed, LAYOUT_STREAM)
    u = [crng.uniform(s, i) for i in range(6)]
    fams, cum, table = _variant_table(cfg)
    fam_idx = torch.bucketize(u[0], torch.tensor(cum, dtype=torch.float32, device=dev), right=True).clamp_max(len(fams) - 1)
    nvar = torch.tensor([len(t) for t in table], device=dev)
    var_idx = torch.minimum((u[1] * nvar[fam_idx]).long(), nvar[fam_idx] - 1)
    poles_first = u[2] < cfg.p_poles_first
    sy0, sy1 = cfg.start_y
    gy0, gy1 = cfg.goal_y
    yaw = (u[4] * 2 - 1) * math.radians(cfg.start_yaw_noise_deg)
    start = torch.stack([torch.full_like(u[3], cfg.start_x), sy0 + (sy1 - sy0) * u[3], yaw], 1)
    goal = torch.stack([torch.full_like(u[5], cfg.length - cfg.goal_x_from_end), gy0 + (gy1 - gy0) * u[5]], 1)
    # pole table: all (family, variant) templates padded to MAX_POLES, indexed per env
    tmpl, offs = [], []
    for f, t in zip(fams, table):
        offs.append(len(tmpl))
        for v in t:
            p = variants(f)[v]
            pad = np.zeros((MAX_POLES, 3))
            pad[:len(p), :2] = p
            pad[:len(p), 2] = cfg.pole_radius
            tmpl.append(pad)
    tmpl = torch.tensor(np.array(tmpl), dtype=torch.float32, device=dev)
    row = torch.tensor(offs, device=dev)[fam_idx] + var_idx
    poles = tmpl[row].clone()
    jitter = torch.full_like(fam_idx, -1)
    if cfg.pole_jitter_bank:
        # pole displacement: bank entry drawn uniformly per episode (own crng counter, so every other draw above is
        # unchanged), applied to the bank family's rows with the variant's transform (mirror: dy -> -dy)
        bank = load_jitter_bank(cfg)
        disp = torch.tensor(bank["disp"], dtype=torch.float32, device=dev)
        m, npl = disp.shape[0], disp.shape[1]
        sign = torch.zeros(len(tmpl), 2, device=dev)
        if bank["family"] in fams:
            fi = fams.index(bank["family"])
            for vi, v in enumerate(table[fi]):
                sign[offs[fi] + vi] = torch.tensor(_TRANSFORM_SIGN[v], device=dev)
        j = torch.minimum((crng.uniform(s, 6) * m).long(), torch.tensor(m - 1, device=dev))
        on = sign[row].abs().sum(1) > 0
        poles[:, :npl, :2] += disp[j] * sign[row][:, None, :]
        jitter = torch.where(on, j, jitter)
    cx = torch.where(poles_first, pole_section_center(cfg, "poles_first"), pole_section_center(cfg, "poles_second"))
    poles[..., 0] = torch.where(poles[..., 2] > 0, poles[..., 0] + cx[:, None], poles[..., 0])
    return {"family_index": fam_idx, "variant_index": var_idx, "poles_first": poles_first, "start": start,
            "goal": goal, "poles": poles, "families": fams, "variants": table, "jitter_index": jitter}


def episode_geometry(cfg: LayoutCfg, draw: dict, i: int) -> Geometry:
    """Geometry of episode i of a draw, including its pole displacement (numpy, from the bank: an independent
    reconstruction of the tensor path in sample_episodes)."""
    key = episode_key(draw, i)
    j = int(draw.get("jitter_index", torch.tensor([-1] * (i + 1)))[i])
    if j < 0:
        return build_geometry(key, cfg)
    bank = load_jitter_bank(cfg)
    pts = variants(key.family)[key.variant] + bank["disp"][j] * np.asarray(_TRANSFORM_SIGN[key.variant])
    return build_geometry(key, cfg, pts)


def episode_key(draw: dict, i: int) -> LayoutKey:
    f = draw["families"][int(draw["family_index"][i])]
    v = draw["variants"][int(draw["family_index"][i])][int(draw["variant_index"][i])]
    return LayoutKey("poles_first" if bool(draw["poles_first"][i]) else "poles_second", f, v)
