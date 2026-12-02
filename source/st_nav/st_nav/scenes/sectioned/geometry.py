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

from .config import ORDER_MIDDLE, POLE_SECTION, LayoutCfg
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
        return POLE_SECTION[self.order]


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
    x0, x1 = cfg.section_bounds[POLE_SECTION[order]]
    return (x0 + x1) / 2


def build_geometry(key: LayoutKey, cfg: LayoutCfg, points: np.ndarray | None = None) -> Geometry:
    """Geometry of a structural configuration. points: optional (P, 2) override of the template (design studies)."""
    boxes, names = boundary_walls(cfg)
    p = variants(key.family)[key.variant] if points is None else np.asarray(points, float)
    p = p + np.array([pole_section_center(cfg, key.order), 0.0])
    poles = np.concatenate([p, np.full((len(p), 1), cfg.pole_radius)], 1)
    return Geometry(cfg, key, boxes, names, poles)


def active_variants(cfg: LayoutCfg, family: str) -> list:
    """Variants of a family that can be drawn (cfg.family_variants restriction, else every distinct variant)."""
    allowed = dict(cfg.family_variants).get(family)
    return [v for v in variants(family) if allowed is None or v in allowed]


def enumerate_keys(cfg: LayoutCfg) -> list:
    """Every structural configuration with non-zero probability under cfg.family_probs, fixed order."""
    probs = dict(cfg.family_probs)
    return [LayoutKey(o, f, v) for f, v, _ in all_variants() if probs.get(f, 0.0) > 0 and v in active_variants(cfg, f)
            for o in cfg.orders]


def key_probabilities(cfg: LayoutCfg) -> dict:
    """Probability of every structural configuration: P(family) * 1/(#variants) * P(order)."""
    probs = dict(cfg.family_probs)
    out = {}
    for k in enumerate_keys(cfg):
        po = cfg.order_probability(k.order)
        out[k.id] = probs[k.family] / len(active_variants(cfg, k.family)) * po
    return out


# ----------------------------------------------------------------------------------------- pole displacement bank --
_REPO_ROOT = Path(__file__).resolve().parents[5]
_BANKS: dict = {}
_TRANSFORM_SIGN = {"base": (1.0, 1.0), "mirror": (1.0, -1.0), "reverse": (-1.0, 1.0), "mirror_reverse": (-1.0, -1.0)}


NEIGHBOUR_MIN_M = 0.30      # a pole section must have >= this much empty corridor on both sides (local validity)


def pole_section_lengths(section_lengths) -> list:
    """Lengths of the sections that can hold the poles (3 sections: the middle one; 4: both intermediate ones)."""
    s = list(section_lengths)
    return [s[1]] if len(s) == 3 else [s[1], s[2]]


def local_geometry_mismatch(cfg: LayoutCfg, g: dict) -> dict:
    """Differences between the pole-section geometry a bank was validated for (g) and cfg. The bank's checks
    (feasibility, blocked passages, straight traversal, lateral bypass, bottleneck) only involve the pole section, its
    side walls and the empty space just beyond it, so a bank applies to any corridor with the same pole-section
    length, width, wall thickness, robot footprint / margin and pole radius, whose pole section is flanked by >=
    NEIGHBOUR_MIN_M of empty corridor (the straight-traversal window extends up to ~0.13 m past the section)."""
    bad = {}
    bank_len = g.get("pole_section_length")
    if bank_len is None:                                         # banks generated for the 4-section corridor
        pl = pole_section_lengths(g["section_lengths"])
        bank_len = pl[0] if np.allclose(pl, pl[0]) else None
    for L in pole_section_lengths(cfg.section_lengths):
        if bank_len is None or not math.isclose(L, bank_len, abs_tol=1e-9):
            bad["pole_section_length"] = (bank_len, L)
    s = list(cfg.section_lengths)
    for i in ([1] if len(s) == 3 else [1, 2]):
        if min(s[i - 1], s[i + 1]) < NEIGHBOUR_MIN_M:
            bad["neighbour_sections"] = (f">= {NEIGHBOUR_MIN_M}", s)
    for k in ("width", "wall_thickness", "footprint_radius", "safety_margin", "pole_radius"):
        if not math.isclose(float(g[k]), float(getattr(cfg, k)), abs_tol=1e-9):
            bad[k] = (g[k], getattr(cfg, k))
    return bad


def load_jitter_bank(cfg: LayoutCfg) -> dict:
    """The validated displacement bank of cfg.pole_jitter_bank (tools/zigzag_randomization_study.py bank):
    {"family", "disp": (M, P, 2) base-variant displacements, "path"}. Cached; the bank must have been validated for
    the same pole-section geometry (local_geometry_mismatch) and the family's current template."""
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
    bad = local_geometry_mismatch(cfg, d["geometry"])
    if bad:
        raise ValueError(f"{p}: validated for a different pole-section geometry (bank, current): {bad}")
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
    table = [active_variants(cfg, f) for f in fams]
    return fams, cum, table


_START_TRIES = 16            # same-region starts: candidates per episode (P(all in the infeasible patch) ~ 0.03^16)
_GOAL_BINS = 512             # same-region goals: lateral bins of the exact sampler (bin height 0.9 m / 512 = 1.8 mm)
_START_SLACK = 1e-3          # same-region starts admit goals >= d + 1 mm away (a non-degenerate valid goal set)


def _farthest_in_region(x, y, r):
    """Distance from (x, y) to the farthest point of the region r = (x0, x1, y0, y1) (a corner)."""
    return torch.hypot(torch.maximum(x - r[..., 0], r[..., 1] - x), torch.maximum(y - r[..., 2], r[..., 3] - y))


def _start_clearance(cfg: LayoutCfg, x: torch.Tensor, y: torch.Tensor, poles: torch.Tensor) -> torch.Tensor:
    """Footprint clearance of robot centres (x, y) (N, K) to the walls and the episode's active poles (N, P, 3)."""
    c = torch.minimum(torch.minimum(cfg.width / 2 - y.abs(), x), cfg.length - x)
    act = poles[..., 2] > 0                                                           # (N, P)
    dp = torch.hypot(x[..., None] - poles[:, None, :, 0], y[..., None] - poles[:, None, :, 1]) - poles[:, None, :, 2]
    dp = torch.where(act[:, None, :], dp, torch.full_like(dp, 1e9))
    return torch.minimum(c, dp.min(-1).values) - cfg.footprint_radius


def sample_region_episodes(cfg: LayoutCfg, s: torch.Tensor, category: torch.Tensor | None = None,
                           poles: torch.Tensor | None = None, regions: dict | None = None,
                           fallback: dict | None = None) -> dict:
    """Region-based start / goal / heading (cfg.start_regions, cfg.episode_categories), crng counters 7..: category;
    start = first of _START_TRIES candidates (uniform in the start region) that admits a goal at least
    d = min_goal_distance_same_region away and, with start_min_clearance > 0, keeps that footprint clearance to the
    walls and the episode's poles (corridor frame, (N, P, 3)); the excluded sets are a small central patch of a
    same-region start region and the discs around the poles. Goal: uniform over the goal region minus the disc of
    radius d around the start where that disc reaches into the region (same-region categories, starts in the pole
    section), sampled exactly (lateral bin with probability proportional to its valid length, uniform y in the bin,
    uniform x over the valid intervals at that y; no retry loop); uniform over the region otherwise (A <-> B).
    Heading = direction to the goal + U(+- the category's heading noise). category: optional forced indices.
    regions: optional per-env region bounds {name: (N, 4) [x0, x1, y0, y1]} replacing cfg.start_regions (varsec_bank
    mode); fallback: optional {region name: (N, 2) safe start} used when no candidate of that start region is valid
    (instead of the best invalid candidate). Without them the draws are those of the template mode, unchanged."""
    dev, n = s.device, s.shape[0]
    reg = {r[0]: r[1:] for r in cfg.start_regions}
    cats = cfg.episode_categories
    if category is None:
        cum = torch.tensor(np.cumsum([c[2] for c in cats]), dtype=torch.float32, device=dev)
        cum[-1] = 1.0
        category = torch.bucketize(crng.uniform(s, 7), cum, right=True).clamp_max(len(cats) - 1)
    category = category.to(dev).long()
    if regions is None:
        R = torch.tensor([reg[c[0]] for c in cats], dtype=torch.float32, device=dev)[category]       # start region (N, 4)
        G = torch.tensor([reg[c[1]] for c in cats], dtype=torch.float32, device=dev)[category]       # goal region (N, 4)
    else:
        names = [r[0] for r in cfg.start_regions]
        tab = torch.stack([regions[nm].to(dev, torch.float32) for nm in names], 1)                 # (N, regions, 4)
        si = torch.tensor([names.index(c[0]) for c in cats], device=dev)[category]
        gi = torch.tensor([names.index(c[1]) for c in cats], device=dev)[category]
        ar = torch.arange(n, device=dev)
        R, G = tab[ar, si], tab[ar, gi]
    noise = torch.tensor([math.radians(cfg.category_heading_noise_deg(c)) for c in cats], device=dev)[category]
    d = float(cfg.min_goal_distance_same_region)
    # start: first valid candidate (counters 8 + 2k, then 100 + 2k)
    k = torch.arange(_START_TRIES, device=dev)
    ux = torch.cat([crng.uniform(s[:, None], 8 + 2 * k[None]), crng.uniform(s[:, None], 100 + 2 * k[None])], 1)
    uy = torch.cat([crng.uniform(s[:, None], 9 + 2 * k[None]), crng.uniform(s[:, None], 101 + 2 * k[None])], 1)
    cx = R[:, None, 0] + (R[:, None, 1] - R[:, None, 0]) * ux
    cy = R[:, None, 2] + (R[:, None, 3] - R[:, None, 2]) * uy
    score = _farthest_in_region(cx, cy, G[:, None]) - (d + _START_SLACK)          # >= 0: a goal >= d exists
    if cfg.start_min_clearance > 0:
        if poles is None:
            raise ValueError("start_min_clearance > 0 needs the episode's poles")
        score = torch.minimum(score, _start_clearance(cfg, cx, cy, poles) - cfg.start_min_clearance)
    ok = score >= 0
    first = torch.where(ok.any(1), ok.float().argmax(1), score.argmax(1))          # none valid (~0): the best candidate
    sx = cx[torch.arange(n, device=dev), first]
    sy = cy[torch.arange(n, device=dev), first]
    extra = {}
    if fallback is not None:                                       # varsec_bank: never an invalid start
        miss = ~ok.any(1)
        used = torch.zeros_like(miss)
        for nm, fb in fallback.items():
            u_ = miss & (si == [r[0] for r in cfg.start_regions].index(nm))
            sx = torch.where(u_, fb[:, 0].to(dev, sx.dtype), sx)
            sy = torch.where(u_, fb[:, 1].to(dev, sy.dtype), sy)
            used |= u_
        extra = {"start_fallback": used, "start_unresolved": miss & ~used}
    # goal
    gx0, gx1, gy0, gy1 = G.unbind(1)
    near = torch.hypot(torch.clamp(torch.maximum(gx0 - sx, sx - gx1), min=0.0), torch.clamp(torch.maximum(gy0 - sy, sy - gy1), min=0.0))
    exact = near < d                                             # the disc reaches into the goal region
    u1, u2, u3, u4 = (crng.uniform(s, c) for c in (60, 61, 62, 63))
    bh = (gy1 - gy0) / _GOAL_BINS
    yc = gy0[:, None] + (torch.arange(_GOAL_BINS, device=dev)[None] + 0.5) * bh[:, None]

    def valid_len(y):
        two = y.dim() == 2
        xs, a0, a1 = (sx[:, None], gx0[:, None], gx1[:, None]) if two else (sx, gx0, gx1)
        hw = torch.sqrt(torch.clamp(d * d - (y - (sy[:, None] if two else sy)) ** 2, min=0.0))
        lo, hi = torch.minimum(xs - hw, a1), torch.maximum(xs + hw, a0)          # valid: [a0, lo] and [hi, a1]
        return torch.clamp(lo - a0, min=0.0), torch.clamp(a1 - hi, min=0.0), hi
    l1, l2, _ = valid_len(yc)
    cdf = torch.cumsum(l1 + l2, 1)
    target = u1 * cdf[:, -1] * (1.0 - 1e-5)                     # strictly below the total (float rounding)
    j = torch.searchsorted(cdf, target[:, None], right=True).squeeze(1).clamp_max(_GOAL_BINS - 1)   # skips empty bins
    y_s = gy0 + (j.float() + u2) * bh
    a, b, hi = valid_len(y_s)
    empty = (a + b) <= 0                                         # bin-edge case: use the bin centre
    y_s = torch.where(empty, gy0 + (j.float() + 0.5) * bh, y_s)
    a, b, hi = valid_len(y_s)
    v = u3 * (a + b)
    x_s = torch.where(v < a, gx0 + v, hi + (v - a))
    tiny = (a + b) <= 0                                          # valid set below the bin resolution: farthest corner
    x_s = torch.where(tiny, torch.where(sx - gx0 > gx1 - sx, gx0, gx1), x_s)
    y_s = torch.where(tiny, torch.where(sy - gy0 > gy1 - sy, gy0, gy1), y_s)
    gx = torch.where(exact, x_s, gx0 + (gx1 - gx0) * u1)
    gy = torch.where(exact, y_s, gy0 + (gy1 - gy0) * u4)
    yaw = torch.atan2(gy - sy, gx - sx) + (crng.uniform(s, 4) * 2 - 1) * noise
    yaw = torch.remainder(yaw + math.pi, 2 * math.pi) - math.pi
    return {"start": torch.stack([sx, sy, yaw], 1), "goal": torch.stack([gx, gy], 1), "category_index": category,
            "categories": cfg.category_names, **extra}


def sample_episodes(cfg: LayoutCfg, episode_seed: torch.Tensor, category: torch.Tensor | None = None) -> dict:
    """Vectorized per-episode draws from episode seeds (N,) int64 (crng keys; GPU or CPU, bit-identical):
    family (explicit probabilities), variant (uniform within the family), order, start (x, y, yaw), goal (x, y).
    Returns tensors plus the pole table (N, MAX_POLES, 3) with inactive rows r = 0 (to be parked).
    With cfg.start_regions / episode_categories, start / goal / heading come from sample_region_episodes (category:
    optional forced category indices, evaluation protocols); otherwise from start_* / goal_* (category_index -1)."""
    if cfg.pole_layout_mode == "varsec_bank":
        return sample_bank_episodes(cfg, episode_seed, category)
    dev = episode_seed.device
    s = crng.key(episode_seed, LAYOUT_STREAM)
    u = [crng.uniform(s, i) for i in range(6)]
    fams, cum, table = _variant_table(cfg)
    fam_idx = torch.bucketize(u[0], torch.tensor(cum, dtype=torch.float32, device=dev), right=True).clamp_max(len(fams) - 1)
    nvar = torch.tensor([len(t) for t in table], device=dev)
    var_idx = torch.minimum((u[1] * nvar[fam_idx]).long(), nvar[fam_idx] - 1)
    middle = len(cfg.section_lengths) == 3                  # empty A | poles | empty B: poles always in section 1
    poles_first = torch.ones_like(u[2], dtype=torch.bool) if middle else u[2] < cfg.p_poles_first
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
    if middle:
        cx = torch.full_like(u[2], pole_section_center(cfg, ORDER_MIDDLE))
    else:
        cx = torch.where(poles_first, pole_section_center(cfg, "poles_first"), pole_section_center(cfg, "poles_second"))
    poles[..., 0] = torch.where(poles[..., 2] > 0, poles[..., 0] + cx[:, None], poles[..., 0])
    out = {"family_index": fam_idx, "variant_index": var_idx, "poles_first": poles_first, "start": start,
           "goal": goal, "poles": poles, "families": fams, "variants": table, "jitter_index": jitter,
           "orders": cfg.orders, "category_index": torch.full_like(fam_idx, -1), "categories": ()}
    if cfg.start_regions:
        out.update(sample_region_episodes(cfg, s, category, poles))      # poles: corridor frame, this episode's
    return out


# ------------------------------------------------------------------------------- variable-section layout bank --
BANK_FORMAT = "st_nav.varsec_layout_bank/1"
BANK_FAMILY, BANK_VARIANT = "varsec", "bank"
_VARSEC: dict = {}


def load_varsec_bank(cfg: LayoutCfg) -> dict:
    """The split cfg.pole_bank_split of the bank directory cfg.pole_bank (tools/build_varsec_layout_banks.py), checked
    against its manifest (format, file checksum, corridor / robot / pole geometry). Cached. numpy arrays, rows grouped
    by configuration: uid, config, L, x0, x1, n_poles, poles (M, 12, 2; NaN beyond n_poles), p_fallback (M, 2);
    cfg_start / cfg_count: row range of every configuration present."""
    import hashlib
    p = Path(cfg.pole_bank)
    if not p.is_absolute() and not p.exists():
        p = _REPO_ROOT / p
    key = (str(p.resolve()), cfg.pole_bank_split)
    if key in _VARSEC:
        return _VARSEC[key]
    man = json.loads((p / "manifest.json").read_text())
    if man.get("format") != BANK_FORMAT:
        raise ValueError(f"{p}: not a variable-section layout bank (format {man.get('format')!r})")
    g = man["geometry"]
    for k, v in (("corridor_length_m", cfg.length), ("corridor_width_m", cfg.width), ("pole_radius_m", cfg.pole_radius),
                 ("footprint_radius_m", cfg.footprint_radius), ("safety_margin_m", cfg.safety_margin),
                 ("pole_height_m", cfg.pole_height)):
        if not math.isclose(float(g[k]), float(v), abs_tol=1e-9):
            raise ValueError(f"{p}: bank built for {k} = {g[k]}, this corridor has {v}")
    f = p / man["files"][cfg.pole_bank_split]["path"]
    if hashlib.sha256(f.read_bytes()).hexdigest() != man["files"][cfg.pole_bank_split]["sha256"]:
        raise ValueError(f"{f}: checksum differs from {p / 'manifest.json'}")
    z = np.load(f)
    d = {k: z[k] for k in ("uid", "config", "L", "x0", "x1", "n_poles", "poles", "p_fallback")}
    if int(d["n_poles"].max()) > cfg.pole_pool_size:
        raise ValueError(f"{f}: layouts with {int(d['n_poles'].max())} poles, pole_pool_size {cfg.pole_pool_size}")
    o = np.argsort(d["config"], kind="stable")
    d = {k: v[o] for k, v in d.items()}
    cfgs, start, count = np.unique(d["config"], return_index=True, return_counts=True)
    d.update(configs=cfgs, cfg_start=start, cfg_count=count, path=str(f), manifest=man)
    _VARSEC[key] = d
    return d


def _bank_tensors(cfg: LayoutCfg, dev) -> dict:
    b = load_varsec_bank(cfg)
    k = ("t", str(dev))
    if k not in b:
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)  # noqa: E731
        b[k] = {"x0": t(b["x0"]), "x1": t(b["x1"]), "n_poles": t(b["n_poles"], torch.long), "uid": t(b["uid"], torch.long),
                "poles": t(np.nan_to_num(b["poles"], nan=0.0)), "p_fallback": t(b["p_fallback"]),
                "cfg_start": t(b["cfg_start"], torch.long), "cfg_count": t(b["cfg_count"], torch.long)}
    return b[k]


def bank_regions(cfg: LayoutCfg, x0: torch.Tensor, x1: torch.Tensor) -> dict:
    """Per-env region bounds of the varsec_bank mode: A = [A.x0, x0 - gap], B = [x1 + gap, B.x1], P = [x0, x1];
    lateral bounds (and any other region) from cfg.start_regions."""
    out = {}
    g = cfg.bank_region_gap
    for nm, rx0, rx1, ry0, ry1 in cfg.start_regions:
        c = lambda v: torch.full_like(x0, float(v))  # noqa: E731
        if nm == "A":
            out[nm] = torch.stack([c(rx0), x0 - g, c(ry0), c(ry1)], 1)
        elif nm == "B":
            out[nm] = torch.stack([x1 + g, c(rx1), c(ry0), c(ry1)], 1)
        elif nm == "P":
            out[nm] = torch.stack([x0, x1, c(ry0), c(ry1)], 1)
        else:
            out[nm] = torch.stack([c(rx0), c(rx1), c(ry0), c(ry1)], 1)
    return out


def sample_bank_episodes(cfg: LayoutCfg, episode_seed: torch.Tensor, category: torch.Tensor | None = None,
                         bank_index: torch.Tensor | None = None) -> dict:
    """varsec_bank draws (pure function of the episode seed, crng stream LAYOUT_STREAM): configuration uniform over the
    split's configurations (counter 0), layout uniform within it (counter 1), or the given bank rows (bank_index,
    evaluation protocols); poles (N, pole_pool_size, 3) corridor frame, r = 0 beyond the layout's pole count; regions
    from the layout's pole section; start / goal / heading from sample_region_episodes (counters 7..) with the bank's
    safe fallback start for pole-section starts. Same keys as sample_episodes, plus bank_index, bank_uid, section
    (N, 2) [x0, x1] and n_poles."""
    dev, n = episode_seed.device, episode_seed.shape[0]
    B = _bank_tensors(cfg, dev)
    s = crng.key(episode_seed, LAYOUT_STREAM)
    if bank_index is None:
        nc = len(B["cfg_start"])
        c = torch.minimum((crng.uniform(s, 0) * nc).long(), torch.tensor(nc - 1, device=dev))
        cnt = B["cfg_count"][c]
        j = B["cfg_start"][c] + torch.minimum((crng.uniform(s, 1) * cnt).long(), cnt - 1)
    else:
        j = bank_index.to(dev).long()
    pool = cfg.pole_pool_size
    act = torch.arange(pool, device=dev)[None] < B["n_poles"][j][:, None]
    poles = torch.zeros(n, pool, 3, device=dev)
    poles[:, :B["poles"].shape[1], :2] = B["poles"][j]
    poles[..., 2] = torch.where(act, torch.full_like(poles[..., 2], cfg.pole_radius), torch.zeros_like(poles[..., 2]))
    poles[..., :2] = torch.where(act[..., None], poles[..., :2], torch.zeros_like(poles[..., :2]))
    x0, x1 = B["x0"][j], B["x1"][j]
    out = {"family_index": torch.zeros(n, dtype=torch.long, device=dev), "variant_index": torch.zeros(n, dtype=torch.long, device=dev),
           "poles_first": torch.ones(n, dtype=torch.bool, device=dev), "poles": poles, "families": [BANK_FAMILY],
           "variants": [[BANK_VARIANT]], "jitter_index": torch.full((n,), -1, dtype=torch.long, device=dev),
           "orders": cfg.orders, "bank_index": j, "bank_uid": B["uid"][j], "section": torch.stack([x0, x1], 1),
           "n_poles": B["n_poles"][j]}
    out.update(sample_region_episodes(cfg, s, category, poles, regions=bank_regions(cfg, x0, x1),
                                      fallback={"P": B["p_fallback"][j]}))
    return out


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
    orders = draw.get("orders", ("poles_first", "poles_second"))
    return LayoutKey(orders[0] if bool(draw["poles_first"][i]) else orders[-1], f, v)
