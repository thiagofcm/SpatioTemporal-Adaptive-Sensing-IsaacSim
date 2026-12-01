"""Evaluation protocols of the sectioned corridor (shared by every policy evaluated on it, e.g. the dense and sparse
3D-LiDAR navigation policies), Kit-free.

sec_c120: 120 episodes = every active structural configuration (12: zigzag / diagonal / triangle variants x 2 section
orders) x 10 episodes, in a fixed order (episode i -> configuration i // 10). Start lateral position / yaw and goal
lateral position of episode i are the layout sampler's draws for the key crng.key(PROTOCOL_SEED, i), i.e. from the
training distribution, fixed once and for all. LiDAR noise: keyed by the env seed (--seed, default 42) per episode,
acquisition tick and ray. Every policy evaluated under the same protocol and seed sees identical episodes.
4-section corridor (NAV06-NAV13).

sec3_c120: 120 episodes over the active configurations of the 3-section corridor (empty A | poles | empty B, poles in
the middle) and its episode categories whose start region is also a goal region (training-only starts inside the
pole section are not evaluated): with A->A, B->B, A->B, B->A, 30 episodes per category, in that order, each drawn by the training sampler with the category fixed (starts / goals in
regions A / B, same-region goals >= 1.0 m away, heading to the goal +- 10 deg), timeout 60 s. Nominal pole templates
(no per-episode displacement) in every protocol.


sec3p_c180 (default for the 7.0 m corridor): 180 episodes = 30 per category A->A, B->B, A->B, B->A, P->A, P->B, in that
order, from the protocol's own episode definition (SEC3P_LAYOUT: the NAV18+ training constraints: zigzag base, pole
displacement drawn from the 1079-entry pool, regions A / B / P (x 2.4-4.6 m), same-region and pole-start goals >= 1.0 m
from the start, pole-section starts >= 7 cm footprint clearance to the displaced poles, heading to the goal +- 10 deg
(+- 30 deg for P starts)), protocol seed 7000 (independent of the training seeds and of sec3_c120), timeout 60 s.
Identical for every model of the 7.0 m corridor, whatever its training categories. Episodes carry the displaced pole
positions; the env places them. Results per category and per group (intra / inter / pole_start)."""
from __future__ import annotations

import torch

from st_nav import crng
from st_nav.scenes.sectioned.config import (ENV3_EPISODE_CATEGORIES, ENV3_FAMILY_PROBS, ENV3_FAMILY_VARIANTS,
                                           ENV3_START_REGIONS, ENV_SECTION_LENGTHS, LayoutCfg)
from st_nav.scenes.sectioned.geometry import enumerate_keys, sample_episodes

# sec3p_c180: the evaluation's own episode definition (the training sampling constraints of NAV18+), independent of
# the evaluated model's training layout, so every model of the 7.0 m corridor sees the same 180 episodes
SEC3P_LAYOUT = dict(
    section_lengths=ENV_SECTION_LENGTHS, family_probs=ENV3_FAMILY_PROBS, family_variants=ENV3_FAMILY_VARIANTS,
    pole_jitter_bank="Navigation/layouts/zigzag_jitter/zigzag_dx10_dy2.json",
    start_regions=ENV3_START_REGIONS + (("P", 2.4, 4.6, -0.45, 0.45),),
    episode_categories=tuple((a, b, 1 / 6, h) for (a, b, _), h in zip(ENV3_EPISODE_CATEGORIES, (10.0,) * 4))
    + (("P", "A", 1 / 6, 30.0), ("P", "B", 1 / 6, 30.0)),
    min_goal_distance_same_region=1.0, start_min_clearance=0.07)
PROTOCOLS = {"sec_c120": {"episodes": 120, "seed": 5000, "timeout_s": 50.0, "sections": 4},
             "sec3_c120": {"episodes": 120, "seed": 5000, "timeout_s": 60.0, "sections": 3},
             "sec3p_c180": {"episodes": 180, "seed": 7000, "timeout_s": 60.0, "sections": 3, "layout": SEC3P_LAYOUT}}


def category_group(layout: LayoutCfg, category: str) -> str:
    """'intra' (start and goal in the same region), 'inter' (different regions, start region also a goal region),
    'pole_start' (start region never a goal region, e.g. inside the pole section); '' without categories."""
    if not category:
        return ""
    a, b = category.split("->")
    return "intra" if a == b else ("inter" if a in layout.goal_region_names else "pole_start")


def default_protocol(layout: LayoutCfg) -> str:
    """The protocol of a corridor: sec3p_c180 (3 sections) or sec_c120 (4 sections)."""
    return "sec3p_c180" if len(layout.section_lengths) == 3 else "sec_c120"


def protocol_for_run(run_env: dict) -> str:
    """Default protocol of a training run from its flattened env overrides (before the simulator starts): its
    layout.section_lengths, or the environment default (ENV_SECTION_LENGTHS)."""
    s = run_env.get("layout.section_lengths") or ENV_SECTION_LENGTHS
    return "sec3p_c180" if len(s) == 3 else "sec_c120"


def protocol_episodes(layout: LayoutCfg, name: str = "sec_c120") -> list:
    """[{index, layout_id, family, variant, order, category, start: (x, y, yaw), goal: (x, y)}] in the corridor frame.
    With episode categories (7.0 m corridor default), every configuration's episodes are split evenly over the
    categories of positive probability (sec3_c120: 30 x A->A, B->B, A->B, B->A), each episode's start / goal / heading
    drawn by the training sampler with its category fixed; category '' otherwise."""
    pr = PROTOCOLS[name]
    if len(layout.section_lengths) != pr["sections"]:
        raise ValueError(f"protocol {name} is defined for the {pr['sections']}-section corridor; this layout has "
                         f"{len(layout.section_lengths)} sections (use {default_protocol(layout)})")
    if "layout" in pr:
        return _fixed_layout_episodes(layout, name, pr)
    keys = enumerate_keys(layout)
    goals = layout.goal_region_names if layout.episode_categories else set()
    # evaluated categories: positive probability, start region that is also a goal region (A / B); training-only
    # categories (starts inside the pole section) are excluded, so NAV14-NAV17 and NAV18+ share the episodes
    cats = [i for i, c in enumerate(layout.episode_categories) if c[2] > 0 and c[0] in goals]
    groups = len(keys) * max(1, len(cats))
    if pr["episodes"] % groups:
        raise ValueError(f"protocol {name}: {pr['episodes']} episodes cannot be split over {len(keys)} configurations "
                         f"x {max(1, len(cats))} categories")
    per_config = pr["episodes"] // len(keys)                # sec_c120 (12 configurations): 10, as before
    per_cat = per_config // max(1, len(cats))
    n = pr["episodes"]
    forced = torch.tensor([cats[(i % per_config) // per_cat] for i in range(n)]) if cats else None
    d = sample_episodes(layout, crng.key(int(pr["seed"]), torch.arange(n, dtype=torch.int64)), category=forced)
    names = layout.category_names
    out = []
    for i in range(n):
        k = keys[i // per_config]
        cat = names[int(d["category_index"][i])] if cats else ""
        out.append({"index": i, "layout_id": k.id, "family": k.family, "variant": k.variant, "order": k.order,
                    "category": cat, "group": category_group(layout, cat),
                    "start": tuple(round(float(v), 6) for v in d["start"][i]),
                    "goal": tuple(round(float(v), 6) for v in d["goal"][i])})
    return out


def _fixed_layout_episodes(model_layout: LayoutCfg, name: str, pr: dict) -> list:
    """Protocols with their own episode definition (sec3p_c180): every category of pr['layout'] in turn, an equal
    number of episodes each, drawn by the training sampler with the category fixed (protocol seed): pole displacement
    from the pool, start (pole-section starts with the start clearance to the displaced poles), goal, heading. The
    episodes carry the displaced pole positions (corridor frame), which the env places instead of the template. The
    evaluated model's corridor must have the same geometry and the protocol's layout configuration active."""
    L = LayoutCfg(**pr["layout"])
    for k in ("section_lengths", "width", "wall_thickness", "footprint_radius", "pole_radius"):
        if getattr(model_layout, k) != getattr(L, k):
            raise ValueError(f"protocol {name}: corridor {k} {getattr(model_layout, k)} != {getattr(L, k)}")
    keys = enumerate_keys(L)
    model_keys = {k.id for k in enumerate_keys(model_layout)} | {k.id for k in enumerate_keys(
        LayoutCfg(section_lengths=model_layout.section_lengths))}
    if len(keys) != 1 or keys[0].id not in model_keys:
        raise ValueError(f"protocol {name}: layout configuration {[k.id for k in keys]} not available in this corridor")
    k = keys[0]
    n, nc = pr["episodes"], len(L.episode_categories)
    if n % nc:
        raise ValueError(f"protocol {name}: {n} episodes cannot be split over {nc} categories")
    per_cat = n // nc
    forced = torch.arange(n) // per_cat
    d = sample_episodes(L, crng.key(int(pr["seed"]), torch.arange(n, dtype=torch.int64)), category=forced)
    names = L.category_names
    out = []
    for i in range(n):
        cat = names[int(d["category_index"][i])]
        act = d["poles"][i, :, 2] > 0
        out.append({"index": i, "layout_id": k.id, "family": k.family, "variant": k.variant, "order": k.order,
                    "category": cat, "group": category_group(L, cat), "jitter_index": int(d["jitter_index"][i]),
                    "start": tuple(round(float(v), 6) for v in d["start"][i]),
                    "goal": tuple(round(float(v), 6) for v in d["goal"][i]),
                    "poles": tuple(tuple(round(float(v), 6) for v in p[:2]) for p in d["poles"][i][act])})
    return out


def layout_episodes(episodes: list) -> tuple:
    """Protocol episodes -> the env's per-env override (SectionedLayoutEnvCfg.episodes): (layout_id, start x, y, yaw,
    goal x, y[, pole positions ((x, y), ...) in the corridor frame, sec3p_c180])."""
    return tuple((e["layout_id"], *e["start"], *e["goal"], *((e["poles"],) if e.get("poles") else ()))
                 for e in episodes)
