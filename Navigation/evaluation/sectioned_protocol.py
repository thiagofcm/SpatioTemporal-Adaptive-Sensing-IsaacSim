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
# varsec_test_c480 / varsec_val_c240: variable-section layout bank (Navigation/layouts/varsec_v1; held-out test split
# for the final evaluation, validation split for checkpoint selection): per configuration (section length, pole count)
# per_config layouts drawn without replacement (protocol seed), categories A->B, B->A, P->A, P->B in turn (equal shares),
# start / goal / heading by the bank sampler with the category forced (regions from the layout's pole section, 7 cm
# start clearance, pole-section goals >= 1.0 m, heading noise 10 / 10 / 30 / 30 deg), timeout 60 s.
VARSEC_BANK = "Navigation/layouts/varsec_v1"
VARSEC_LAYOUT = dict(
    section_lengths=ENV_SECTION_LENGTHS, start_regions=ENV3_START_REGIONS + (("P", 2.4, 4.6, -0.45, 0.45),),
    episode_categories=(("A", "B", 0.25, 10.0), ("B", "A", 0.25, 10.0), ("P", "A", 0.25, 30.0), ("P", "B", 0.25, 30.0)),
    min_goal_distance_same_region=1.0, start_min_clearance=0.07, pole_layout_mode="varsec_bank", pole_bank=VARSEC_BANK,
    pole_pool_size=12, bank_region_gap=0.4)
PROTOCOLS = {"sec_c120": {"episodes": 120, "seed": 5000, "timeout_s": 50.0, "sections": 4},
             "sec3_c120": {"episodes": 120, "seed": 5000, "timeout_s": 60.0, "sections": 3},
             "sec3p_c180": {"episodes": 180, "seed": 7000, "timeout_s": 60.0, "sections": 3, "layout": SEC3P_LAYOUT},
             "varsec_test_c480": {"episodes": 480, "seed": 9000, "timeout_s": 60.0, "sections": 3, "bank_split": "test",
                                  "per_config": 20},
             "varsec_val_c240": {"episodes": 240, "seed": 9100, "timeout_s": 60.0, "sections": 3, "bank_split": "val",
                                 "per_config": 10}}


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
    layout.section_lengths, or the environment default (ENV_SECTION_LENGTHS); varsec_bank runs: the validation
    protocol (the test protocol is requested explicitly for the final evaluation)."""
    if run_env.get("layout.pole_layout_mode") == "varsec_bank":
        return "varsec_val_c240"
    s = run_env.get("layout.section_lengths") or ENV_SECTION_LENGTHS
    return "sec3p_c180" if len(s) == 3 else "sec_c120"


def protocol_episodes(layout: LayoutCfg, name: str = "sec_c120") -> list:
    """[{index, layout_id, family, variant, order, category, start: (x, y, yaw), goal: (x, y)}] in the corridor frame.
    With episode categories (7.0 m corridor default), every configuration's episodes are split evenly over the
    categories of positive probability (sec3_c120: 30 x A->A, B->B, A->B, B->A), each episode's start / goal / heading
    drawn by the training sampler with its category fixed; category '' otherwise."""
    pr = PROTOCOLS[name]
    if "bank_split" in pr:
        return _bank_episodes(layout, name, pr)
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
    goal x, y[, pole positions ((x, y), ...) in the corridor frame, sec3p_c180][, (x0, x1), bank uid: varsec])."""
    return tuple((e["layout_id"], *e["start"], *e["goal"], *((e["poles"],) if e.get("poles") else ()),
                  *((tuple(e["section"]), e["bank_uid"]) if "section" in e else ())) for e in episodes)


def protocol_layout(name: str) -> LayoutCfg:
    """The LayoutCfg of a varsec protocol (bank mode, its split)."""
    return LayoutCfg(**VARSEC_LAYOUT, pole_bank_split=PROTOCOLS[name]["bank_split"])


def protocol_env_overrides(name: str) -> dict:
    """SectionedLayoutEnvCfg fields an evaluator sets before building the env for a varsec protocol (bank mode, pole
    pool, regions, categories), so that any model of the 7.0 m corridor (template-trained ones included) can be
    evaluated on the protocol's episodes; {} for the other protocols (the run's own layout settings)."""
    if "bank_split" not in PROTOCOLS[name]:
        return {}
    L = VARSEC_LAYOUT
    return {"pole_layout_mode": "varsec_bank", "pole_bank": L["pole_bank"], "pole_bank_split": PROTOCOLS[name]["bank_split"],
            "pole_pool_size": L["pole_pool_size"], "bank_region_gap": L["bank_region_gap"],
            "start_regions": L["start_regions"], "episode_categories": L["episode_categories"],
            "min_goal_distance_same_region": L["min_goal_distance_same_region"],
            "start_min_clearance": L["start_min_clearance"]}


def _bank_episodes(model_layout: LayoutCfg, name: str, pr: dict) -> list:
    """varsec protocols: pr["per_config"] layouts of every configuration of the split (protocol seed, without
    replacement), categories in turn, start / goal / heading by sample_bank_episodes with category and layout forced."""
    import numpy as np
    from st_nav.scenes.sectioned.geometry import load_varsec_bank, sample_bank_episodes
    L = protocol_layout(name)
    for k in ("length", "width", "wall_thickness", "footprint_radius", "safety_margin", "pole_radius"):
        if getattr(model_layout, k) != getattr(L, k):
            raise ValueError(f"protocol {name}: corridor {k} {getattr(model_layout, k)} != {getattr(L, k)}")
    b = load_varsec_bank(L)
    rng = np.random.default_rng(int(pr["seed"]))
    rows = []
    for s0, c in zip(b["cfg_start"], b["cfg_count"]):
        rows += [int(s0) + int(k) for k in rng.choice(int(c), int(pr["per_config"]), replace=False)]
    n = len(rows)
    if n != pr["episodes"]:
        raise ValueError(f"protocol {name}: {n} episodes, expected {pr['episodes']}")
    cat = torch.arange(n) % len(L.episode_categories)
    d = sample_bank_episodes(L, crng.key(int(pr["seed"]), torch.arange(n, dtype=torch.int64)), category=cat,
                             bank_index=torch.tensor(rows))
    names = L.category_names
    out = []
    for i in range(n):
        j = rows[i]
        npl = int(b["n_poles"][j])
        c_ = names[int(d["category_index"][i])]
        out.append({"index": i, "layout_id": f"varsec-{int(b['uid'][j])}", "family": "varsec", "variant": "bank",
                    "order": "poles_middle", "category": c_, "group": category_group(L, c_), "jitter_index": -1,
                    "bank_uid": int(b["uid"][j]), "section_length": float(b["L"][j]), "n_poles": npl,
                    "section": (float(b["x0"][j]), float(b["x1"][j])),
                    "start": tuple(round(float(v), 6) for v in d["start"][i]),
                    "goal": tuple(round(float(v), 6) for v in d["goal"][i]),
                    "poles": tuple(tuple(round(float(v), 6) for v in p) for p in b["poles"][j][:npl]),
                    "start_fallback": bool(d["start_fallback"][i])})
    return out
