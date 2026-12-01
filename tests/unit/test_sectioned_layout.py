"""Simplified sectioned corridor (st_nav.scenes.sectioned): configuration, templates, geometry, configuration-space
checks (incl. an independent breadth-first search), requirement checks on the predefined arrangements, and the
reproducible per-episode sampler."""
import math
import os
import re
import sys
from collections import deque
from dataclasses import replace

import numpy as np
import pytest
import torch

sys.dont_write_bytecode = True
from st_nav import config as C  # noqa: E402
from st_nav.scenes._common import WALL_THICKNESS  # noqa: E402
from st_nav.scenes.sectioned import cspace as CS  # noqa: E402
from st_nav.scenes.sectioned.config import ORDERS, LayoutCfg  # noqa: E402
from st_nav.scenes.sectioned.geometry import (MAX_POLES, LayoutKey, build_geometry, enumerate_keys,  # noqa: E402
                                              episode_key, key_probabilities, sample_episodes)
from st_nav.scenes.sectioned.templates import FAMILIES, all_variants, variants  # noqa: E402
from st_nav.scenes.sectioned.validate import validate  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CFG = LayoutCfg()


@pytest.fixture(scope="module")
def records():
    return {f"{f}-{v}_{o}": validate(build_geometry(LayoutKey(o, f, v), CFG)) for f, v, _ in all_variants() for o in ORDERS}


# ------------------------------------------------------------------------------------------------- configuration --
def test_constants_match_the_environment():
    src = open(os.path.join(ROOT, "source/st_nav/st_nav/envs/corridor_scene.py")).read()
    fr = float(re.search(r"^FOOTPRINT_RADIUS = ([0-9.]+)", src, re.M).group(1))
    sm = float(re.search(r"^SAFETY_MARGIN = ([0-9.]+)", src, re.M).group(1))
    assert (CFG.footprint_radius, CFG.safety_margin) == (fr, sm)
    assert CFG.wall_thickness == WALL_THICKNESS and CFG.wall_height == C.WALL_HEIGHT
    assert math.isclose(CFG.effective_radius, 0.227)


def test_default_dimensions():
    assert CFG.section_lengths == (0.8, 2.2, 2.2, 0.8) and math.isclose(CFG.length, 6.0)
    assert CFG.width == 1.5 and CFG.pole_radius == 0.04 and CFG.pole_height == 0.6
    assert math.isclose(2 * CFG.pole_inflated_radius, 0.534)
    assert math.isclose(CFG.guaranteed_detection_distance(15), 2.29, abs_tol=0.01)
    assert math.isclose(CFG.guaranteed_detection_distance(5), 0.65, abs_tol=0.01)


def test_cfg_roundtrip_and_validation():
    assert LayoutCfg.from_dict(CFG.to_dict()) == CFG and LayoutCfg.from_dict(CFG.to_dict()).digest() == CFG.digest()
    assert math.isclose(replace(CFG, section_lengths=(0.8, 2.0, 2.4, 0.8)).length, 6.0)
    with pytest.raises(ValueError):
        LayoutCfg(family_probs=(("zigzag", 0.5), ("diagonal", 0.4)))
    with pytest.raises(ValueError):
        LayoutCfg(section_lengths=(0.8, 2.2))                       # 3 (empty A | poles | empty B) or 4 sections
    with pytest.raises(ValueError):
        LayoutCfg(section_lengths=(0.8, 2.2, 2.2, 0.8, 0.8))


# ----------------------------------------------------------------------------------------------------- templates --
def test_variants_are_distinct_and_counts_fixed():
    vs = all_variants()
    canon = {tuple(sorted(map(tuple, np.round(p, 6)))) for _, _, p in vs}
    assert len(canon) == len(vs)
    assert {f: len(variants(f)) for f in FAMILIES} == {"zigzag": 2, "diagonal": 2, "triangle": 2, "row": 1}
    assert {f: len(FAMILIES[f]["points"]) for f in FAMILIES} == {"zigzag": 4, "diagonal": 4, "triangle": 3, "row": 2}
    assert MAX_POLES == 4


def test_pairwise_pole_spacing_allows_passage_where_intended():
    for f, v, p in all_variants():
        d = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))[~np.eye(len(p), dtype=bool)]
        if f != "row":                               # the row's poles are deliberately closer (closed central gap)
            assert d.min() >= 2 * CFG.pole_inflated_radius


# ------------------------------------------------------------------------------------------------------ geometry --
def test_poles_in_their_section():
    for k in enumerate_keys(CFG):
        g = build_geometry(k, CFG)
        x0, x1 = CFG.section_bounds[k.pole_section]
        assert (g.poles[:, 0] - g.poles[:, 2] >= x0).all() and (g.poles[:, 0] + g.poles[:, 2] <= x1).all()
        assert np.allclose(g.poles[:, 2], CFG.pole_radius)


def test_structural_count_and_probabilities():
    keys = enumerate_keys(CFG)
    assert len(keys) == 12                                     # (2 + 2 + 2 variants) x 2 orders; row has probability 0
    p = key_probabilities(CFG)
    assert math.isclose(sum(p.values()), 1.0) and all(math.isclose(v, 1 / 12) for v in p.values())
    c = replace(CFG, family_probs=(("zigzag", 0.5), ("diagonal", 0.25), ("triangle", 0.0), ("row", 0.25)))
    p = key_probabilities(c)
    assert len(p) == 2 * 2 + 2 * 2 + 2 and math.isclose(p["row-base_poles_first"], 0.125)


# ------------------------------------------------------------------------------------------------------- C-space --
def test_clearance_exact():
    obs = CS.Obstacles(boxes=[[0, 0, 1, 0.5]], discs=[[5, 0, 0.5]])
    p = np.array([[2, 0], [0, 1.5], [2, 1.5], [5, 2], [5, 0], [0, 0]])
    assert np.allclose(obs.clearance(p), [1, 1, math.sqrt(2), 1.5, -0.5, 0])
    poly = CS.Obstacles(polygons=[(np.array([[0.0, 0.0], [1.0, 0.0]]), 0.1)])
    assert np.allclose(poly.clearance(np.array([[0.5, 1.0], [2.0, 0.0]])), [0.9, 0.9])


def _gap_corridor(gap):
    h = (1.0 - gap) / 2
    return CS.Obstacles(boxes=[[1.5, 0.5 - h / 2, 0.1, h / 2], [1.5, -0.5 + h / 2, 0.1, h / 2]])


@pytest.mark.parametrize("gap,expect", [(2 * 0.227 + 0.025, True), (2 * 0.227 + 0.04, True), (2 * 0.227 - 0.005, False)])
def test_connectivity_threshold(gap, expect):
    grid = CS.CGrid(_gap_corridor(gap), 0.227, (0, 3, -0.5, 0.5), 0.01)
    assert grid.connected((0.5, 0.0), (2.5, 0.0)) == expect
    if expect:
        path, length = grid.shortest_path((0.5, 0.0), (2.5, 0.0), 0.005)
        assert path is not None and math.isclose(length, 2.0, abs_tol=0.01)
        assert gap / 2 - 0.014 <= grid.bottleneck(0.3, 2.7) <= gap / 2 + 1e-9      # conservative by <= 1.3 cm


def _bfs_connected(obs, R, extent, a, b, h):
    """Independent check: 4-neighbour BFS on cells with exact clearance >= R (no edge margin; slightly permissive)."""
    x0, x1, y0, y1 = extent
    xs, ys = np.arange(x0 + h / 2, x1, h), np.arange(y0 + h / 2, y1, h)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    free = (obs.clearance(np.stack([X.ravel(), Y.ravel()], 1)) >= R).reshape(X.shape)
    ia = (int(round((a[0] - xs[0]) / h)), int(round((a[1] - ys[0]) / h)))
    ib = (int(round((b[0] - xs[0]) / h)), int(round((b[1] - ys[0]) / h)))
    seen = np.zeros_like(free)
    seen[ia] = True
    q = deque([ia])
    while q:
        i, j = q.popleft()
        if (i, j) == ib:
            return True
        for u, v in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= u < free.shape[0] and 0 <= v < free.shape[1] and free[u, v] and not seen[u, v]:
                seen[u, v] = True
                q.append((u, v))
    return False


def test_feasibility_agrees_with_independent_bfs(records):
    for k in enumerate_keys(CFG):
        g = build_geometry(k, CFG)
        ref = _bfs_connected(CS.Obstacles(g.boxes, g.poles), CFG.effective_radius,
                             (0.0, CFG.length, -CFG.width / 2, CFG.width / 2), CFG.start_center, CFG.goal_center, 0.01)
        assert ref and records[k.id]["valid"]
    blocked = build_geometry(LayoutKey("poles_first", "row", "base"), CFG, np.array([[0.0, 0.26], [0.0, -0.26]]))
    assert "no_path" in validate(blocked)["reasons"]                     # gaps of 0.44 m < 2R everywhere


def test_reference_paths_are_collision_free(records):
    for k in enumerate_keys(CFG):
        g = build_geometry(k, CFG)
        path = records[k.id]["_complexity"]["with_poles"]["path"]
        obs = CS.Obstacles(g.boxes, g.poles)
        assert (CS.segment_margin(obs, path[:-1], path[1:], CFG.effective_radius, 0.002) >= -1e-9).all()


def test_start_and_goal_sets_are_clear(records):
    for r in records.values():
        assert not any(x.endswith("_clearance") for x in r["reasons"])


# ---------------------------------------------------------------------------------------- requirements (design) --
@pytest.mark.parametrize("family", ["zigzag", "diagonal"])
def test_four_pole_arrangements_meet_every_requirement(records, family):
    for k, r in records.items():
        if r["family"] == family:
            m = r["metrics"]
            assert r["valid"] and m["meets_requirements"], k
            assert m["axial_lane_width"] == 0 and m["bypass_margin"] < 0 and m["straight_margin"] < 0
            assert m["pole_deviation"] >= CFG.min_pole_deviation and not r["warnings"]


def test_triangle_and_row_limitations_are_reported(records):
    for k, r in records.items():
        m = r["metrics"]
        if r["family"] == "triangle":            # axial lanes and wall bypass closed, a 27 deg oblique line remains
            assert m["axial_lane_width"] == 0 and m["bypass_margin"] < 0 and m["straight_margin"] > 0
            assert abs(m["straight_angle_deg"]) > 20
        if r["family"] == "row":                 # a transverse row always leaves a straight lane
            assert m["axial_lane_width"] > 0 and not m["meets_requirements"]


def test_symmetric_zigzag_cannot_close_every_lane_robustly():
    """+-a zigzag in the 1.5 m corridor: lanes stay open unless a is in [0.256, 0.267] (closed-form)."""
    def zz(a):
        p = np.array([[-0.9, a], [-0.3, -a], [0.3, a], [0.9, -a]])
        return validate(build_geometry(LayoutKey("poles_first", "zigzag", "base"), CFG, p))
    assert zz(0.20)["metrics"]["axial_lane_width"] > 0               # wall lanes open
    assert zz(0.33)["metrics"]["axial_lane_width"] > 0               # centre lane open
    r = zz(0.26)
    assert r["metrics"]["axial_lane_width"] == 0 and r["warnings"]    # closed, but ambiguous pole-wall gaps (0.45 m)
    assert r["metrics"]["pole_deviation"] < CFG.min_pole_deviation   # and only a ~2 cm weave


# --------------------------------------------------------------------------------------------------- sampling --
def test_episode_sampling_is_reproducible_and_matches_probabilities():
    seeds = torch.arange(40_000, dtype=torch.int64) * 7919 + 3
    d1, d2 = sample_episodes(CFG, seeds), sample_episodes(CFG, seeds)
    for k in ("family_index", "variant_index", "poles_first", "start", "goal", "poles"):
        assert torch.equal(d1[k], d2[k])
    counts = {}
    for i in range(len(seeds)):
        counts[episode_key(d1, i).id] = counts.get(episode_key(d1, i).id, 0) + 1
    for k, p in key_probabilities(CFG).items():
        assert abs(counts.get(k, 0) / len(seeds) - p) < 0.01
    assert d1["poles"].shape == (len(seeds), MAX_POLES, 3)
    assert ((d1["start"][:, 1] >= -0.3) & (d1["start"][:, 1] <= 0.3)).all()
    assert (d1["start"][:, 2].abs() <= math.radians(10) + 1e-6).all() and (d1["start"][:, 0] == CFG.start_x).all()
    assert (d1["goal"][:, 0] == CFG.length - CFG.goal_x_from_end).all()


def test_sampled_pole_table_matches_the_geometry():
    seeds = torch.arange(200, dtype=torch.int64)
    d = sample_episodes(CFG, seeds)
    for i in range(len(seeds)):
        g = build_geometry(episode_key(d, i), CFG)
        act = d["poles"][i][d["poles"][i, :, 2] > 0].numpy()
        assert act.shape == g.poles.shape and np.allclose(act, g.poles, atol=1e-5)


# ------------------------------------------------------------------------------------------- scene module (Kit-free) --
def test_scene_module_registered_and_walls_match_layout():
    from st_nav.geometry.analytic2d import walls_from_specs
    from st_nav.scenes import get_scene
    from st_nav.scenes import sectioned_corridor as SCOR
    m = get_scene("sectioned_corridor")
    assert m is SCOR and not m.HAS_BAFFLES and m.MOVING_OBSTACLES == ()
    assert m.RUNTIME == "st_nav.envs.sectioned_corridor_scene:SectionedCorridorScene"
    assert m.WALLS == SCOR.walls_env_local(CFG)
    w = walls_from_specs(m.WALLS, default_thickness=CFG.wall_thickness)
    # inner faces: side walls at y = +-W/2, end walls at x = +-L/2 (env-local, corridor centred)
    side, ends = w[:2], w[2:]
    assert torch.allclose(side[:, 1].abs() - side[:, 3], torch.full((2,), CFG.width / 2))
    assert torch.allclose(ends[:, 0].abs() - ends[:, 3], torch.full((2,), CFG.length / 2))
    # the analytic wall clearance at the start / goal centres equals the standalone geometry's
    from st_nav.geometry.analytic2d import wall_clearance
    for x, y in (CFG.start_center, CFG.goal_center):
        g = build_geometry(enumerate_keys(CFG)[0], CFG)
        ref = CS.Obstacles(g.boxes).clearance(np.array([[x, y]]))[0]
        env = float(wall_clearance(torch.tensor([[x - CFG.length / 2, y]]), w[None])[0])
        assert math.isclose(env, ref, abs_tol=1e-6)
    ex = SCOR.extent_env_local(CFG)
    assert math.isclose(ex[1] - ex[0], 6.3) and math.isclose(ex[3] - ex[2], 1.8)
