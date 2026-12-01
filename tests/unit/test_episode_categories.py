"""Episode categories of the 7.0 m sectioned corridor (region-based start / goal / heading sampling,
st_nav.scenes.sectioned.geometry.sample_region_episodes) and the stratified sec3_c120 protocol. Kit-free."""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch
from scipy.stats import ks_2samp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from Navigation.evaluation.sectioned_protocol import protocol_episodes  # noqa: E402
from st_nav.scenes.sectioned.config import ENV_SECTION_LENGTHS, LayoutCfg, env_layout_defaults  # noqa: E402
from st_nav.scenes.sectioned.geometry import sample_episodes  # noqa: E402

BANK = "Navigation/layouts/zigzag_jitter/zigzag_dx10_dy2.json"
ENV3 = LayoutCfg(section_lengths=ENV_SECTION_LENGTHS, pole_jitter_bank=BANK, **env_layout_defaults(ENV_SECTION_LENGTHS))
REG = {"A": (0.4, 2.0, -0.45, 0.45), "B": (5.0, 6.6, -0.45, 0.45)}
N = 200_000
SEEDS = torch.arange(N, dtype=torch.int64) * 7919 + 12345


@pytest.fixture(scope="module")
def draw():
    d = sample_episodes(ENV3, SEEDS)
    return {k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}


def inside(p, r, eps=1e-6):
    return (p[:, 0] >= r[0] - eps) & (p[:, 0] <= r[1] + eps) & (p[:, 1] >= r[2] - eps) & (p[:, 1] <= r[3] + eps)


def farthest(p, r):
    return np.hypot(np.maximum(p[:, 0] - r[0], r[1] - p[:, 0]), np.maximum(p[:, 1] - r[2], r[3] - p[:, 1]))


def test_defaults_and_6m_unchanged():
    assert ENV3.start_regions == (("A", 0.4, 2.0, -0.45, 0.45), ("B", 5.0, 6.6, -0.45, 0.45))
    assert ENV3.episode_categories == (("A", "A", 0.25), ("B", "B", 0.25), ("A", "B", 0.25), ("B", "A", 0.25))
    assert ENV3.min_goal_distance_same_region == 1.0
    four = LayoutCfg(**env_layout_defaults((0.8, 2.2, 2.2, 0.8)))
    doc = json.load(open(os.path.join(ROOT, "Navigation", "layouts", "sectioned_v2", "layouts.json")))
    assert four == LayoutCfg() and four.digest() == doc["cfg_digest"]                        # 6.0 m digest unchanged
    d = sample_episodes(four, SEEDS[:5000])
    assert (d["category_index"] == -1).all() and np.allclose(d["start"][:, 0].numpy(), 0.4)   # legacy start / goal rule
    assert np.allclose(d["goal"][:, 0].numpy(), 5.6)


def test_categories_regions_distance_heading(draw):
    c, st, gl = draw["category_index"], draw["start"], draw["goal"]
    freq = np.bincount(c, minlength=4) / N
    assert np.allclose(freq, 0.25, atol=0.005), freq
    for i, (a, b, _) in enumerate(ENV3.episode_categories):
        m = c == i
        assert inside(st[m], REG[a]).all() and inside(gl[m], REG[b]).all()
        dist = np.hypot(*(gl[m] - st[m, :2]).T)
        assert dist.min() >= (1.0 - 1e-5 if a == b else 3.0)
        head = np.degrees(np.angle(np.exp(1j * (st[m, 2] - np.arctan2(gl[m, 1] - st[m, 1], gl[m, 0] - st[m, 0])))))
        assert head.min() >= -10.0 - 1e-3 and head.max() <= 10.0 + 1e-3 and head.min() < -9.9 and head.max() > 9.9
        if a == b:                                       # never a start without a valid goal (the central patch)
            assert (farthest(st[m], REG[a]) >= 1.0).all()


def test_deterministic_and_independent_of_poles(draw):
    d2 = sample_episodes(ENV3, SEEDS[:3000])
    assert np.array_equal(d2["start"].numpy(), draw["start"][:3000]) and np.array_equal(d2["goal"].numpy(), draw["goal"][:3000])
    nb = LayoutCfg(section_lengths=ENV_SECTION_LENGTHS, **env_layout_defaults(ENV_SECTION_LENGTHS))   # without the bank
    d3 = sample_episodes(nb, SEEDS[:3000])
    assert np.array_equal(d3["start"].numpy(), draw["start"][:3000]) and np.array_equal(d3["category_index"].numpy(),
                                                                                      draw["category_index"][:3000])


def brute_force_same_region(r, n, rng, d=1.0, slack=1e-3):
    """Reference: start uniform over the starts admitting a goal >= d (+ slack), goal by rejection (unbounded)."""
    st, gl = [], []
    while len(st) < n:
        p = np.c_[rng.uniform(r[0], r[1], 4096), rng.uniform(r[2], r[3], 4096)]
        p = p[farthest(p, r) >= d + slack]
        for s in p:
            while True:
                g = np.array([rng.uniform(r[0], r[1]), rng.uniform(r[2], r[3])])
                if np.hypot(*(g - s)) >= d:
                    break
            st.append(s)
            gl.append(g)
            if len(st) == n:
                break
    return np.array(st), np.array(gl)


def test_same_region_matches_rejection_reference(draw):
    """The exact (no-loop) goal sampler reproduces brute-force rejection sampling (start x / y, goal x / y, distance)."""
    m = draw["category_index"] == 0
    st, gl = draw["start"][m][:20000, :2], draw["goal"][m][:20000]
    rs, rg = brute_force_same_region(REG["A"], 20000, np.random.default_rng(0))
    for a, b, nm in ((st[:, 0], rs[:, 0], "start x"), (st[:, 1], rs[:, 1], "start y"), (gl[:, 0], rg[:, 0], "goal x"),
                     (gl[:, 1], rg[:, 1], "goal y"), (np.hypot(*(gl - st).T), np.hypot(*(rg - rs).T), "distance")):
        assert ks_2samp(a, b).pvalue > 1e-3, nm


def test_configurable_and_validated():
    cfg = LayoutCfg(section_lengths=ENV_SECTION_LENGTHS, start_regions=ENV3.start_regions,
                    episode_categories=(("A", "A", 0.5), ("A", "B", 0.5)))
    d = sample_episodes(cfg, SEEDS[:20000])
    f = np.bincount(d["category_index"].numpy(), minlength=2) / 20000
    assert np.allclose(f, 0.5, atol=0.02) and cfg.category_names == ("A->A", "A->B")
    assert inside(d["start"].numpy(), REG["A"]).all()
    for bad in [dict(episode_categories=(("A", "A", 0.5), ("A", "B", 0.6))),
                dict(episode_categories=(("A", "C", 1.0),)),
                dict(episode_categories=(("A", "A", 1.0),), min_goal_distance_same_region=2.0),
                dict(episode_categories=())]:
        with pytest.raises(ValueError):
            LayoutCfg(section_lengths=ENV_SECTION_LENGTHS, start_regions=ENV3.start_regions, **bad)
    with pytest.raises(ValueError):
        LayoutCfg(section_lengths=ENV_SECTION_LENGTHS, start_regions=(("A", 0.4, 7.5, -0.45, 0.45),),
                  episode_categories=(("A", "A", 1.0),))


def test_protocol_sec3_c120():
    e = protocol_episodes(ENV3, "sec3_c120")
    assert len(e) == 120 and e == protocol_episodes(ENV3, "sec3_c120")
    assert [x["category"] for x in e] == [c for c in ENV3.category_names for _ in range(30)]
    for x in e:
        a, b = x["category"].split("->")
        s, g = np.array(x["start"][:2]), np.array(x["goal"])
        assert inside(s[None], REG[a]).all() and inside(g[None], REG[b]).all()
        assert np.hypot(*(g - s)) >= (1.0 - 1e-5 if a == b else 3.0)
        dyaw = math.degrees(math.remainder(x["start"][2] - math.atan2(g[1] - s[1], g[0] - s[0]), 2 * math.pi))
        assert abs(dyaw) <= 10.0 + 1e-3
    six = protocol_episodes(LayoutCfg(), "sec_c120")
    assert len(six) == 120 and {x["category"] for x in six} == {""}


def test_sec_c120_matches_recorded_nav06_evaluation():
    """The 6.0 m protocol still produces exactly the episodes of the recorded NAV06 evaluation."""
    import csv
    import glob
    f = sorted(glob.glob(os.path.join(ROOT, "Navigation", "eval_3d", "NAV06_*", "sec_c120", "*model_1999", "episodes.csv")))
    if not f:
        pytest.skip("no recorded NAV06 sec_c120 evaluation")
    rows = list(csv.DictReader(open(f[0])))
    e = protocol_episodes(LayoutCfg(), "sec_c120")
    assert len(rows) == len(e) == 120
    for r, x in zip(rows, e):
        assert r["layout_id"] == x["layout_id"]
        assert np.allclose([float(r["start_x"]), float(r["start_y"]), float(r["start_theta"]), float(r["goal_x"]),
                            float(r["goal_y"])], [*x["start"], *x["goal"]], atol=1e-5)


# ------------------------------------------------------------------------------ starts inside the pole section --
CAT6 = (("A", "A", 0.15, 10.0), ("B", "B", 0.15, 10.0), ("A", "B", 0.25, 10.0), ("B", "A", 0.25, 10.0),
        ("P", "A", 0.10, 30.0), ("P", "B", 0.10, 30.0))
PCFG = LayoutCfg(section_lengths=ENV_SECTION_LENGTHS, pole_jitter_bank=BANK, family_probs=ENV3.family_probs,
                 family_variants=ENV3.family_variants,
                 start_regions=ENV3.start_regions + (("P", 2.4, 4.6, -0.45, 0.45),), episode_categories=CAT6,
                 min_goal_distance_same_region=1.0, start_min_clearance=0.07)


def test_sec3_c120_matches_recorded_nav14_evaluation():
    """The 4-category sampler (NAV14-NAV17) is unchanged: same episodes as the recorded NAV14 evaluation."""
    import csv
    import glob
    f = sorted(glob.glob(os.path.join(ROOT, "Navigation", "eval_3d", "NAV14_*", "sec3_c120", "*", "episodes.csv")))
    if not f:
        pytest.skip("no recorded NAV14 sec3_c120 evaluation")
    rows = list(csv.DictReader(open(f[0])))
    e = protocol_episodes(ENV3, "sec3_c120")
    assert len(rows) == len(e) == 120
    for r, x in zip(rows, e):
        assert r["category"] == x["category"]
        assert np.allclose([float(r["start_x"]), float(r["start_y"]), float(r["start_theta"]), float(r["goal_x"]),
                            float(r["goal_y"])], [*x["start"], *x["goal"]], atol=1e-5)
    assert protocol_episodes(PCFG, "sec3_c120") == e          # NAV18+ evaluate the same 4 x 30 episodes


def test_pole_section_starts():
    d = sample_episodes(PCFG, SEEDS)
    c, st, gl, poles = (d[k].numpy() for k in ("category_index", "start", "goal", "poles"))
    f = np.bincount(c, minlength=6) / N
    assert np.allclose(f, [0.15, 0.15, 0.25, 0.25, 0.10, 0.10], atol=0.005), f
    head = np.degrees(np.angle(np.exp(1j * (st[:, 2] - np.arctan2(gl[:, 1] - st[:, 1], gl[:, 0] - st[:, 0])))))
    for i, (a, b, _, nz) in enumerate(CAT6):
        m = c == i
        assert inside(st[m], dict(REG, P=(2.4, 4.6, -0.45, 0.45))[a]).all() and inside(gl[m], REG[b]).all()
        assert np.abs(head[m]).max() <= nz + 1e-3 and np.abs(head[m]).max() > nz - 0.2
        dist = np.hypot(*(gl[m] - st[m, :2]).T)
        assert dist.min() >= 1.0 - 1e-5
    m = c >= 4                                                  # P starts: clearance to the displaced poles and walls
    p = poles[m]
    act = p[..., 2] > 0
    dp = np.hypot(st[m, None, 0] - p[..., 0], st[m, None, 1] - p[..., 1]) - p[..., 2]
    dp = np.where(act, dp, 9.0).min(1)
    clr = np.minimum(dp, 0.75 - np.abs(st[m, 1])) - 0.177
    assert clr.min() >= 0.07 - 1e-5
    a_starts = st[c == 0, :2]                                   # A / B starts: no clearance-induced change
    assert inside(a_starts, REG["A"]).all()


def test_pole_start_goals_match_rejection_reference():
    """P -> A goals: exact sampler vs brute-force rejection of uniform goals within 1.0 m (given the same starts)."""
    d = sample_episodes(PCFG, SEEDS)
    m = (d["category_index"] == 4).numpy()
    st, gl = d["start"].numpy()[m][:20000, :2], d["goal"].numpy()[m][:20000]
    rng = np.random.default_rng(1)
    ref = []
    for s in st:
        while True:
            g = np.array([rng.uniform(0.4, 2.0), rng.uniform(-0.45, 0.45)])
            if np.hypot(*(g - s)) >= 1.0:
                ref.append(g)
                break
    ref = np.array(ref)
    assert ks_2samp(gl[:, 0], ref[:, 0]).pvalue > 1e-3 and ks_2samp(gl[:, 1], ref[:, 1]).pvalue > 1e-3


def test_pole_region_requires_clearance():
    with pytest.raises(ValueError):
        LayoutCfg(section_lengths=ENV_SECTION_LENGTHS, start_regions=PCFG.start_regions, episode_categories=CAT6)
    assert "start_min_clearance" not in ENV3.to_dict() and PCFG.to_dict()["start_min_clearance"] == 0.07


# ------------------------------------------------------------------------------------------------ sec3p_c180 --
def test_sec3p_c180():
    from Navigation.evaluation.sectioned_protocol import PROTOCOLS, default_protocol, layout_episodes
    e = protocol_episodes(ENV3, "sec3p_c180")
    assert default_protocol(ENV3) == "sec3p_c180" and PROTOCOLS["sec3p_c180"]["seed"] == 7000 and len(e) == 180
    cats = ["A->A", "B->B", "A->B", "B->A", "P->A", "P->B"]
    assert [x["category"] for x in e] == [c for c in cats for _ in range(30)]
    assert [x["group"] for x in e] == ["intra"] * 60 + ["inter"] * 60 + ["pole_start"] * 60
    assert protocol_episodes(PCFG, "sec3p_c180") == e                  # same episodes whatever the model's training
    assert e == protocol_episodes(ENV3, "sec3p_c180")                   # deterministic
    disp = json.load(open(os.path.join(ROOT, BANK)))["displacements"]
    nom = np.array([[2.675, 0.39], [3.225, -0.10], [3.775, 0.10], [4.325, -0.39]])
    for x in e:
        a, b = x["category"].split("->")
        s, g, p = np.array(x["start"][:2]), np.array(x["goal"]), np.array(x["poles"])
        assert np.allclose(p, nom + np.array(disp[x["jitter_index"]]), atol=1e-5)   # displaced poles from the pool
        assert inside(s[None], dict(REG, P=(2.4, 4.6, -0.45, 0.45))[a]).all() and inside(g[None], REG[b]).all()
        assert np.hypot(*(g - s)) >= (1.0 - 1e-5 if (a == b or a == "P") else 3.0)
        dyaw = math.degrees(math.remainder(x["start"][2] - math.atan2(g[1] - s[1], g[0] - s[0]), 2 * math.pi))
        assert abs(dyaw) <= (30.0 if a == "P" else 10.0) + 1e-3
        clr = min(np.min(np.hypot(*(p - s).T)) - 0.04, 0.75 - abs(s[1])) - 0.177
        assert clr >= (0.07 - 1e-5 if a == "P" else 0.12)
    assert len({x["jitter_index"] for x in e}) > 150                   # displacements vary across episodes
    t = layout_episodes(e)
    assert len(t[0]) == 7 and t[0][6] == e[0]["poles"]
    with pytest.raises(ValueError):
        protocol_episodes(LayoutCfg(), "sec3p_c180")                    # 4-section corridor
