"""varsec_bank layout mode (Kit-free): bank contents and safe fallback starts, sampler behaviour, template mode intact.

    bin/isaacrun -g 0 -- python -m pytest -q tests/unit/test_varsec_bank.py
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))
from st_nav.scenes.sectioned.config import LayoutCfg  # noqa: E402
from st_nav.scenes.sectioned import geometry as GM  # noqa: E402

BANK = "Navigation/layouts/varsec_v1"
REGIONS = (("A", 0.4, 2.0, -0.45, 0.45), ("B", 5.0, 6.6, -0.45, 0.45), ("P", 2.4, 4.6, -0.45, 0.45))
CATS = (("A", "B", 0.35, 10.0), ("B", "A", 0.35, 10.0), ("P", "A", 0.15, 30.0), ("P", "B", 0.15, 30.0))
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(ROOT, BANK)), reason="varsec_v1 bank not built")


def cfg(split="train", **kw):
    return LayoutCfg(section_lengths=(2.4, 2.2, 2.4), start_regions=REGIONS, episode_categories=CATS,
                     min_goal_distance_same_region=1.0, start_min_clearance=kw.pop("clear", 0.07),
                     pole_layout_mode="varsec_bank", pole_bank=BANK, pole_bank_split=split, **kw)


def clearance(L, xy, poles_xy, n):
    """Footprint clearance of points xy (M, 2) to the walls and the first n[m] poles of each row."""
    c = np.minimum(L.width / 2 - np.abs(xy[:, 1]), np.minimum(xy[:, 0], L.length - xy[:, 0]))
    d = np.hypot(xy[:, None, 0] - poles_xy[:, :, 0], xy[:, None, 1] - poles_xy[:, :, 1]) - L.pole_radius
    d = np.where(np.arange(poles_xy.shape[1])[None] < n[:, None], d, np.inf)
    return np.minimum(c, d.min(1)) - L.footprint_radius


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_bank_fallback_starts_safe(split):
    L = cfg(split)
    b = GM.load_varsec_bank(L)
    n = b["n_poles"]
    assert (np.isnan(b["poles"]) == (np.arange(12)[None, :, None] >= n[:, None, None])).all()   # padding = inactive
    fb = b["p_fallback"]
    assert (fb[:, 0] >= b["x0"]).all() and (fb[:, 0] <= b["x1"]).all() and (np.abs(fb[:, 1]) <= 0.45).all()
    assert clearance(L, fb, np.nan_to_num(b["poles"], nan=1e3), n).min() >= L.start_min_clearance
    # goals >= 1.0 m exist in A and in B from every fallback start
    for lo, hi in ((0.4, b["x0"] - 0.4), (b["x1"] + 0.4, 6.6)):
        far = np.hypot(np.maximum(np.abs(fb[:, 0] - lo), np.abs(fb[:, 0] - hi)), np.abs(fb[:, 1]) + 0.45)
        assert far.min() >= 1.0


def test_fallback_path_used_and_safe():
    """Required start clearance raised to 0.19 m: many random pole-section candidates fail; the bank's fallback (>= 0.196 m)
    is used, never an invalid candidate; every start keeps >= 0.07 m."""
    L = cfg("train", clear=0.19)
    seeds = torch.arange(40000, dtype=torch.int64) * 7 + 3
    d = GM.sample_episodes(L, seeds, category=torch.full((40000,), 2))        # P->A
    assert int(d["start_fallback"].sum()) > 0 and int(d["start_unresolved"].sum()) == 0
    st = d["start"][:, :2].numpy()
    P = d["poles"].numpy()
    c = clearance(L, st, P[..., :2], (P[..., 2] > 0).sum(1))
    assert c.min() >= 0.07


def test_sampler_shares_and_regions():
    L = cfg("train")
    d = GM.sample_episodes(L, torch.arange(60000, dtype=torch.int64) * 13 + 1)
    cat = d["category_index"].numpy()
    share = np.bincount(cat, minlength=4) / len(cat)
    assert np.allclose(share, [0.35, 0.35, 0.15, 0.15], atol=0.01)
    b = GM.load_varsec_bank(L)
    conf = b["config"][d["bank_index"].numpy()]
    cs = np.bincount(conf) / len(conf)
    assert np.allclose(cs[cs > 0], 1 / 24, atol=0.004) and (cs > 0).sum() == 24
    st, gl, sec = d["start"].numpy(), d["goal"].numpy(), d["section"].numpy()
    a = cat == 0                                                             # A->B
    assert (st[a, 0] <= sec[a, 0] - 0.4 + 1e-5).all() and (gl[a, 0] >= sec[a, 1] + 0.4 - 1e-5).all()
    p = cat >= 2                                                             # P starts: inside the section, goals >= 1 m
    assert (st[p, 0] >= sec[p, 0] - 1e-5).all() and (st[p, 0] <= sec[p, 1] + 1e-5).all()
    assert np.hypot(*(gl[p] - st[p, :2]).T).min() >= 1.0 - 1e-4
    assert int(d["start_unresolved"].sum()) == 0
    n = d["n_poles"].numpy()
    assert ((d["poles"][..., 2].numpy() > 0).sum(1) == n).all()


def test_template_mode_digest_unchanged():
    L = LayoutCfg(section_lengths=(2.4, 2.2, 2.4), family_probs=(("zigzag", 1.0), ("diagonal", 0.0), ("triangle", 0.0), ("row", 0.0)),
                  family_variants=(("zigzag", ("base",)),), pole_jitter_bank="Navigation/layouts/zigzag_jitter/zigzag_dx10_dy2.json",
                  start_regions=REGIONS, episode_categories=(("A", "A", 0.15, 10.0), ("B", "B", 0.15, 10.0), ("A", "B", 0.25, 10.0),
                                                            ("B", "A", 0.25, 10.0), ("P", "A", 0.10, 30.0), ("P", "B", 0.10, 30.0)),
                  min_goal_distance_same_region=1.0, start_min_clearance=0.07, start_yaw_noise_deg=10.0)
    assert L.digest() == "2b5ae48a0813"                                      # NAV18's stored layout digest
    assert "pole_layout_mode" not in L.to_dict()
