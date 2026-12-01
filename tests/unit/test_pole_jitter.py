"""Per-episode pole displacements from a validated bank (LayoutCfg.pole_jitter_bank, st_nav.scenes.sectioned.geometry).
Kit-free (numpy, torch CPU)."""
import json
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))
sys.dont_write_bytecode = True
from st_nav.scenes.sectioned.config import LayoutCfg  # noqa: E402
from st_nav.scenes.sectioned.geometry import (LayoutKey, build_geometry, episode_key, load_jitter_bank,  # noqa: E402
                                              pole_section_center, sample_episodes)
from st_nav.scenes.sectioned.templates import variants  # noqa: E402

BANK = os.path.join(ROOT, "Navigation", "layouts", "zigzag_jitter", "zigzag_dx10_dy2.json")
SEEDS = torch.arange(20000, dtype=torch.int64) * 7919 + 12345


def geometry(cfg):
    return {"section_lengths": list(cfg.section_lengths), "width": cfg.width, "wall_thickness": cfg.wall_thickness,
            "footprint_radius": cfg.footprint_radius, "safety_margin": cfg.safety_margin, "pole_radius": cfg.pole_radius}


@pytest.fixture
def bank(tmp_path):
    rng = np.random.default_rng(0)
    disp = np.stack([rng.uniform(-0.10, 0.10, (50, 4)), rng.uniform(-0.02, 0.02, (50, 4))], -1)
    doc = {"format": "st_nav.pole_jitter_bank/1", "family": "zigzag", "reference_variant": "base",
           "geometry": geometry(LayoutCfg()), "nominal_points": variants("zigzag")["base"].tolist(),
           "displacements": disp.tolist()}
    p = tmp_path / "bank.json"
    p.write_text(json.dumps(doc))
    return str(p), disp


def nominal_poles(draw, i, cfg):
    k = episode_key(draw, i)
    return build_geometry(k, cfg).poles, k


def test_default_unchanged_and_digest():
    cfg = LayoutCfg()
    assert "pole_jitter_bank" not in cfg.to_dict()                       # nominal digests unchanged
    doc = json.load(open(os.path.join(ROOT, "Navigation", "layouts", "sectioned_v2", "layouts.json")))
    assert cfg.digest() == doc["cfg_digest"]
    d = sample_episodes(cfg, SEEDS[:500])
    assert (d["jitter_index"] == -1).all()
    for i in range(0, 500, 7):
        p, _ = nominal_poles(d, i, cfg)
        assert np.allclose(d["poles"][i, :len(p)].numpy(), p, atol=1e-6)


def test_bank_draws(bank):
    path, disp = bank
    cfg0, cfg = LayoutCfg(), LayoutCfg(pole_jitter_bank=path)
    assert cfg.to_dict()["pole_jitter_bank"] == path and LayoutCfg.from_dict(cfg.to_dict()) == cfg
    d0, d = sample_episodes(cfg0, SEEDS), sample_episodes(cfg, SEEDS)
    for k in ("family_index", "variant_index", "poles_first", "start", "goal"):      # every other draw unchanged
        assert torch.equal(d0[k], d[k]), k
    assert torch.equal(d["poles"], sample_episodes(cfg, SEEDS)["poles"])              # deterministic
    zz = [i for i in range(len(SEEDS)) if episode_key(d, i).family == "zigzag"]
    other = [i for i in range(len(SEEDS)) if episode_key(d, i).family != "zigzag"]
    assert torch.equal(d["poles"][other], d0["poles"][other]) and (d["jitter_index"][other] == -1).all()
    used = d["jitter_index"][zz]
    assert (used >= 0).all() and len(torch.unique(used)) == len(disp)                  # every entry reachable
    for i in zz[:300]:
        k = episode_key(d, i)
        j = int(d["jitter_index"][i])
        sy = -1.0 if k.variant == "mirror" else 1.0
        want = variants("zigzag")[k.variant] + disp[j] * np.array([1.0, sy])
        want = want + np.array([pole_section_center(cfg, k.order), 0.0])
        assert np.allclose(d["poles"][i, :, :2].numpy(), want, atol=1e-5)
        dd = d["poles"][i, :, :2].numpy() - d0["poles"][i, :, :2].numpy()
        assert (np.abs(dd[:, 0]) <= 0.10 + 1e-6).all() and (np.abs(dd[:, 1]) <= 0.02 + 1e-6).all()
    counts = np.bincount(used.numpy(), minlength=len(disp))                           # uniform over the bank
    assert counts.min() > 0.5 * counts.mean() and counts.max() < 1.5 * counts.mean()


def test_bank_rejects_other_geometry(bank, tmp_path):
    path, _ = bank
    d = json.load(open(path))
    d["geometry"]["width"] = 1.6
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        load_jitter_bank(LayoutCfg(pole_jitter_bank=str(p)))
    with pytest.raises(FileNotFoundError):
        load_jitter_bank(LayoutCfg(pole_jitter_bank=str(tmp_path / "missing.json")))


@pytest.mark.skipif(not os.path.exists(BANK), reason="generated bank not present")
def test_generated_bank_entries_revalidate():
    """A few entries of the generated bank pass the validator's requirements in both orders (the full check is the
    generator's; ~2 s per validation)."""
    from st_nav.scenes.sectioned.validate import validate
    b = load_jitter_bank(LayoutCfg(pole_jitter_bank=BANK))
    disp = b["disp"]
    assert (np.abs(disp[..., 0]) <= 0.10).all() and (np.abs(disp[..., 1]) <= 0.02).all()
    nom = variants("zigzag")["base"]
    for j in np.random.default_rng(1).choice(len(disp), 2, replace=False):
        for order in ("poles_first", "poles_second"):
            for v, sy in (("base", 1.0), ("mirror", -1.0)):
                pts = variants("zigzag")[v] + disp[j] * np.array([1.0, sy])
                r = validate(build_geometry(LayoutKey(order, "zigzag", v), LayoutCfg(), pts))
                assert r["valid"] and r["metrics"]["meets_requirements"], (j, order, v, r["reasons"])
                gl, gr = 0.75 - pts[0, 1] * sy - 0.04, 0.75 + pts[3, 1] * sy - 0.04
                assert max(gl, gr) < 0.354                                              # blocked passages stay blocked
    assert np.allclose(nom, variants("zigzag")["base"])
