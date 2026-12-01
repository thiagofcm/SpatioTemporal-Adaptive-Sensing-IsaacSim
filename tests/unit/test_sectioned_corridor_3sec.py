"""3-section sectioned corridor (empty A | poles | empty B, the environment default since the redesign) and the local
pole-section compatibility check of the displacement bank. Kit-free (numpy, torch CPU)."""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from Navigation.evaluation.sectioned_protocol import (PROTOCOLS, default_protocol, layout_episodes,  # noqa: E402
                                                      protocol_episodes, protocol_for_run)
from st_nav.scenes.sectioned.config import ENV_SECTION_LENGTHS, ORDER_MIDDLE, LayoutCfg, env_layout_defaults  # noqa: E402
from st_nav.scenes.sectioned.geometry import (LayoutKey, build_geometry, enumerate_keys, episode_geometry,  # noqa: E402
                                              episode_key, key_probabilities, load_jitter_bank, sample_episodes)
from st_nav.scenes.sectioned.templates import variants  # noqa: E402

BANK = "Navigation/layouts/zigzag_jitter/zigzag_dx10_dy2.json"
CFG3 = LayoutCfg(section_lengths=ENV_SECTION_LENGTHS)
SEEDS = torch.arange(20000, dtype=torch.int64) * 7919 + 12345


def test_geometry_and_keys():
    assert ENV_SECTION_LENGTHS == (2.4, 2.2, 2.4) and math.isclose(CFG3.length, 7.0)
    b = CFG3.section_bounds
    assert np.allclose(b, ((0, 2.4), (2.4, 4.6), (4.6, 7.0)))
    assert CFG3.orders == (ORDER_MIDDLE,) and LayoutCfg().orders == ("poles_first", "poles_second")
    keys = enumerate_keys(CFG3)
    assert [k.order for k in keys] == [ORDER_MIDDLE] * 6 and len({(k.family, k.variant) for k in keys}) == 6
    p = key_probabilities(CFG3)
    assert math.isclose(sum(p.values()), 1.0) and all(math.isclose(v, 1 / 6) for v in p.values())
    g = build_geometry(LayoutKey(ORDER_MIDDLE, "zigzag", "base"), CFG3)
    assert np.allclose(g.poles[:, :2], variants("zigzag")["base"] + [3.5, 0.0])      # centred in the 7 m corridor
    with pytest.raises(ValueError):
        LayoutCfg(section_lengths=(2.4, 2.2))


def test_sampler_3sec():
    d = sample_episodes(CFG3, SEEDS)
    ids = [episode_key(d, i).id for i in range(len(SEEDS))]
    assert all(i.endswith("_poles_middle") for i in ids)
    assert bool(d["poles_first"].all())
    act = d["poles"][..., 2] > 0
    assert float(d["poles"][..., 0][act].min()) > 2.4 and float(d["poles"][..., 0][act].max()) < 4.6
    assert np.allclose(d["start"][:, 0].numpy(), 0.4) and np.allclose(d["goal"][:, 0].numpy(), 6.6)
    for i in range(0, 2000, 37):                                     # nominal templates without a bank
        assert np.allclose(d["poles"][i, :len(build_geometry(episode_key(d, i), CFG3).poles)].numpy(),
                           build_geometry(episode_key(d, i), CFG3).poles, atol=1e-6)


def test_bank_local_compatibility():
    cfg = LayoutCfg(section_lengths=ENV_SECTION_LENGTHS, pole_jitter_bank=BANK)
    b = load_jitter_bank(cfg)                                        # validated in the 6 m corridor, same pole section
    d0, d = sample_episodes(CFG3, SEEDS), sample_episodes(cfg, SEEDS)
    zz = [i for i in range(len(SEEDS)) if episode_key(d, i).family == "zigzag"]
    for i in zz[:200]:
        k = episode_key(d, i)
        j = int(d["jitter_index"][i])
        sy = -1.0 if k.variant == "mirror" else 1.0
        want = variants("zigzag")[k.variant] + b["disp"][j] * np.array([1.0, sy]) + [3.5, 0.0]
        assert np.allclose(d["poles"][i, :, :2].numpy(), want, atol=1e-5)
        assert np.allclose(episode_geometry(cfg, d, i).poles[:, :2], want, atol=1e-6)
    for k in ("family_index", "variant_index", "poles_first", "start", "goal"):
        assert torch.equal(d0[k], d[k])
    for bad in ((2.4, 2.0, 2.4), (0.2, 2.2, 2.4), (0.8, 2.2, 2.0, 0.8)):   # other pole section / neighbour too short
        with pytest.raises(ValueError):
            load_jitter_bank(LayoutCfg(section_lengths=bad, pole_jitter_bank=BANK))
    for ok in ((0.8, 2.2, 2.2, 0.8), (1.0, 2.2, 1.0)):
        load_jitter_bank(LayoutCfg(section_lengths=ok, pole_jitter_bank=BANK))
    with pytest.raises(ValueError):
        load_jitter_bank(LayoutCfg(section_lengths=ENV_SECTION_LENGTHS, width=1.6, pole_jitter_bank=BANK))


def test_verification_file():
    v = json.load(open(os.path.join(ROOT, "Navigation", "layouts", "sectioned_v3", "zigzag_jitter_verification.json")))
    assert v["corridor"]["section_lengths"] == list(ENV_SECTION_LENGTHS) and v["accepted"] == v["entries"] == 1079


ENV3 = LayoutCfg(section_lengths=ENV_SECTION_LENGTHS, pole_jitter_bank=BANK, **env_layout_defaults(ENV_SECTION_LENGTHS))


def test_env_default_zigzag_base_only():
    """7.0 m environment default: zigzag base variant only, probability 1; the 6.0 m corridor keeps its sampling."""
    assert [k.id for k in enumerate_keys(ENV3)] == ["zigzag-base_poles_middle"]
    assert key_probabilities(ENV3) == {"zigzag-base_poles_middle": 1.0}
    d = sample_episodes(ENV3, SEEDS)
    assert {episode_key(d, i).id for i in range(len(SEEDS))} == {"zigzag-base_poles_middle"}
    j = d["jitter_index"]
    assert (j >= 0).all() and len(torch.unique(j)) == 1079                                # every bank entry drawn
    c = np.bincount(j.numpy(), minlength=1079)
    assert c.min() > 0 and c.max() < 3 * c.mean()
    for i in range(0, 500, 13):                                                            # base template + displacement
        want = variants("zigzag")["base"] + load_jitter_bank(ENV3)["disp"][int(j[i])] + [3.5, 0.0]
        assert np.allclose(d["poles"][i, :, :2].numpy(), want, atol=1e-5)
    d0 = sample_episodes(LayoutCfg(section_lengths=ENV_SECTION_LENGTHS), SEEDS)           # layout draws unchanged
    assert torch.equal(d0["poles_first"], d["poles_first"]) and ENV3.category_names == ("A->A", "B->B", "A->B", "B->A")
    four = env_layout_defaults((0.8, 2.2, 2.2, 0.8))
    cfg4 = LayoutCfg(**four)
    assert cfg4 == LayoutCfg() and cfg4.digest() == LayoutCfg().digest() and len(enumerate_keys(cfg4)) == 12
    assert "family_variants" not in LayoutCfg().to_dict() and ENV3.to_dict()["family_variants"]
    e = protocol_episodes(ENV3, "sec3_c120")
    assert len(e) == 120 and {x["layout_id"] for x in e} == {"zigzag-base_poles_middle"}
    assert [x["category"] for x in e] == [c for c in ENV3.category_names for _ in range(30)]
    with pytest.raises(ValueError):
        LayoutCfg(family_variants=(("zigzag", ("reverse",)),))


def test_protocols():
    e = protocol_episodes(CFG3, "sec3_c120")
    assert len(e) == 120 and default_protocol(CFG3) == "sec3p_c180" and default_protocol(LayoutCfg()) == "sec_c120"
    assert [x["layout_id"] for x in e] == [k.id for k in enumerate_keys(CFG3) for _ in range(20)]
    assert e == protocol_episodes(CFG3, "sec3_c120") and len(layout_episodes(e)) == 120
    assert PROTOCOLS["sec3_c120"]["timeout_s"] == 60.0
    with pytest.raises(ValueError):
        protocol_episodes(CFG3, "sec_c120")
    with pytest.raises(ValueError):
        protocol_episodes(LayoutCfg(), "sec3_c120")
    assert protocol_for_run({}) == "sec3p_c180"
    assert protocol_for_run({"layout.section_lengths": [0.8, 2.2, 2.2, 0.8]}) == "sec_c120"
