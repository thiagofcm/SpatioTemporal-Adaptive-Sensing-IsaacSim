"""Spatial-resolution study (NAV22 / NAV23 / NAV24): sensor presets r4_sparse_{4,3,2}x10 and the copied sparse pipelines
Navigation/training/sparse{4,3,2}/ (encoders, models). The dense (15 x 10) and sparse (5 x 10) pipelines are unchanged.
Kit-free (torch, rsl_rl, tensordict, yaml)."""
import importlib
import math
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml
from tensordict import TensorDict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from st_nav.sensors.ray_tables import LIDAR3D_PRESETS, lidar3d_preset_grid  # noqa: E402

COLS = (4, 3, 2)
EXPECTED_PARAMS = {15: 121728, 5: 146304, 4: 121728, 3: 97152, 2: 72576}    # 23296 conv + flatten * 128 + 128
CONFIGS = {3: "NAV22_sectioned7m-pstart_lidar3d-sparse3x10_cnn", 4: "NAV23_sectioned7m-pstart_lidar3d-sparse4x10_cnn",
           2: "NAV24_sectioned7m-pstart_lidar3d-sparse2x10_cnn"}
GROUPS = {"actor": ["lidar", "policy"], "critic": ["lidar", "policy"]}


def mod(k):
    return importlib.import_module(f"Navigation.training.sparse{k}.lidar_cnn_sparse{k}")


# --------------------------------------------------------------------------------------------------- sensors --
@pytest.mark.parametrize("k", COLS)
def test_preset_grid(k):
    name = f"r4_sparse_{k}x10"
    az, el, gr, gc = lidar3d_preset_grid(name)
    assert len(az) == len(el) == 10 * k
    A, E = np.array(az).reshape(10, k), np.array(el).reshape(10, k)
    assert np.allclose(A, A[0]) and np.allclose(A[0], np.linspace(14.0, -14.0, k))      # FoV ends included, left = +az
    assert np.allclose(-np.diff(A[0]), 28.0 / (k - 1))
    _, el5, _, _ = lidar3d_preset_grid("r4_sparse_5x10")
    assert sorted(set(el)) == sorted(set(el5))                                        # identical 10 elevations
    assert gr == [r for r in range(10) for _ in range(k)] and gc == list(range(k)) * 10
    p, s5 = LIDAR3D_PRESETS[name], LIDAR3D_PRESETS["r4_sparse_5x10"]
    assert {x for x in p if p[x] != s5[x]} == {"cols"}                                # FoV, rows, mount, range, noise, 4 Hz


@pytest.mark.parametrize("k,d", [(4, 0.490), (3, 0.326), (2, 0.160)])
def test_guaranteed_pole_detection_distance(k, d):
    az, _, _, _ = lidar3d_preset_grid(f"r4_sparse_{k}x10")
    assert math.isclose(0.04 / math.tan(math.radians(abs(az[0] - az[1])) / 2), d, abs_tol=0.002)


@pytest.mark.parametrize("k", COLS)
def test_experiment_configs_differ_from_nav19_only_in_columns(k):
    a = yaml.safe_load(open(os.path.join(ROOT, "Navigation/configs_3d/NAV19_sectioned7m-pstart_lidar3d-sparse5x10_cnn.yaml")))
    b = yaml.safe_load(open(os.path.join(ROOT, f"Navigation/configs_3d/{CONFIGS[k]}.yaml")))
    assert b["exp_id"] == CONFIGS[k] and a["task"] == b["task"] and a["agent"] == b["agent"]
    diff = {x: (a["env"].get(x), b["env"].get(x)) for x in set(a["env"]) | set(b["env"]) if a["env"].get(x) != b["env"].get(x)}
    assert diff == {"lidar3d.cols": (5, k)}
    assert b["env"]["rewards.timeout_penalty"] == 0.0 and b["agent"]["algorithm.entropy_coef"] == 0.005


# --------------------------------------------------------------------------------------------------- encoders --
@pytest.mark.parametrize("k", COLS)
def test_encoder_shapes_and_parameters(k):
    m = mod(k)
    enc_cls = getattr(m, f"Sparse{k}RangeEncoder")
    e = enc_cls()
    assert m.INPUT_SHAPE == (1, 10, k) and e.feature_map == (64, 3, k) and e.flatten_dim == 192 * k
    assert sum(p.numel() for p in e.parameters()) == EXPECTED_PARAMS[k]
    convs = [x for x in e if isinstance(x, nn.Conv2d)]
    assert len(convs) == 3 and all(c.stride[1] == 1 and c.padding_mode == "replicate" for c in convs)
    assert [r["out_shape"] for r in m.describe()["layers"][:3]] == [(16, 10, k), (32, 5, k), (64, 3, k)]
    y = e(torch.rand(7, *m.INPUT_SHAPE))
    assert y.shape == (7, 128) and torch.isfinite(y).all()
    for other in ((1, 10, 5), (1, 10, 15), (1, 10, k + 1)):
        with pytest.raises(ValueError):
            enc_cls(other)


@pytest.mark.parametrize("k", COLS)
def test_columns_are_distinguished(k):
    """Every column influences the features (no column lost, also for 2 columns), and a uniform far image gives
    border features equal to the interior (replicate padding: no fake contact at the image border)."""
    m = mod(k)
    e = getattr(m, f"Sparse{k}RangeEncoder")()
    base = torch.ones(1, *m.INPUT_SHAPE)
    y0 = e(base)
    for c in range(k):
        x = base.clone()
        x[..., c] = 0.2                                                           # an obstacle in column c only
        assert not torch.allclose(e(x), y0)
    outs = [e(torch.where(torch.arange(k)[None, None, None] == c, torch.full_like(base, 0.2), base)) for c in range(k)]
    assert all(not torch.allclose(outs[i], outs[j]) for i in range(k) for j in range(i + 1, k))
    z = e[1](e[0](base))
    assert torch.allclose(z, z[..., :1, :1].expand_as(z))


@pytest.mark.parametrize("k", COLS)
def test_actor_critic_forward(k):
    m = mod(k)
    cls = getattr(m, f"Sparse{k}LidarCNNModel")
    obs = TensorDict({"lidar": torch.rand(4, 1, 10, k), "policy": torch.rand(4, 7)}, batch_size=[4])
    actor = cls(obs, GROUPS, "actor", 2, hidden_dims=(256, 128), activation="elu", obs_normalization=True,
                distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"})
    critic = cls(obs, GROUPS, "critic", 1, hidden_dims=(256, 128), activation="elu", obs_normalization=True)
    a, v = actor(obs, stochastic_output=False), critic(obs)
    assert a.shape == (4, 2) and v.shape == (4, 1) and torch.isfinite(a).all() and torch.isfinite(v).all()
    lin = [x for x in actor.mlp if isinstance(x, nn.Linear)]
    assert lin[0].in_features == 128 + 7 and [x.out_features for x in lin] == [256, 128, 2]     # same head as NAV19
    assert type(actor.cnns["lidar"]).__name__ == f"Sparse{k}RangeEncoder"


def test_existing_pipelines_unchanged():
    from Navigation.training.dense import lidar_cnn_dense as D
    from Navigation.training.sparse import lidar_cnn_sparse as S
    assert D.INPUT_SHAPE == (1, 10, 15) and S.INPUT_SHAPE == (1, 10, 5)
    assert sum(p.numel() for p in D.DenseRangeEncoder().parameters()) == EXPECTED_PARAMS[15]
    assert sum(p.numel() for p in S.SparseRangeEncoder().parameters()) == EXPECTED_PARAMS[5]
    for name, cols in (("r4_dense_15x10", 15), ("r4_sparse_5x10", 5)):
        assert LIDAR3D_PRESETS[name]["cols"] == cols and LIDAR3D_PRESETS[name]["rows"] == 10
