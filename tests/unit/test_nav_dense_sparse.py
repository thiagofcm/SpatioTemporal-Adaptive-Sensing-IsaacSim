"""Dense / sparse 3D-LiDAR navigation models (Navigation/training/{dense,sparse}) and the sectioned-corridor evaluation
protocol (Navigation/evaluation/sectioned_protocol.py). Kit-free (torch, rsl_rl, tensordict)."""
import os
import sys

import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from Navigation.evaluation.sectioned_protocol import PROTOCOLS, layout_episodes, protocol_episodes  # noqa: E402
from Navigation.training.dense import lidar_cnn_dense as D  # noqa: E402
from Navigation.training.sparse import lidar_cnn_sparse as S  # noqa: E402
from st_nav.scenes.sectioned.config import LayoutCfg  # noqa: E402
from st_nav.scenes.sectioned.geometry import enumerate_keys  # noqa: E402

GROUPS = {"actor": ["lidar", "policy"], "critic": ["lidar", "policy"]}


def obs(shape, n=4):
    return TensorDict({"lidar": torch.rand(n, *shape), "policy": torch.rand(n, 7)}, batch_size=[n])


@pytest.mark.parametrize("mod,enc_cls,feature_map,flat,params", [
    (D, D.DenseRangeEncoder, (64, 3, 4), 768, 23296 + 768 * 128 + 128),
    (S, S.SparseRangeEncoder, (64, 3, 5), 960, 23296 + 960 * 128 + 128)])
def test_encoder_shapes_and_parameters(mod, enc_cls, feature_map, flat, params):
    e = enc_cls()
    assert e.feature_map == feature_map and e.flatten_dim == flat and e.output_dim == 128
    assert sum(p.numel() for p in e.parameters()) == params
    y = e(torch.rand(5, *mod.INPUT_SHAPE))
    assert y.shape == (5, 128) and torch.isfinite(y).all()
    d = mod.describe()
    assert [r["out_shape"] for r in d["layers"]][:3][-1] == feature_map and d["params"] == params
    convs = [m for m in e if isinstance(m, nn.Conv2d)]
    assert len(convs) == 3 and all(c.padding_mode == "replicate" and c.kernel_size == (3, 3) for c in convs)


def test_sparse_keeps_every_column():
    convs = [m for m in S.SparseRangeEncoder() if isinstance(m, nn.Conv2d)]
    assert all(c.stride[1] == 1 for c in convs)                         # no horizontal downsampling of 5 columns
    shapes = [r["out_shape"] for r in S.describe()["layers"][:3]]
    assert [s[2] for s in shapes] == [5, 5, 5] and [s[1] for s in shapes] == [10, 5, 3]


def test_encoders_reject_other_images():
    with pytest.raises(ValueError):
        D.DenseRangeEncoder((1, 34, 139))
    with pytest.raises(ValueError):
        S.SparseRangeEncoder((1, 10, 15))


def test_replicate_padding_does_not_inject_contact_readings():
    """A uniform far image must give the same feature map at the border as in the interior after conv1 (replicate);
    zero padding would make the border look like range 0."""
    e = S.SparseRangeEncoder()
    x = torch.ones(1, *S.INPUT_SHAPE)
    y = e[1](e[0](x))
    assert torch.allclose(y, y[..., 2:3, 2:3].expand_as(y))


@pytest.mark.parametrize("mod,cls,shape", [(D, D.DenseLidarCNNModel, (1, 10, 15)), (S, S.SparseLidarCNNModel, (1, 10, 5))])
def test_actor_critic_forward_and_head(mod, cls, shape):
    o = obs(shape)
    actor = cls(o, GROUPS, "actor", 2, hidden_dims=(256, 128), activation="elu", obs_normalization=True,
                distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"})
    critic = cls(o, GROUPS, "critic", 1, hidden_dims=(256, 128), activation="elu", obs_normalization=True)
    a = actor(o, stochastic_output=False)
    v = critic(o)
    assert a.shape == (4, 2) and v.shape == (4, 1) and torch.isfinite(a).all() and torch.isfinite(v).all()
    assert actor.cnn_latent_dim == 128 and actor.obs_dim == 7
    lin = [m for m in actor.mlp if isinstance(m, nn.Linear)]
    assert lin[0].in_features == 128 + 7 and [m.out_features for m in lin] == [256, 128, 2]   # unchanged head
    assert set(actor.cnns) == {"lidar"} and isinstance(actor.cnns["lidar"], (D.DenseRangeEncoder, S.SparseRangeEncoder))


def test_original_encoder_unchanged():
    from st_nav.rl.lidar_cnn import LidarCNNModel
    o = obs((1, 34, 139))
    m = LidarCNNModel(o, GROUPS, "critic", 1, hidden_dims=(256, 128), activation="elu",
                      cnn_cfg={"output_channels": [16, 32, 64], "kernel_size": 3, "stride": 2, "padding": "none",
                               "activation": "relu", "flatten": True})
    assert sum(p.numel() for p in m.cnns["lidar"].parameters()) == 23296 + 3072 * 128 + 128


# ------------------------------------------------------------------------------------------------- protocol --
def test_protocol_sec_c120():
    L = LayoutCfg()
    e1, e2 = protocol_episodes(L, "sec_c120"), protocol_episodes(L, "sec_c120")
    assert e1 == e2 and len(e1) == 120
    keys = [k.id for k in enumerate_keys(L)]
    assert PROTOCOLS["sec_c120"]["episodes"] == 120 and len(keys) == 12
    assert [e["layout_id"] for e in e1] == [k for k in keys for _ in range(10)]                  # 10 per configuration
    for e in e1:
        assert e["start"][0] == L.start_x and L.start_y[0] <= e["start"][1] <= L.start_y[1]
        assert abs(e["start"][2]) <= 10.0 * 3.141592653589793 / 180 + 1e-6
        assert e["goal"][0] == L.length - L.goal_x_from_end and L.goal_y[0] <= e["goal"][1] <= L.goal_y[1]
    t = layout_episodes(e1)
    assert len(t) == 120 and len(t[0]) == 6 and t[0][0] == e1[0]["layout_id"]
