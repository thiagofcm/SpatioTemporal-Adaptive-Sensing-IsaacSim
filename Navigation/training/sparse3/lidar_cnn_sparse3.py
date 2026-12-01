"""CNN policy / value model for the SPARSE 3D LiDAR range image with 3 columns x 10 rows (30 rays; RSL-RL 5.x).
Copy of Navigation/training/sparse/lidar_cnn_sparse.py (5 columns) for the spatial-resolution study (NAV22); identical
architecture, only the input width differs.

Encoder (native (1, 10, 3) image; every pixel is one acquired ray, normalized range in [0, 1], no return = 1):

    (1, 10, 3)
      Conv 3x3, stride 1,      pad 1 (replicate), 16 -> ReLU    (16, 10, 3)
      Conv 3x3, stride (2, 1), pad 1 (replicate), 32 -> ReLU    (32,  5, 3)   vertical downsampling only
      Conv 3x3, stride (2, 1), pad 1 (replicate), 64 -> ReLU    (64,  3, 3)   all 3 columns (14.000 deg apart) kept
      flatten 576 -> Linear 128 -> ReLU                         (128,)        encoder parameters 97152
    [128 image features | 7 navigation features (normalized)] -> MLP (256, 128, ELU) -> output (unchanged head)

The columns are kept to the end (stride 1 horizontally); only the 10 rows are reduced (10 -> 5 -> 3). Replicate padding
(zero padding would read as range 0, an obstacle touching the sensor) also makes the 3 x 3 kernels well defined on a
3-column image: every output column sees replicated border columns, no column is lost.
Used by name from the agent config: class_name = "Navigation.training.sparse3.lidar_cnn_sparse3:Sparse3LidarCNNModel".
Actor and critic each build their own encoder (PPO share_cnn_encoders = False).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.models import CNNModel
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.utils import resolve_nn_activation
from tensordict import TensorDict

INPUT_SHAPE = (1, 10, 3)


class Sparse3RangeEncoder(nn.Sequential):
    """Three convolutions + flatten + linear projection. Exposes what CNNModel reads from an encoder
    (output_channels = None: flattened output; output_dim)."""

    def __init__(self, input_shape: tuple = INPUT_SHAPE, projection_dim: int = 128, activation: str = "relu",
                 projection_activation: str = "relu"):
        if tuple(input_shape) != INPUT_SHAPE:
            raise ValueError(f"Sparse3RangeEncoder expects the 3-column sparse range image {INPUT_SHAPE}, got {tuple(input_shape)}")
        c, h, w = input_shape
        layers, ch = [], c
        for oc, stride in ((16, (1, 1)), (32, (2, 1)), (64, (2, 1))):
            layers += [nn.Conv2d(ch, oc, kernel_size=3, stride=stride, padding=1, padding_mode="replicate"),
                       resolve_nn_activation(activation)]
            ch = oc
            h, w = (h + 2 - 3) // stride[0] + 1, (w + 2 - 3) // stride[1] + 1
        self.feature_map = (ch, h, w)
        flat = ch * h * w
        super().__init__(*layers, nn.Flatten(start_dim=1), nn.Linear(flat, projection_dim),
                         resolve_nn_activation(projection_activation))
        self.flatten_dim = flat
        self.output_channels = None
        self.output_dim = projection_dim


class Sparse3LidarCNNModel(CNNModel):
    def __init__(self, obs: TensorDict, obs_groups: dict, obs_set: str, output_dim: int,
                 hidden_dims=(256, 128), activation: str = "elu", obs_normalization: bool = False,
                 distribution_cfg: dict | None = None, cnn_cfg: dict | None = None, cnns=None,
                 projection_dim: int = 128, projection_activation: str = "relu", cnn_activation: str = "relu") -> None:
        # same construction as rsl_rl CNNModel, with this module's encoders (cnn_cfg is not used)
        self._get_obs_dim(obs, obs_groups, obs_set)
        if cnns is None:
            cnns = {g: Sparse3RangeEncoder((self.obs_channels_2d[i], *self.obs_dims_2d[i]), projection_dim, cnn_activation,
                                          projection_activation) for i, g in enumerate(self.obs_groups_2d)}
        elif set(cnns.keys()) != set(self.obs_groups_2d):
            raise ValueError("The 2D observations must be identical for all models sharing CNN encoders.")
        self.cnn_latent_dim = sum(int(c.output_dim) for c in cnns.values())
        MLPModel.__init__(self, obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization,
                          distribution_cfg)
        self.cnns = cnns if isinstance(cnns, nn.ModuleDict) else nn.ModuleDict(cnns)


def describe(projection_dim: int = 128) -> dict:
    """Layer-by-layer shapes and parameter counts of the encoder (for reports and tests)."""
    enc = Sparse3RangeEncoder(INPUT_SHAPE, projection_dim)
    x = torch.zeros(1, *INPUT_SHAPE)
    rows = []
    for m in enc:
        x = m(x)
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            rows.append({"layer": type(m).__name__, "kernel": getattr(m, "kernel_size", None), "stride": getattr(m, "stride", None),
                         "padding": getattr(m, "padding", None), "out_shape": tuple(x.shape[1:]),
                         "params": sum(p.numel() for p in m.parameters())})
    return {"input": INPUT_SHAPE, "layers": rows, "flatten_dim": enc.flatten_dim, "output_dim": enc.output_dim,
            "params": sum(p.numel() for p in enc.parameters())}
