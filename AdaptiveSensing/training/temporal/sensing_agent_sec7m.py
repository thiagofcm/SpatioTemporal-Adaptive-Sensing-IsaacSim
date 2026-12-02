"""Recurrent sensing policy for the sectioned corridor (TMP04): TMP02's SensingAgent with the NAV18 dense encoder.

Copy of AdaptiveSensing/training/temporal/sensing_agent.py (unchanged, TMP02 / STS02) where only the image encoder
differs. TMP02's principle is kept: the encoder has the ARCHITECTURE of the frozen navigation policy's encoder, is
randomly initialized (reference orthogonal init, layer_init) and trained with the rest; the navigation weights are
never read. For NAV18 that is the dense encoder (Navigation/training/dense/lidar_cnn_dense.py):

    held range image (1, 10, 15)
      -> Conv 3x3, stride 1, pad 1 (replicate), 16 -> ReLU    (16, 10, 15)
      -> Conv 3x3, stride 2, pad 1 (replicate), 32 -> ReLU    (32,  5,  8)
      -> Conv 3x3, stride 2, pad 1 (replicate), 64 -> ReLU    (64,  3,  4)
      -> flatten 768 -> Linear 128 -> ReLU                    (encoder: 121,728 parameters)
      ++ [fps_ratio, obs_age_ratio, frame_ratio]  (131)
      -> Linear 64 Tanh -> LSTM 64 -> actor 64-64 Tanh -> 5 logits (std 0.01) / critic 64-64 Tanh -> 1 (std 1.0)

Everything after the encoder (layers, initialization, initial_state, get_states with the done reset,
get_value, get_action_and_value) is TMP02's: the methods are inherited unchanged from SensingAgent, so
AdaptiveSensing/training/temporal/recurrent_ppo.py applies as it is. Torch only (no Isaac Sim).
"""
from __future__ import annotations

import torch.nn as nn

from AdaptiveSensing.training.temporal.sensing_agent import SensingAgent, layer_init


def conv_out_pad(hw, k, s, p):
    return tuple((x + 2 * p - k) // s + 1 for x in hw)


class SensingAgentSec7m(SensingAgent):
    def __init__(self, img_shape=(1, 10, 15), n_aux=3, n_actions=5, lstm_hidden_size=64,
                 cnn_channels=(16, 32, 64), cnn_kernel=3, cnn_strides=(1, 2, 2), cnn_padding=1,
                 cnn_padding_mode="replicate", cnn_projection_dim=128):
        nn.Module.__init__(self)                                 # SensingAgent's layers, with this encoder
        if len(cnn_strides) != len(cnn_channels):
            raise ValueError("cnn_strides needs one stride per convolution")
        c, hw, layers = img_shape[0], tuple(img_shape[1:]), []
        for ch, s in zip(cnn_channels, cnn_strides):
            layers += [layer_init(nn.Conv2d(c, ch, cnn_kernel, s, padding=cnn_padding, padding_mode=cnn_padding_mode)),
                       nn.ReLU()]
            c, hw = ch, conv_out_pad(hw, cnn_kernel, s, cnn_padding)
        if min(hw) < 1:
            raise ValueError(f"encoder output {hw} for image {img_shape}")
        self.feature_map = (c, *hw)
        self.cnn_flat_dim = c * hw[0] * hw[1]
        self.encoder = nn.Sequential(*layers, nn.Flatten(1), layer_init(nn.Linear(self.cnn_flat_dim, cnn_projection_dim)),
                                     nn.ReLU())
        # ---- from here identical to SensingAgent.__init__ (reference Agent) ----
        self.network = nn.Sequential(layer_init(nn.Linear(cnn_projection_dim + n_aux, 64)), nn.Tanh())
        self.lstm = nn.LSTM(64, lstm_hidden_size)
        for name, param in self.lstm.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name:
                nn.init.orthogonal_(param, 1.0)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(lstm_hidden_size, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0))
        self.actor = nn.Sequential(
            layer_init(nn.Linear(lstm_hidden_size, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, n_actions), std=0.01))
