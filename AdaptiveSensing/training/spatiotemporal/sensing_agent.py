"""Recurrent spatiotemporal sensing policy (STS02): CNN-LSTM actor-critic with one categorical per section.

Independent implementation, written from the temporal agent as a template (AdaptiveSensing/training/temporal/
sensing_agent.py: same layers, same initialization, same order of construction) with the actor head of the reference
spatiotemporal Agent (adaptive_sensor_policy, branch spatiotemporal, AdaptiveFPS/scripts/train_adaptive_fps_ppo.py
`Agent`: n_sectors * n_choices logits viewed as (B, n_sectors, n_choices), factorised policy
pi(a | h) = prod_s pi_s(a_s | h); log-prob and entropy per sector; masking happens in the loss). cleanRL layer_init
(orthogonal, std sqrt(2), bias 0).

    held composite image (1, 34, 139)
      -> Conv 3x3/2 (16) ReLU -> Conv 3x3/2 (32) ReLU -> Conv 3x3/2 (64) ReLU -> flatten (64 x 3 x 16 = 3072)
      -> Linear (128) ReLU                                   NAV05 encoder ARCHITECTURE; randomly initialized, trained
      ++ x_k (3 S = 9: fps / age / frame ratios per section, variable-major)   (137)
      -> Linear (64) Tanh -> LSTM (64)                       shared by actor and critic
      -> actor  Linear 64 Tanh -> Linear 64 Tanh -> Linear S * C = 15 (std 0.01), viewed as (B, S, C)
      -> critic Linear 64 Tanh -> Linear 64 Tanh -> Linear 1 (std 1.0)

Inputs are (B, 1, H, W) images and (B, 3 S) ratios with B = T * n_envs in time-major order; the LSTM state is reset
where done = 1 before the step (reference `get_states`). With S = 1 the parameters (same seed), log-probs and entropy
equal the temporal agent's (tests/unit/test_spatiotemporal_agent_ppo.py). Torch only (no Isaac Sim).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def conv_out(hw, k, s):
    return tuple((x - k) // s + 1 for x in hw)


class SectionSensingAgent(nn.Module):
    def __init__(self, img_shape=(1, 34, 139), n_sections=3, n_choices=5, lstm_hidden_size=64,
                 cnn_channels=(16, 32, 64), cnn_kernel=3, cnn_stride=2, cnn_projection_dim=128):
        super().__init__()
        self.n_sections, self.n_choices = int(n_sections), int(n_choices)
        n_aux = 3 * self.n_sections
        c, hw, layers = img_shape[0], tuple(img_shape[1:]), []
        for ch in cnn_channels:
            layers += [layer_init(nn.Conv2d(c, ch, cnn_kernel, cnn_stride)), nn.ReLU()]
            c, hw = ch, conv_out(hw, cnn_kernel, cnn_stride)
        self.cnn_flat_dim = c * hw[0] * hw[1]
        self.encoder = nn.Sequential(*layers, nn.Flatten(1), layer_init(nn.Linear(self.cnn_flat_dim, cnn_projection_dim)),
                                     nn.ReLU())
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
            layer_init(nn.Linear(64, self.n_sections * self.n_choices), std=0.01))   # (section, rate) logits

    def initial_state(self, n_envs, device):
        z = torch.zeros(self.lstm.num_layers, n_envs, self.lstm.hidden_size, device=device)
        return z, z.clone()

    def get_states(self, img, aux, lstm_state, done):
        hidden = self.network(torch.cat([self.encoder(img), aux], dim=-1))
        batch_size = lstm_state[0].shape[1]
        hidden = hidden.reshape((-1, batch_size, self.lstm.input_size))
        done = done.reshape((-1, batch_size))
        new_hidden = []
        for h, d in zip(hidden, done):
            h, lstm_state = self.lstm(
                h.unsqueeze(0),
                ((1.0 - d).view(1, -1, 1) * lstm_state[0], (1.0 - d).view(1, -1, 1) * lstm_state[1]))
            new_hidden.append(h)
        return torch.flatten(torch.cat(new_hidden), 0, 1), lstm_state

    def get_value(self, img, aux, lstm_state, done):
        hidden, _ = self.get_states(img, aux, lstm_state, done)
        return self.critic(hidden)

    def get_action_and_value(self, img, aux, lstm_state, done, action=None, deterministic=False):
        """action, log_prob, entropy: (B, S) (one independent categorical per section); value (B, 1)."""
        hidden, lstm_state = self.get_states(img, aux, lstm_state, done)
        logits = self.actor(hidden).view(-1, self.n_sections, self.n_choices)
        probs = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if deterministic else probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden), lstm_state
