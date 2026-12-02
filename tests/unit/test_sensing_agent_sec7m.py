"""TMP04 sensing agent (AdaptiveSensing/training/temporal/sensing_agent_sec7m.py): TMP02's SensingAgent with the NAV18
dense encoder architecture. Torch only.

Checks: encoder = NAV18's architecture (parameter shapes against the NAV18 checkpoint, strides / padding / replicate,
flatten 768, 121,728 parameters, functionally identical to Navigation/training/dense DenseRangeEncoder when given the
same weights) while its own weights are a random init (not NAV18's); everything after the encoder and every method is
SensingAgent's; the recurrent-PPO properties of tests/unit/test_sensing_agent.py hold unchanged (done reset, replay
log-probs, chunked update = literal reference update, gradients reach every encoder layer); the TMP02 agent and the
TMP04 / TMP02 configs differ only where intended."""
import os
import sys

import pytest
import torch
import torch.nn as nn
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from AdaptiveSensing.training.temporal.recurrent_ppo import minibatch_update  # noqa: E402
from AdaptiveSensing.training.temporal.sensing_agent import SensingAgent  # noqa: E402
from AdaptiveSensing.training.temporal.sensing_agent_sec7m import SensingAgentSec7m  # noqa: E402
from test_sensing_agent import ARGS, grads, reference_minibatch_loss, rollout  # noqa: E402

NAV18 = os.path.join(ROOT, "Navigation/runs_3d/NAV18_sectioned7m-pstart_lidar3d-dense15x10_cnn/2026-12-01_00-56-49_ppo_"
                     "cnn_dense_n4096_s42/model_1999.pt")
IMG = (1, 10, 15)
CFG = os.path.join(ROOT, "AdaptiveSensing/configs/temporal/TMP04_sec7m-pstart_adaptive-nav18.yaml")
LAYERS = ["Conv2d", "ReLU", "Conv2d", "ReLU", "Conv2d", "ReLU", "Flatten", "Linear", "ReLU"]


def small_agent(seed=0):
    """Small TMP04-style agent (stride-1 first conv, padding 1 replicate) on test_sensing_agent's 12 x 20 images."""
    torch.manual_seed(seed)
    return SensingAgentSec7m((1, 12, 20), 3, 5, 16, (4, 8), 3, (1, 2), 1, "replicate", 16)


# ------------------------------------------------------------------------------------------------- architecture --
def test_encoder_layout_and_sizes():
    agent = SensingAgentSec7m(IMG)
    assert [type(m).__name__ for m in agent.encoder] == LAYERS
    convs = [m for m in agent.encoder if isinstance(m, nn.Conv2d)]
    assert [c.stride for c in convs] == [(1, 1), (2, 2), (2, 2)]
    assert all(c.padding == (1, 1) and c.padding_mode == "replicate" and c.kernel_size == (3, 3) for c in convs)
    assert agent.feature_map == (64, 3, 4) and agent.cnn_flat_dim == 768
    assert sum(p.numel() for p in agent.encoder.parameters()) == 121728
    x = torch.rand(5, *IMG)
    shapes = []
    for m in agent.encoder:
        x = m(x)
        if isinstance(m, nn.Conv2d):
            shapes.append(tuple(x.shape[1:]))
    assert shapes == [(16, 10, 15), (32, 5, 8), (64, 3, 4)] and x.shape == (5, 128)


@pytest.mark.skipif(not os.path.exists(NAV18), reason="NAV18 checkpoint not available")
def test_encoder_architecture_equals_nav18():
    agent = SensingAgentSec7m(IMG)
    ck = torch.load(NAV18, map_location="cpu", weights_only=False)["actor_state_dict"]
    nav = {k[len("cnns.lidar."):]: v for k, v in ck.items() if k.startswith("cnns.lidar.")}
    mine = agent.encoder.state_dict()
    assert set(mine) == set(nav) and all(mine[k].shape == nav[k].shape for k in nav)    # same layers and indices
    assert not any(torch.equal(mine[k], nav[k]) for k in nav if k.endswith("weight"))    # random init, not NAV18's
    # functional identity of the architecture: given NAV18's weights, this encoder = NAV18's DenseRangeEncoder
    from Navigation.training.dense.lidar_cnn_dense import DenseRangeEncoder
    ref = DenseRangeEncoder()
    ref.load_state_dict(nav)
    probe = SensingAgentSec7m(IMG).encoder
    probe.load_state_dict(nav)
    x = torch.rand(16, *IMG) * 3.0
    x[:, :, :, 0] = 0.2                                                  # border structure (replicate padding matters)
    assert torch.allclose(probe(x), ref(x), atol=1e-6)


def test_head_and_methods_are_sensing_agents():
    a, b = SensingAgentSec7m(IMG), SensingAgent((1, 34, 139))
    for name in ("network", "lstm", "critic", "actor"):
        sa = {k: v.shape for k, v in getattr(a, name).state_dict().items()}
        sb = {k: v.shape for k, v in getattr(b, name).state_dict().items()}
        assert sa == sb, name
    for meth in ("initial_state", "get_states", "get_value", "get_action_and_value"):
        assert getattr(SensingAgentSec7m, meth) is getattr(SensingAgent, meth), meth
    torch.manual_seed(3)
    lstm = dict(a.lstm.named_parameters())
    assert all(float(v.abs().sum()) == 0 for k, v in lstm.items() if "bias" in k)
    h = torch.tanh(torch.randn(32, 64))
    assert float(a.actor(h).abs().max()) < 0.1                           # actor head std 0.01: near-uniform initial policy
    out =a.get_action_and_value(torch.rand(4, *IMG), torch.rand(4, 3), a.initial_state(4, "cpu"), torch.zeros(4))
    assert out[0].shape == (4,) and out[1].shape == (4,) and out[3].shape == (4, 1) and out[4][0].shape == (1, 4, 64)


def test_invalid_encoder_settings():
    with pytest.raises(ValueError):
        SensingAgentSec7m(IMG, cnn_strides=(1, 2))
    with pytest.raises(ValueError):                                       # TMP02's encoder does not fit 10 x 15
        SensingAgentSec7m(IMG, cnn_strides=(2, 2, 2), cnn_padding=0, cnn_padding_mode="zeros")


def test_tmp02_agent_unchanged():
    agent = SensingAgent((1, 34, 139))
    convs = [m for m in agent.encoder if isinstance(m, nn.Conv2d)]
    assert all(c.padding == (0, 0) and c.stride == (2, 2) for c in convs) and agent.cnn_flat_dim == 3072


# ------------------------------------------------------------------------------------------------ recurrent PPO --
def test_done_resets_only_those_envs():
    agent = small_agent()
    n = 4
    img, aux = torch.rand(n, 1, 12, 20), torch.rand(n, 3)
    state = (torch.randn(1, n, 16), torch.randn(1, n, 16))
    done = torch.tensor([0.0, 1.0, 0.0, 1.0])
    h, _ = agent.get_states(img, aux, state, done)
    h0, _ = agent.get_states(img, aux, (torch.zeros(1, n, 16), torch.zeros(1, n, 16)), torch.zeros(n))
    hs, _ = agent.get_states(img, aux, state, torch.zeros(n))
    assert torch.allclose(h[[1, 3]], h0[[1, 3]]) and torch.allclose(h[[0, 2]], hs[[0, 2]])
    assert not torch.allclose(h[[0, 2]], h0[[0, 2]])


def test_replay_reproduces_rollout_logprobs():
    agent = small_agent()
    buf, state0 = rollout(agent)
    out = minibatch_update(agent, torch.optim.SGD(agent.parameters(), lr=0.0), buf, torch.arange(8), state0, ARGS,
                           step=False)
    assert abs(float(out["approx_kl"])) < 1e-6 and abs(float(out["old_approx_kl"])) < 1e-6
    assert float(out["clipfrac"]) == 0.0


@pytest.mark.parametrize("chunk", [None, 1, 3, 4])
def test_chunked_update_equals_reference(chunk):
    agent = small_agent()
    buf, state0 = rollout(agent)
    with torch.no_grad():
        for p in agent.parameters():
            p.add_(0.05 * torch.randn_like(p))
    mb = torch.tensor([5, 1, 6, 2])
    agent.zero_grad()
    loss, pg, v, ent, kl = reference_minibatch_loss(agent, buf, mb, state0, ARGS)
    loss.backward()
    g_ref = grads(agent)
    out = minibatch_update(agent, torch.optim.SGD(agent.parameters(), lr=0.0), buf, mb, state0, ARGS, chunk_envs=chunk,
                           step=False)
    g = grads(agent)
    for name, a, b in (("pg", out["policy_loss"], pg), ("v", out["value_loss"], v), ("ent", out["entropy"], ent),
                       ("kl", out["approx_kl"], kl)):
        assert torch.allclose(a, b.detach(), rtol=1e-5, atol=1e-6), name
    for (name, _), a, b in zip(agent.named_parameters(), g, g_ref):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7), name
    enc = [a for (name, _), a in zip(agent.named_parameters(), g) if name.startswith("encoder.")]
    assert len(enc) == 6 and all(float(x.abs().sum()) > 0 for x in enc)    # every encoder layer gets gradients


def test_full_size_agent_gradients_reach_encoder():
    agent = SensingAgentSec7m(IMG)
    a, lp, ent, v, _ = agent.get_action_and_value(torch.rand(6, *IMG), torch.rand(6, 3), agent.initial_state(6, "cpu"),
                                                  torch.zeros(6))
    (lp.sum() + v.sum() + ent.sum()).backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in agent.encoder.parameters())


# ------------------------------------------------------------------------------------------------------ configs --
def test_tmp04_config_is_nav18_env_and_tmp02_agent():
    tmp04 = yaml.safe_load(open(CFG))
    nav18 = yaml.safe_load(open(os.path.join(ROOT, "Navigation/configs_3d/NAV18_sectioned7m-pstart_lidar3d-dense15x10_cnn.yaml")))
    tmp02 = yaml.safe_load(open(os.path.join(ROOT, "AdaptiveSensing/configs/temporal/TMP02_chase-ob1ob2_adaptive-nav05.yaml")))
    assert tmp04["task"] == nav18["task"]
    env_diff = {k for k in set(tmp04["env"]) | set(nav18["env"]) if tmp04["env"].get(k) != nav18["env"].get(k)}
    assert env_diff == {"scene.num_envs"} and tmp04["env"]["scene.num_envs"] == 1024
    ag_diff = {k for k in set(tmp04["agent"]) | set(tmp02["agent"]) if tmp04["agent"].get(k) != tmp02["agent"].get(k)}
    assert ag_diff == {"nav_checkpoint", "cnn_stride", "cnn_strides", "cnn_padding", "cnn_padding_mode"}
    assert tmp04["agent"]["nav_checkpoint"] == os.path.relpath(NAV18, ROOT)
    assert tmp04["sweep"] == tmp02["sweep"] == {"agent.frame_cost": [0.0, 0.1, 0.15, 0.2, 0.3, 0.4]}
    a = tmp04["agent"]
    agent = SensingAgentSec7m(IMG, 3, len(a["fps_choices"]), a["lstm_hidden_size"], tuple(a["cnn_channels"]), a["cnn_kernel"],
                              tuple(a["cnn_strides"]), a["cnn_padding"], a["cnn_padding_mode"], a["cnn_projection_dim"])
    assert agent.cnn_flat_dim == 768
