"""STS02 sensing agent (AdaptiveSensing/training/spatiotemporal/sensing_agent.py) and masked recurrent PPO update
(AdaptiveSensing/training/spatiotemporal/recurrent_ppo.py) against the reference spatiotemporal trainer
(adaptive_sensor_policy, branch spatiotemporal, AdaptiveFPS/scripts/train_adaptive_fps_ppo.py `masked_policy_terms`,
update loop 764-816) and against TMP02 (S = 1). The temporal agent / update are imported here only as reference
implementations for the equivalence checks; the spatiotemporal code does not import them.

Checks: S = 1 agent = TMP02 SensingAgent (parameters, log-probs, entropy); shapes, uniform initial policy (entropy ln 5
per section), deterministic argmax per section; replay reproduces the rollout log-probs; the chunked update equals the
literal reference minibatch (losses, KL, clipfrac, gradients); S = 1 update = TMP02 minibatch_update; zero policy and
entropy gradient on every unapplied component (also when another section of the tick acquired); never-applied
section's actor rows untouched; joint ratio = product of the applied sections' ratios; all-unapplied minibatch."""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from AdaptiveSensing.training.temporal.recurrent_ppo import minibatch_update as tmp02_minibatch_update  # noqa: E402
from AdaptiveSensing.training.temporal.sensing_agent import SensingAgent as TMP02Agent  # noqa: E402
from AdaptiveSensing.training.spatiotemporal.sensing_agent import SectionSensingAgent  # noqa: E402
from AdaptiveSensing.training.spatiotemporal.recurrent_ppo import compute_gae, section_minibatch_update  # noqa: E402

ARGS = SimpleNamespace(clip_coef=0.2, norm_adv=True, clip_vloss=True, ent_coef=0.05, vf_coef=0.5, max_grad_norm=0.5)
IMG = (1, 12, 20)
S, C = 3, 5


def small_agent(seed=0, n_sections=S):
    torch.manual_seed(seed)
    return SectionSensingAgent(IMG, n_sections, C, 16, (4, 8), 3, 2, 16)


def rollout(agent, T=12, N=8, seed=1, p_mask=0.3):
    """Rollout buffer with (T, N, S) actions / log-probs / masks; masks independent per section."""
    ns = agent.n_sections
    g = torch.Generator().manual_seed(seed)
    buf = {"img": torch.rand(T, N, *IMG, generator=g), "aux": torch.rand(T, N, 3 * ns, generator=g),
           "dones": (torch.rand(T, N, generator=g) < 0.1).float(),
           "masks": (torch.rand(T, N, ns, generator=g) < p_mask).float(), "rewards": torch.randn(T, N, generator=g)}
    state0 = (torch.randn(1, N, 16, generator=g) * 0.1, torch.randn(1, N, 16, generator=g) * 0.1)
    st, acts, lps, vals = state0, [], [], []
    with torch.no_grad():
        for t in range(T):
            a, lp, _, v, st = agent.get_action_and_value(buf["img"][t], buf["aux"][t], st, buf["dones"][t])
            acts.append(a.float()), lps.append(lp), vals.append(v.flatten())
    buf.update(actions=torch.stack(acts), logprobs=torch.stack(lps), values=torch.stack(vals))
    nv = agent.get_value(buf["img"][-1], buf["aux"][-1], st, buf["dones"][-1]).reshape(1, -1).detach()
    buf["advantages"], buf["returns"] = compute_gae(buf["rewards"], buf["values"], buf["dones"], nv, torch.zeros(N),
                                                    0.99, 0.98)
    return buf, state0


def masked_policy_terms(newlogprob, oldlogprob, entropy, sector_mask, advantages, clip_coef, norm_adv=True):
    """Verbatim copy of the reference (train_adaptive_fps_ppo.py, branch spatiotemporal, line 371)."""
    m = sector_mask
    tick = (m.sum(dim=-1) > 0).float()
    tick_sum = tick.sum().clamp(min=1.0)
    decision_sum = m.sum().clamp(min=1.0)
    logratio = (m * (newlogprob - oldlogprob)).sum(dim=-1)
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (tick * (-logratio)).sum() / tick_sum
        approx_kl = (tick * ((ratio - 1) - logratio)).sum() / tick_sum
        clipfrac = (tick * ((ratio - 1.0).abs() > clip_coef).float()).sum() / tick_sum
    mb_advantages = advantages
    if norm_adv:
        valid = mb_advantages[tick.bool()]
        if valid.numel() > 0:
            mb_advantages = (mb_advantages - valid.mean()) / (valid.std(unbiased=False) + 1e-8)
    pg_loss1 = -mb_advantages * ratio
    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
    pg_loss = (tick * torch.max(pg_loss1, pg_loss2)).sum() / tick_sum
    entropy_loss = (m * entropy).sum() / decision_sum
    return pg_loss, entropy_loss, old_approx_kl, approx_kl, clipfrac


def reference_minibatch_loss(agent, buf, mb_envs, state0, args):
    """Literal reference update body (flat time-major minibatch, masked_policy_terms, clipped value loss mean)."""
    T, N = buf["dones"].shape
    flat = lambda k: buf[k].reshape(T * N, *buf[k].shape[2:])  # noqa: E731
    idx = torch.as_tensor(np.arange(T * N).reshape(T, N)[:, mb_envs.numpy()].ravel())
    _, newlogprob, entropy, newvalue, _ = agent.get_action_and_value(
        flat("img")[idx], flat("aux")[idx], (state0[0][:, mb_envs], state0[1][:, mb_envs]),
        buf["dones"][:, mb_envs].reshape(-1), flat("actions").long()[idx])
    pg, ent, okl, kl, cf = masked_policy_terms(newlogprob, flat("logprobs")[idx], entropy, flat("masks")[idx],
                                               flat("advantages")[idx], args.clip_coef, args.norm_adv)
    newvalue = newvalue.view(-1)
    ret, val = flat("returns")[idx], flat("values")[idx]
    v_clipped = val + torch.clamp(newvalue - val, -args.clip_coef, args.clip_coef)
    v = 0.5 * torch.max((newvalue - ret) ** 2, (v_clipped - ret) ** 2).mean()
    return pg - args.ent_coef * ent + v * args.vf_coef, pg, v, ent, okl, kl, cf


def grads(agent):
    return [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in agent.parameters()]


def perturb(agent, scale=0.05, seed=5):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in agent.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g))


# ---------------------------------------------------------------------------------------------------------- agent
def test_single_section_agent_equals_tmp02_agent():
    a1 = small_agent(seed=3, n_sections=1)
    torch.manual_seed(3)
    a0 = TMP02Agent(IMG, 3, C, 16, (4, 8), 3, 2, 16)
    for (n1, p1), (n0, p0) in zip(a1.named_parameters(), a0.named_parameters()):
        assert n1 == n0 and torch.equal(p1, p0), n1
    x, aux, st, d = torch.rand(6, *IMG), torch.rand(6, 3), a0.initial_state(6, "cpu"), torch.zeros(6)
    act = torch.randint(0, C, (6,))
    o1 = a1.get_action_and_value(x, aux, st, d, act[:, None])
    o0 = a0.get_action_and_value(x, aux, st, d, act)
    assert torch.equal(o1[1][:, 0], o0[1]) and torch.equal(o1[2][:, 0], o0[2]) and torch.equal(o1[3], o0[3])


def test_shapes_uniform_init_and_argmax():
    agent = SectionSensingAgent()                                     # full size: 137 trunk inputs, 15 logits
    assert agent.network[0].in_features == 128 + 9 and agent.actor[-1].out_features == 15
    assert agent.critic[-1].out_features == 1 and agent.lstm.hidden_size == 64
    B = 5
    a, lp, ent, v, _ = agent.get_action_and_value(torch.rand(B, 1, 34, 139), torch.rand(B, 9),
                                                  agent.initial_state(B, "cpu"), torch.zeros(B))
    assert a.shape == (B, 3) and lp.shape == (B, 3) and ent.shape == (B, 3) and v.shape == (B, 1)
    assert torch.allclose(ent, torch.full_like(ent, math.log(5)), atol=1e-3)     # std 0.01 actor head: ~uniform
    small = small_agent()
    x, aux, st, d = torch.rand(4, *IMG), torch.rand(4, 9), small.initial_state(4, "cpu"), torch.zeros(4)
    logits = small.actor(small.get_states(x, aux, st, d)[0]).view(-1, S, C)
    ad = small.get_action_and_value(x, aux, st, d, deterministic=True)[0]
    assert torch.equal(ad, logits.argmax(-1))
    lp = small.get_action_and_value(x, aux, st, d, action=ad)[1]
    assert torch.allclose(lp, torch.log_softmax(logits, -1).gather(-1, ad[..., None])[..., 0], atol=1e-6)


# ---------------------------------------------------------------------------------------------------------- update
def test_replay_reproduces_rollout_logprobs():
    agent = small_agent()
    buf, state0 = rollout(agent)
    out = section_minibatch_update(agent, torch.optim.SGD(agent.parameters(), lr=0.0), buf, torch.arange(8), state0,
                                   ARGS, step=False)
    assert abs(float(out["approx_kl"])) < 1e-6 and abs(float(out["old_approx_kl"])) < 1e-6
    assert float(out["clipfrac"]) == 0.0


@pytest.mark.parametrize("chunk", [None, 1, 3, 4])
def test_chunked_update_equals_reference(chunk):
    agent = small_agent()
    buf, state0 = rollout(agent)
    perturb(agent, scale=0.3)                                         # ratios != 1, some clipped
    mb = torch.tensor([5, 1, 6, 2])
    agent.zero_grad()
    loss, pg, v, ent, okl, kl, cf = reference_minibatch_loss(agent, buf, mb, state0, ARGS)
    loss.backward()
    g_ref = grads(agent)
    out = section_minibatch_update(agent, torch.optim.SGD(agent.parameters(), lr=0.0), buf, mb, state0, ARGS,
                                   chunk_envs=chunk, step=False)
    for name, a, b in (("pg", out["policy_loss"], pg), ("v", out["value_loss"], v), ("ent", out["entropy"], ent),
                       ("old_kl", out["old_approx_kl"], okl), ("kl", out["approx_kl"], kl), ("clip", out["clipfrac"], cf)):
        assert torch.allclose(a, b.detach(), rtol=1e-5, atol=1e-6), name
    for (name, _), a, b in zip(agent.named_parameters(), grads(agent), g_ref):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7), name
    assert float(cf) > 0                                              # the clipping branch is exercised


@pytest.mark.parametrize("chunk", [None, 3])
def test_single_section_update_equals_tmp02(chunk):
    agent = small_agent(n_sections=1)
    buf, state0 = rollout(agent, p_mask=0.4)
    perturb(agent)
    mb = torch.tensor([0, 7, 3, 4])
    out = section_minibatch_update(agent, torch.optim.SGD(agent.parameters(), lr=0.0), buf, mb, state0, ARGS,
                                   chunk_envs=chunk, step=False)
    g1 = grads(agent)
    torch.manual_seed(0)
    tmp = TMP02Agent(IMG, 3, C, 16, (4, 8), 3, 2, 16)
    tmp.load_state_dict(agent.state_dict())
    buf0 = {**buf, **{k: buf[k][..., 0] for k in ("actions", "logprobs", "masks")}}
    ref = tmp02_minibatch_update(tmp, torch.optim.SGD(tmp.parameters(), lr=0.0), buf0, mb, state0, ARGS, chunk_envs=chunk,
                           step=False)
    for k in ("policy_loss", "value_loss", "entropy", "old_approx_kl", "approx_kl", "clipfrac"):
        assert torch.allclose(out[k], ref[k], rtol=1e-5, atol=1e-7), k
    for (name, _), a, b in zip(agent.named_parameters(), g1, grads(tmp)):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-8), name


def logits_grad(agent, buf, mb, state0, chunk=None):
    """Gradient of the update loss w.r.t. the actor logits of every replayed tick, (T * E, S, C) time-major."""
    store = []

    def keep(mod, inp, out):                                          # returns None: the output is unchanged
        out.retain_grad()
        store.append(out)

    h = agent.actor.register_forward_hook(keep)
    section_minibatch_update(agent, torch.optim.SGD(agent.parameters(), lr=0.0), buf, mb, state0, ARGS,
                             chunk_envs=chunk, step=False)
    h.remove()
    return torch.cat([o.grad for o in store]).view(-1, agent.n_sections, agent.n_choices)


def test_unapplied_components_get_exactly_zero_gradient():
    agent = small_agent()
    buf, state0 = rollout(agent, p_mask=0.5)
    perturb(agent)
    mb = torch.tensor([2, 0, 5, 7])
    for chunk in (None, 2):
        g = logits_grad(agent, buf, mb, state0, chunk)
        if chunk:                                                     # chunks are replayed env-chunk by env-chunk
            T = buf["dones"].shape[0]
            g = torch.cat([g[i * T * 2:(i + 1) * T * 2].view(T, 2, S, C) for i in range(2)], dim=1).reshape(-1, S, C)
        m = buf["masks"][:, mb].reshape(-1, S)
        mixed = (m.sum(-1) > 0)[:, None] & (m == 0)                   # unapplied component of a tick where another applied
        assert bool(mixed.any())
        assert torch.count_nonzero(g[m == 0]) == 0                    # policy AND entropy gradient exactly 0
        assert torch.count_nonzero(g[mixed]) == 0
        assert bool((g[m == 1].abs().sum(-1) > 0).all())              # applied components do receive gradient


def test_never_applied_section_actor_rows_untouched():
    agent = small_agent()
    buf, state0 = rollout(agent, p_mask=0.6)
    buf["masks"][..., 2] = 0.0                                        # the right section never acquires
    perturb(agent)
    section_minibatch_update(agent, torch.optim.SGD(agent.parameters(), lr=0.0), buf, torch.arange(8), state0, ARGS,
                             step=False)
    w, b = agent.actor[-1].weight.grad, agent.actor[-1].bias.grad
    assert torch.count_nonzero(w[2 * C:]) == 0 and torch.count_nonzero(b[2 * C:]) == 0
    assert torch.count_nonzero(w[:2 * C]) > 0
    before = {k: v.clone() for k, v in agent.state_dict().items()}
    opt = torch.optim.Adam(agent.parameters(), lr=1e-2)
    for _ in range(3):
        section_minibatch_update(agent, opt, buf, torch.arange(8), state0, ARGS)
    after = agent.state_dict()
    assert torch.equal(after["actor.4.weight"][2 * C:], before["actor.4.weight"][2 * C:])
    assert torch.equal(after["actor.4.bias"][2 * C:], before["actor.4.bias"][2 * C:])
    assert not torch.equal(after["actor.4.weight"][:2 * C], before["actor.4.weight"][:2 * C])


def test_joint_ratio_is_product_of_applied_ratios():
    agent = small_agent()
    buf, state0 = rollout(agent, T=6, N=4, p_mask=0.5)
    perturb(agent)
    T, N = 6, 4
    with torch.no_grad():
        _, new, _, _, _ = agent.get_action_and_value(buf["img"].reshape(T * N, *IMG), buf["aux"].reshape(T * N, -1),
                                                     state0, buf["dones"].reshape(-1),
                                                     buf["actions"].reshape(T * N, S).long())
    m, old = buf["masks"].reshape(-1, S), buf["logprobs"].reshape(-1, S)
    joint = (m * (new - old)).sum(-1).exp()
    prod = torch.ones(T * N)
    for s in range(S):
        prod = prod * torch.where(m[:, s] > 0, (new[:, s] - old[:, s]).exp(), torch.ones(T * N))
    assert torch.allclose(joint, prod, rtol=1e-5)


def test_all_unapplied_minibatch_gives_zero_policy_terms():
    agent = small_agent()
    buf, state0 = rollout(agent)
    buf["masks"].zero_()
    perturb(agent)
    out = section_minibatch_update(agent, torch.optim.SGD(agent.parameters(), lr=0.0), buf, torch.arange(8), state0,
                                   ARGS, step=False)
    for k in ("policy_loss", "entropy", "approx_kl", "old_approx_kl", "clipfrac"):
        assert float(out[k]) == 0.0, k
    assert float(out["value_loss"]) > 0
    assert all(bool(torch.isfinite(g).all()) for g in grads(agent))
    assert torch.count_nonzero(agent.actor[-1].weight.grad) == 0

