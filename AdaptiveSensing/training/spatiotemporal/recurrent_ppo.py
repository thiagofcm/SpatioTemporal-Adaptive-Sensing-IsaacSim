"""Recurrent PPO with per-section causal masks (STS02): GAE and the chunked minibatch update, with the reference
spatiotemporal policy terms. Independent implementation, written from the temporal one as a template
(AdaptiveSensing/training/temporal/recurrent_ppo.py: same GAE, same chunked gradient accumulation).

GAE (reference line 647): every tick, gamma, gae_lambda; done = terminated | truncated (no bootstrap through a time-out).

Reference: adaptive_sensor_policy (branch spatiotemporal) AdaptiveFPS/scripts/train_adaptive_fps_ppo.py
`masked_policy_terms` (line 371) and the update loop (764-816). With m (T, N, S) the section masks stored at the
action's own tick (m[t, n, s] = 1 iff section s accepted the native scan of tick t, i.e. a[t, n, s] was applied):

    rho_t  = sum_s m_{t,s} (log pi_s^new - log pi_s^old)           joint log-ratio over APPLIED sections only
    r_t    = exp(rho_t);   u_t = 1[sum_s m_{t,s} >= 1]                one clipped ratio per tick (joint clipping)
    A_t    normalized over {u_t = 1} of the whole minibatch (mean, population std, + 1e-8)
    L_pg   = sum_t u_t max(-A_t r_t, -A_t clip(r_t, 1 +- eps)) / max(sum u, 1)
    H      = sum_{t,s} m_{t,s} H_s / max(sum m, 1)                    mean entropy per APPLIED section decision
    L_v    = (clipped) value loss over EVERY tick
    loss   = L_pg - ent_coef H + vf_coef L_v;    approx KL, old KL, clipfrac over {u_t = 1}

An unapplied component (m_{t,s} = 0) enters neither rho_t nor H: its logits get exactly zero policy and entropy
gradient, also when another section of the same tick acquired. With S = 1 every term equals the temporal minibatch_update.

Chunking (as the temporal minibatch_update): the minibatch is split into chunks of whole envs; every per-tick
sum is divided by the MINIBATCH denominators (sum u, sum m, T * E), the advantage statistics are taken over the whole
minibatch first, and the gradients of all chunks are accumulated before the single clip_grad_norm_ / optimizer step.
Torch only (no Isaac Sim).
"""
from __future__ import annotations

import torch
import torch.nn as nn


@torch.no_grad()
def compute_gae(rewards, values, dones, next_value, next_done, gamma, gae_lambda):
    """(T, N) tensors; dones[t] = done flag stored WITH obs[t] (reference convention). Returns advantages, returns."""
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    lastgaelam = torch.zeros_like(next_value)
    for t in reversed(range(T)):
        if t == T - 1:
            nextnonterminal, nextvalues = 1.0 - next_done, next_value
        else:
            nextnonterminal, nextvalues = 1.0 - dones[t + 1], values[t + 1]
        delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
        advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
    return advantages, advantages + values


def section_minibatch_update(agent, optimizer, buf, mb_envs, initial_lstm_state, args, chunk_envs=None, step=True):
    """One minibatch (the envs `mb_envs`, all T steps) with gradient accumulation over env chunks.

    buf: (T, N, ...) tensors: img, aux, advantages, returns, values, dones (T, N); actions, logprobs, masks (T, N, S).
    args: clip_coef, norm_adv, clip_vloss, ent_coef, vf_coef, max_grad_norm. step=False leaves the accumulated
    gradients in place (tests). Returns the diagnostics as 0-dim tensors (no host sync), plus per-section entropy sums
    and applied-decision counts (S,)."""
    T, E = buf["masks"].shape[0], len(mb_envs)
    chunk_envs = E if not chunk_envs else min(int(chunk_envs), E)
    m_all = buf["masks"][:, mb_envs]                                   # (T, E, S)
    tick_all = (m_all.sum(dim=-1) > 0).float()                         # (T, E)
    tick_sum = tick_all.sum().clamp(min=1.0)
    decision_sum = m_all.sum().clamp(min=1.0)
    n_ticks = float(T * E)
    adv_all = buf["advantages"][:, mb_envs]
    if args.norm_adv:                                    # applied-tick statistics of the whole minibatch
        cnt = tick_all.sum()
        mean = (adv_all * tick_all).sum() / cnt.clamp(min=1)
        std = (((adv_all - mean) ** 2) * tick_all).sum().div(cnt.clamp(min=1)).sqrt()
        adv_all = torch.where(cnt > 0, (adv_all - mean) / (std + 1e-8), adv_all)
    optimizer.zero_grad(set_to_none=True)
    dev = m_all.device
    acc = {k: torch.zeros((), device=dev) for k in ("pg", "v", "ent", "old_kl", "kl", "clip")}
    ent_sec = torch.zeros(m_all.shape[-1], device=dev)
    for c0 in range(0, E, chunk_envs):
        ce = mb_envs[c0:c0 + chunk_envs]
        C = len(ce)
        sel = lambda k: buf[k][:, ce].reshape(T * C, *buf[k].shape[2:])  # noqa: E731  (time-major)
        m = sel("masks")                                                   # (B, S)
        tick = (m.sum(dim=-1) > 0).float()                                 # (B,)
        _, newlogprob, entropy, newvalue, _ = agent.get_action_and_value(
            sel("img"), sel("aux"), (initial_lstm_state[0][:, ce], initial_lstm_state[1][:, ce]), sel("dones"),
            sel("actions").long())
        logratio = (m * (newlogprob - sel("logprobs"))).sum(dim=-1)       # joint, applied sections only
        ratio = logratio.exp()
        with torch.no_grad():
            acc["old_kl"] += (tick * (-logratio)).sum()
            acc["kl"] += (tick * ((ratio - 1) - logratio)).sum()
            acc["clip"] += (tick * ((ratio - 1.0).abs() > args.clip_coef).float()).sum()
            ent_sec += (m * entropy).sum(dim=0)
        mb_adv = adv_all[:, c0:c0 + C].reshape(-1)
        pg_loss1 = -mb_adv * ratio
        pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
        pg_sum = (tick * torch.max(pg_loss1, pg_loss2)).sum()
        newvalue = newvalue.view(-1)
        ret, val = sel("returns"), sel("values")
        if args.clip_vloss:
            v_unclipped = (newvalue - ret) ** 2
            v_clipped = val + torch.clamp(newvalue - val, -args.clip_coef, args.clip_coef)
            v_sum = 0.5 * torch.max(v_unclipped, (v_clipped - ret) ** 2).sum()
        else:
            v_sum = 0.5 * ((newvalue - ret) ** 2).sum()
        ent_sum = (m * entropy).sum()
        loss = pg_sum / tick_sum - args.ent_coef * ent_sum / decision_sum + args.vf_coef * v_sum / n_ticks
        loss.backward()
        acc["pg"] += pg_sum.detach()
        acc["v"] += v_sum.detach()
        acc["ent"] += ent_sum.detach()
    grad_norm = None
    if step:
        grad_norm = nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
        optimizer.step()
    return {"policy_loss": acc["pg"] / tick_sum, "value_loss": acc["v"] / n_ticks, "entropy": acc["ent"] / decision_sum,
            "old_approx_kl": acc["old_kl"] / tick_sum, "approx_kl": acc["kl"] / tick_sum,
            "clipfrac": acc["clip"] / tick_sum, "grad_norm": grad_norm, "applied_ticks": tick_all.sum(),
            "entropy_section_sum": ent_sec, "decisions_section": m_all.sum(dim=(0, 1))}
