#!/usr/bin/env python3
"""Action noise of PPO navigation runs: per-channel std (linear v, angular w) from the checkpoints, plus the TensorBoard
curves logged by RSL-RL (Policy/mean_std = mean over both channels, entropy, reward, progress, goal / safety
fractions). Read-only; works on finished and running runs (no simulator).

    python tools/action_std.py <run_dir> [<run_dir> ...]               # table at every saved checkpoint
    python tools/action_std.py <run_dir> ... --plot out.png            # + figure (curves vs iteration)
    python tools/action_std.py <run_dir> --watch 300                   # reprint every 300 s (monitor a running training)

RSL-RL logs only the mean std; the per-channel values come from distribution.std_param in model_<it>.pt (saved every
save_interval = 100 iterations).
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import time

import numpy as np

TAGS = {"mean_std": "Policy/mean_std", "entropy": "Loss/entropy", "reward": "Train/mean_reward",
        "progress": "Episode_Reward/progress", "goal": "Episode_Termination/goal",
        "safety": "Episode_Termination/safety_violation", "collision": "Episode_Termination/physical_collision",
        "timeout": "Episode_Termination/timeout"}


def scalars(run_dir: str) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    ea.Reload()
    have = set(ea.Tags()["scalars"])
    out = {}
    for k, t in TAGS.items():
        if t in have:
            ev = ea.Scalars(t)
            out[k] = (np.array([e.step for e in ev]), np.array([e.value for e in ev]))
    return out


def checkpoint_std(run_dir: str) -> list:
    """[(iteration, std_v, std_w)] from the saved checkpoints."""
    import torch
    rows = []
    for p in glob.glob(os.path.join(run_dir, "model_*.pt")):
        it = int(re.search(r"model_(\d+)\.pt$", p).group(1))
        sd = torch.load(p, map_location="cpu", weights_only=False)["actor_state_dict"]
        key = next(k for k in sd if k.endswith("std_param"))
        s = sd[key].float()
        if key.endswith("log_std_param"):
            s = s.exp()
        rows.append((it, float(s[0]), float(s[1])))
    return sorted(rows)


def at(curve, it, win=10):
    if curve is None:
        return float("nan")
    st, v = curve
    m = (st >= it - win) & (st <= it + win)
    return float(v[m].mean()) if m.any() else float("nan")


def table(run_dir: str):
    sc = scalars(run_dir)
    print(f"== {run_dir}")
    print(f"{'iter':>6} {'std_v':>8} {'std_w':>8} {'mean_std':>9} {'entropy':>8} {'reward':>8} {'progress':>9} {'goal':>6} {'safety':>7} {'collis':>7} {'timeout':>7}")
    for it, sv, sw in checkpoint_std(run_dir):
        print(f"{it:6d} {sv:8.3f} {sw:8.3f} {at(sc.get('mean_std'), it):9.3f} {at(sc.get('entropy'), it):8.3f} "
              f"{at(sc.get('reward'), it):8.2f} {at(sc.get('progress'), it):9.2f} {at(sc.get('goal'), it):6.3f} {at(sc.get('safety'), it):7.3f} {at(sc.get('collision'), it):7.3f} {at(sc.get('timeout'), it):7.3f}")
    if "mean_std" in sc:
        st, v = sc["mean_std"]
        print(f"   latest logged iteration {int(st[-1])}: mean_std {v[-1]:.3f}")


def plot(runs: list, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.5))
    for r in runs:
        sc = scalars(r)
        lab = os.path.basename(os.path.dirname(os.path.normpath(r)))[:5]
        ck = checkpoint_std(r)
        if ck:
            it = [c[0] for c in ck]
            line, = axs[0, 0].plot(it, [c[1] for c in ck], "o-", ms=3, label=f"{lab} v")
            axs[0, 0].plot(it, [c[2] for c in ck], "s--", ms=3, color=line.get_color(), label=f"{lab} w")
        for ax, k in ((axs[0, 1], "entropy"), (axs[0, 2], "reward"), (axs[1, 0], "progress"), (axs[1, 1], "goal"),
                      (axs[1, 2], "safety"), (axs[1, 2], "collision")):
            if k in sc:
                st, v = sc[k]
                ax.plot(st, v, lw=1, label=lab if k != "collision" else f"{lab} collision", ls="--" if k == "collision" else "-")
    axs[0, 0].set_yscale("log")
    for ax, t in zip(axs.ravel(), ("action std per channel (checkpoints; solid v, dashed w; log)", "entropy loss",
                                   "mean reward", "progress reward / episode", "goal fraction", "safety-violation / physical-collision fraction")):
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print("figure:", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--watch", type=float, default=None, help="reprint every N seconds")
    a = ap.parse_args()
    while True:
        for r in a.runs:
            table(r)
        if a.plot:
            plot(a.runs, a.plot)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
