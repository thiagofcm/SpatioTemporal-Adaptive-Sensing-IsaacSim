"""Frame-cost calibration of TMP04 on the TMP03 fixed-rate evaluations (no simulation): how a per-acquisition cost
changes the ranking of the fixed sensing rates by expected episode return, with the TMP02 / TMP04 reward and counting
convention, in the 7.0 m sectioned corridor (NAV18 s42 model_1999, sec3p_c180: 180 identical episodes per rate).

Copy of AdaptiveSensing/scripts/temporal/frame_cost_calibration.py (TMP02, unchanged); the method is identical:
    navigation_return    = episodes.csv nav_return (sum of the unchanged NAV18 env reward)
    charged_acquisitions = episode_frame_count - 1: the reset scan is free, the scan at the episode-end instant is never
                           gated, a scan accepted on the last control step is charged (= TemporalSensing's `causal`,
                           training/temporal/temporal_sensing.py; checked again here with tests/sim/tmp04_validation.py)
    penalized_return     = navigation_return - frame_cost * charged_acquisitions       (TMP04 sensing reward, summed;
                           the budget penalty is inactive: at most 241 frames in 60 s < budget 500)
Crossover of rates A, B: c* = (mean R_A - mean R_B) / (mean N_A - mean N_B); 95 % interval from a paired bootstrap.
Differences: TMP03 inputs; the tabulated costs are the TMP02 / TMP04 sweep grid; a per-group breakdown (intra / inter /
pole_start, from episodes_detail.csv) of the table and the crossovers; bookkeeping checks on the recordings.

    python3 AdaptiveSensing/scripts/temporal/frame_cost_calibration_sec7m.py
Output: AdaptiveSensing/eval/temporal/TMP04_sec7m-pstart_adaptive-nav18/frame_cost_calibration/
"""
import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
TMP03 = "AdaptiveSensing/eval/temporal/TMP03_sectioned7m-pstart_fixed-rate-nav18/sec3p_c180"
RUN = "2026-12-01_00-56-49_ppo_cnn_dense_n4096_s42_model_1999_fixed{}Hz"
RATES = [0.2, 0.5, 1.0, 2.0, 4.0]
CONTROL_DT = 0.2
COSTS = [0.0, 0.1, 0.15, 0.2, 0.3, 0.4]                         # TMP02's sweep grid, kept for TMP04
GROUPS = ["intra", "inter", "pole_start"]
OUT = "AdaptiveSensing/eval/temporal/TMP04_sec7m-pstart_adaptive-nav18/frame_cost_calibration"
p = argparse.ArgumentParser()
p.add_argument("--grid_max", type=float, default=4.5)
p.add_argument("--grid_step", type=float, default=0.005)
p.add_argument("--bootstrap", type=int, default=5000)
p.add_argument("--tag", default=None)
args = p.parse_args()


def load(hz):
    d = os.path.join(ROOT, TMP03, RUN.format(f"{hz:g}"))
    rows = list(csv.DictReader(open(os.path.join(d, "episodes.csv"))))
    det = {int(r["episode"]): r for r in csv.DictReader(open(os.path.join(d, "episodes_detail.csv")))}
    f = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    ep = np.array([int(r["episode"]) for r in rows])
    frames = f("episode_frame_count")
    # bookkeeping checks against the per-episode sensing record
    chk = {"frames_eq_detail_accepted": all(int(frames[i]) == int(det[e]["accepted_scans"]) for i, e in enumerate(ep)),
           "frames_eq_accepted_times": all(int(frames[i]) == len(det[e]["accepted_scan_times_s"].split())
                                           for i, e in enumerate(ep)),
           "reset_scan_at_t0": all(det[e]["accepted_scan_times_s"].split()[0] == "0.00" for e in ep),
           "nav_return_eq_detail": bool(np.allclose(f("nav_return"), [float(det[e]["episode_return"]) for e in ep],
                                                    atol=1e-3)),
           "adaptive_return_eq_nav_return_at_fc0": bool(np.allclose(f("adaptive_return"), f("nav_return"), atol=1e-3)),
           "max_frames": int(frames.max())}
    return {"dir": os.path.relpath(d, ROOT), "R": f("nav_return"), "N": frames - 1,
            "steps": f("n_steps"), "dur": f("n_steps") * CONTROL_DT, "outcome": np.array([r["outcome"] for r in rows]),
            "episode": ep, "group": np.array([det[e]["group"] for e in ep]), "checks": chk}


D = {hz: load(hz) for hz in RATES}
ep0, g0 = D[RATES[0]]["episode"], D[RATES[0]]["group"]
assert all(np.array_equal(D[h]["episode"], ep0) and np.array_equal(D[h]["group"], g0) for h in RATES), "episodes must be paired"
checks = {f"{h:g}Hz": D[h]["checks"] for h in RATES}
assert all(all(v for k, v in c.items() if k != "max_frames") for c in checks.values()), checks
assert max(c["max_frames"] for c in checks.values()) <= 500, "budget penalty would be active"
n_ep = len(ep0)
SUBSETS = {"all": np.ones(n_ep, dtype=bool), **{g: g0 == g for g in GROUPS}}


def stats(hz, c, sub="all"):
    m = SUBSETS[sub]
    d = {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in D[hz].items()}
    pen = d["R"] - c * d["N"]
    return {"subset": sub, "episodes": int(m.sum()), "rate_hz": hz, "frame_cost": c,
            "penalized_return_mean": pen.mean(), "penalized_return_std": pen.std(ddof=1),
            "navigation_return_mean": d["R"].mean(),
            "success_rate": float((d["outcome"] == "success").mean()),
            "collision_rate": float((d["outcome"] == "collision").mean()),
            "timeout_rate": float((d["outcome"] == "timeout").mean()),
            "charged_acquisitions_mean": d["N"].mean(), "effective_rate_hz_mean": (d["N"] / d["dur"]).mean(),
            "episode_duration_s_mean": d["dur"].mean(), "penalized_reward_per_step_mean": (pen / d["steps"]).mean()}


os.makedirs(os.path.join(ROOT, OUT), exist_ok=True)
sfx = f"_{args.tag}" if args.tag else ""
table = [stats(hz, c, s) for s in SUBSETS for c in COSTS for hz in RATES]
with open(os.path.join(ROOT, OUT, f"fixed_rate_penalized_returns{sfx}.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows([{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in table])

grid = np.round(np.arange(0.0, args.grid_max + 1e-12, args.grid_step), 6)
rng = np.random.default_rng(0)
result = {}
for s, m in SUBSETS.items():
    R_ = {h: D[h]["R"][m] for h in RATES}
    N_ = {h: D[h]["N"][m] for h in RATES}
    M = {h: np.array([(R_[h] - c * N_[h]).mean() for c in grid]) for h in RATES}
    if s == "all":
        with open(os.path.join(ROOT, OUT, f"dense_grid{sfx}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame_cost"] + [f"mean_penalized_return_{h:g}Hz" for h in RATES] + ["best_rate_hz", "ranking_best_first"])
            for i, c in enumerate(grid):
                order = sorted(RATES, key=lambda h: -M[h][i])
                w.writerow([c] + [round(M[h][i], 4) for h in RATES] + [order[0], " > ".join(f"{h:g}" for h in order)])
    k = int(m.sum())
    idx = rng.integers(0, k, (args.bootstrap, k))
    cross = []
    for a, b in itertools.combinations(RATES, 2):
        dR, dN = R_[a] - R_[b], N_[a] - N_[b]
        c = dR.mean() / dN.mean()
        bs = dR[idx].mean(1) / dN[idx].mean(1)
        cross.append({"pair": f"{a:g} vs {b:g} Hz", "crossover_cost": round(float(c), 4),
                      "ci95": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                      "better_below_crossover": f"{(a if dR.mean() > 0 else b):g} Hz",
                      "mean_nav_return_diff": round(float(dR.mean()), 3), "mean_charged_diff": round(float(dN.mean()), 2),
                      "paired_nav_return_diff_se": round(float(dR.std(ddof=1) / np.sqrt(k)), 3)})
    changes, prev = [], None
    for i, c in enumerate(grid):
        order = tuple(sorted(RATES, key=lambda h: -M[h][i]))
        if order != prev:
            changes.append({"from_cost": float(c), "ranking_best_first": [f"{h:g} Hz" for h in order]})
            prev = order
    best_at = {f"{c:g}": f"{max(RATES, key=lambda h: (R_[h] - c * N_[h]).mean()):g} Hz" for c in COSTS}
    result[s] = {"episodes": k, "crossovers": cross, "ranking_changes_on_grid": changes, "best_rate_at_sweep_costs": best_at}

json.dump({"source": {f"{h:g}Hz": D[h]["dir"] for h in RATES}, "episodes": n_ep,
           "convention": "charged = episode_frame_count - 1 (reset scan not charged; scan at the episode-end instant never "
                         "gated; a scan accepted on the last control step is charged) = TMP02 / TMP04 (TemporalSensing)",
           "costs": COSTS, "grid": [float(grid[0]), float(grid[-1]), args.grid_step], "bookkeeping_checks": checks,
           "subsets": result},
          open(os.path.join(ROOT, OUT, f"crossovers{sfx}.json"), "w"), indent=1)

for s in SUBSETS:
    print(f"\n=== {s} ({int(SUBSETS[s].sum())} episodes)")
    print(f"{'cost':>6} {'Hz':>4} {'pen.ret':>9} {'sd':>7} {'nav.ret':>8} {'succ':>5} {'coll':>5} {'tout':>5} "
          f"{'charged':>8} {'eff.Hz':>7} {'dur s':>6} {'pen/step':>9}")
    for r in (x for x in table if x["subset"] == s):
        print(f"{r['frame_cost']:6.3f} {r['rate_hz']:4g} {r['penalized_return_mean']:9.2f} {r['penalized_return_std']:7.2f} "
              f"{r['navigation_return_mean']:8.2f} {r['success_rate']:5.2f} {r['collision_rate']:5.2f} {r['timeout_rate']:5.2f} "
              f"{r['charged_acquisitions_mean']:8.1f} {r['effective_rate_hz_mean']:7.3f} {r['episode_duration_s_mean']:6.1f} "
              f"{r['penalized_reward_per_step_mean']:9.4f}")
    print("best rate at the sweep costs:", result[s]["best_rate_at_sweep_costs"])
    print("crossovers:")
    for x in result[s]["crossovers"]:
        print("  ", x)
    print("ranking changes on the grid:")
    for x in result[s]["ranking_changes_on_grid"]:
        print("  ", x)
print("\nbookkeeping checks:", json.dumps(checks))
