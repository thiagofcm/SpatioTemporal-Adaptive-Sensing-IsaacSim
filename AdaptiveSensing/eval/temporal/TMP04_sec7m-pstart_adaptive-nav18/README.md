# TMP04_sec7m-pstart_adaptive-nav18

Temporal adaptive sensing in the 7.0 m sectioned corridor: recurrent PPO (LSTM, causal-tick masking) of a sensing-rate
policy over the frozen NAV18 dense 3D-LiDAR navigation policy (seed 42, `model_1999.pt`), in NAV18's training scene
(empty A 2.4 m | zigzag poles 2.2 m with the 1,079-entry displacement pool | empty B 2.4 m; A / B / P starts).
Evaluation: `sec3p_c180` (180 episodes, 30 per category; the TMP03 and NAV18 episodes).

Status (2026-12-01): implemented and validated; frame costs calibrated; **sweep not launched**.

## Method: TMP02's, unchanged

Reused without modification: `training/temporal/temporal_sensing.py` (real-robot scan gate, decision at each 5 Hz
control instant gating that instant's native 4 Hz scan, `set_target_fps` re-anchoring, ratios
[fps/4, clip(steps_since/25), clip(frames/500)], masks, reward = env reward − frame_cost × accepted − budget penalty;
reset frame free), `evaluation/temporal/scan_gate.py`, `training/temporal/recurrent_ppo.py` (GAE, masked chunked
update), `training/temporal/sensing_agent.py` (LSTM 64, heads, init), `common/nav_policy.py` (`load_nav_policy`,
`nav_contract_mismatches`). Actions {0.2, 0.5, 1, 2, 4} Hz, reset rate 4 Hz. PPO: 1024 envs × 256 steps, 763
iterations (200,015,872 steps), 8 minibatches, 4 epochs, γ 0.99, λ 0.98, clip 0.2, entropy 0.05, vf 0.5, grad norm
0.5, lr 3e-4, seed 1, `update_chunk_envs` 128, checkpoint every 50 iterations.

## Differences from TMP02 (all in new `_sec7m` files; no existing file modified)

| item | TMP02 | TMP04 |
|---|---|---|
| navigation policy | NAV05 (corridor chase, 34 × 139 LiDAR) | NAV18 s42 model_1999 (sectioned 7 m, 15 × 10 dense LiDAR) |
| nav settings resolver | `nav_policy.nav_run_cfgs` (NAV05 classes) | `nav_policy_sec7m.nav_run_cfgs_sec7m` (run's own task + CNN pipeline by grid columns) |
| sensing encoder | NAV05 arch: 3 × conv 3×3 stride 2, no padding → 3072 → 128 | NAV18 dense arch: conv 3×3 strides 1/2/2, pad 1 replicate → (64, 3, 4) = 768 → 128 (121,728 params); random init |
| agent keys | `cnn_stride` | `cnn_strides`, `cnn_padding`, `cnn_padding_mode` |
| env | NAV05's env, 70 s, fast path on | NAV18's env (written out), 60 s, fast path off |
| episode frames | ≤ 281 | ≤ 241 (budget 500 still unreachable) |

Sensing agent: 180,486 parameters. TMP02's NAV05-style encoder cannot be used: on 10 × 15 it collapses to (0, 1).

Resolved env of the smoke run vs NAV18's `params/env.yaml` (552 keys): differs only in `scene.num_envs` (1024 vs 4096),
`scene.terrain.num_envs` and `scene.lidar_floor.spawn.boxes` (derived from num_envs), `seed` (1, TMP02's trainer seed)
and `log_dir`. NAV18 input contract (`nav_contract_mismatches`): none.

## Files

| file | role |
|---|---|
| `AdaptiveSensing/common/nav_policy_sec7m.py` | `nav_run_cfgs_sec7m`; re-exports `load_nav_policy`, `nav_contract_mismatches` |
| `AdaptiveSensing/training/temporal/sensing_agent_sec7m.py` | `SensingAgentSec7m(SensingAgent)`: dense encoder; methods inherited |
| `AdaptiveSensing/scripts/temporal/train_temporal_ppo_sec7m.py` | copy of `train_temporal_ppo.py` (imports, encoder keys, NAV18 default, messages) |
| `AdaptiveSensing/scripts/temporal/evaluate_adaptive_sec7m.py` | `evaluate_adaptive.py` sensing loop + TMP03 env / protocol / policy setup |
| `AdaptiveSensing/scripts/temporal/frame_cost_calibration_sec7m.py` | TMP02 calibration on TMP03 recordings, sweep costs, per-group |
| `AdaptiveSensing/configs/temporal/TMP04_sec7m-pstart_adaptive-nav18.yaml` | config; sweep `agent.frame_cost` |
| `tests/unit/test_sensing_agent_sec7m.py` | 13 unit tests |
| `tests/sim/tmp04_validation.py` | `--fixed <hz>` vs TMP03, `--adaptive` rule check |

## Commands

```bash
# one sweep member (i = 0..5 -> frame_cost 0.0, 0.1, 0.15, 0.2, 0.3, 0.4); resume: same command + --resume auto
bin/isaacrun -g <gpu> -- python AdaptiveSensing/scripts/temporal/train_temporal_ppo_sec7m.py --headless \
    --config AdaptiveSensing/configs/temporal/TMP04_sec7m-pstart_adaptive-nav18.yaml --sweep_index <i>
bin/isaacrun -g <gpu> -- python AdaptiveSensing/scripts/temporal/evaluate_adaptive_sec7m.py --headless \
    --checkpoint <run>/checkpoints/model_00762.pt          # [--force_fps <hz>] equivalence check vs TMP03
bin/isaacrun -g <gpu> -- python tests/sim/tmp04_validation.py --headless --fixed <hz> | --adaptive
bin/isaacrun -g <gpu> -- python AdaptiveSensing/scripts/temporal/frame_cost_calibration_sec7m.py
```

## Validation (2026-12-01; `validation/`, console logs in `validation/console/`)

* **Unit** (`tests/unit/test_sensing_agent_sec7m.py`, 13 tests): encoder layer layout and state-dict keys = NAV18's
  `cnns.lidar.*` (shapes equal; weights not NAV18's); given NAV18's weights the encoder output equals
  `DenseRangeEncoder`'s (architecture functionally identical, incl. replicate padding); conv output shapes
  (16,10,15) / (32,5,8) / (64,3,4); 121,728 encoder parameters; heads and all methods are `SensingAgent`'s; done
  resets only those envs; replay reproduces rollout log-probs; chunked update = literal reference update (losses,
  KL, gradients) for chunks None / 1 / 3 / 4; gradients reach all 6 encoder tensors; config = NAV18 env (except
  num_envs) + TMP02 agent (except checkpoint / encoder keys). Full unit suite: **204 passed, 1 skipped**.
* **Fixed rates vs TMP03** (`tmp04_validation_fixed*.json`; 180 `sec3p_c180` episodes; frame cost 0.2 on purpose):
  4, 2, 0.5, 0.2 Hz identical to TMP03 in every episode (outcome, steps, nav return, accepted / native scans, mean /
  max observation age, category). Frame-cost bookkeeping at all 5 rates: 0 violations of causal = accepted − 1,
  frame-cost sum = 0.2 × (accepted − 1), return = nav_return − 0.2 × (accepted − 1), budget penalty 0.
  1 Hz: see the reproducibility note (3 of 5 runs identical to TMP03).
* **Random sensing actions** (`tmp04_validation_adaptive.json`; TMP04 training env, 256 envs × 1200 ticks, 6,638
  episodes, all six categories): 0 violations of the literal accept / re-anchor / discard rule, masks, rewards,
  frame / causal counts, episode return and return identity, ratios, reset observations, sensing image = held scan;
  native intervals 0.2 / 0.4 s only; 668 terminal ticks with an accepted scan (charged); NAV18 unchanged.
* **Evaluator** (`validation/evaluator/`, smoke checkpoint): `--force_fps 2` identical to TMP03 2 Hz in every column of
  `episodes.csv` and `episodes_detail.csv`; `--force_fps 4` identical except episode 157 (nav return 66.636 vs 66.638,
  final pose differs by < 6 mm; same steps, outcome, scans, scan times) — float-level simulator variation; policy
  (argmax) run completes (smoke policy: almost always 2 Hz). Checks: layouts as protocol, start / pole placement
  errors < 3e-6 m, NAV18 frozen, adaptive_return − reward sum ≤ 5e-4 (rounding), charged = accepted − 1 everywhere.
* **Smoke training** (sweep index 3, frame cost 0.2, 3 iterations, checkpoint every iteration;
  `AdaptiveSensing/runs/temporal/TMP04_sec7m-pstart_adaptive-nav18/2026-12-01_07-59-25_ppo_lstm_n1024_s1_fc0.2_smoke/`):
  rollout 31.5–32.6 s, update 5.4–6.4 s per iteration (~6,900 SPS); torch peak 15.5 GB (first update), 2.3 GB
  afterwards; image buffer 0.16 GB; NAV18 unchanged (`final_checks.json`). GPUs 0–2 were running NAV22–24 meanwhile.
* **Resume** (copy `..._smoke_resumecopy`, last checkpoint removed, `--resume <copy>`): resumed at iteration 3, model
  and optimizer (64 Adam steps) restored bitwise, episode counters continue, NAV18 unchanged.

**Reproducibility note (1 Hz).** The 1 Hz validation gave one of two discrete results: identical to TMP03 in 3 of 5
runs; in 2 of 5 runs one common alternative (90 returns, 22–23 lengths, 6 outcomes, 14 frame counts differ; 2216
accepted scans, mean nav return 47.676 vs 2205 / 46.848). TMP03's own unchanged evaluator, re-run 4 times
(`validation/reproducibility/`), reproduced the stored result 3 times and produced **the same alternative** once
(`compare_tmp03_reruns.txt`). Both pipelines therefore yield the same two results: the simulator's run-to-run
variation already documented for TMP01 / TMP02 at 2 Hz, not a TMP04 difference.

## Frame-cost calibration (`frame_cost_calibration/`, TMP03 recordings, no simulation)

Convention = TemporalSensing's: charged = `episode_frame_count` − 1 (reset scan free; checked on the recordings:
frame counts = accepted scans = accepted scan times, first scan at t = 0, nav return = detail return, max 108 frames).

All 180 episodes, mean penalized return (navigation return − c × charged):

| c | 0.2 Hz | 0.5 Hz | 1 Hz | 2 Hz | 4 Hz | best |
|---|---|---|---|---|---|---|
| 0.0 | 6.29 | 13.46 | 46.85 | **51.88** | 51.83 | 2 Hz |
| 0.1 | 6.22 | 13.13 | 45.72 | **49.53** | 47.14 | 2 Hz |
| 0.15 | 6.19 | 12.96 | 45.16 | **48.35** | 44.79 | 2 Hz |
| 0.2 | 6.15 | 12.80 | 44.60 | **47.17** | 42.44 | 2 Hz |
| 0.3 | 6.08 | 12.47 | 43.47 | **44.82** | 37.75 | 2 Hz |
| 0.4 | 6.01 | 12.14 | 42.35 | **42.46** | 33.06 | 2 Hz |

Charged frames per episode: 0.7 / 3.3 / 11.2 / 23.5 / 46.9; success 0.43 / 0.52 / 0.92 / 0.98 / 0.98.
Crossovers (paired bootstrap 95 %): 2 vs 4 Hz −0.002 [−0.06, 0.05] (equal navigation: 2 Hz better at any cost);
1 vs 4 Hz 0.14 [0.07, 0.22]; 1 vs 2 Hz 0.41 [0.20, 0.63]; 0.5 vs 2 Hz 1.90.

Best fixed rate per group at the sweep costs 0 / 0.1 / 0.15 / 0.2 / 0.3 / 0.4:

* intra (A→A, B→B): 1 Hz at 0, then **0.5 Hz** (0.5 vs 1 Hz crossover 0.009; free space needs almost no scans);
* inter (A→B, B→A): **2 Hz** up to 0.2, **1 Hz** at 0.3 / 0.4 (1 vs 2 Hz crossover 0.27 [0.07, 0.51]);
* pole_start (P→A, P→B): **2 Hz** at every sweep cost (1 vs 2 Hz crossover 0.84 [0.35, 1.35]).

**Frame costs: [0.0, 0.1, 0.15, 0.2, 0.3, 0.4]** (TMP02's grid, kept as decided). Over this range the best fixed rate
differs between free-space (0.5 Hz) and pole episodes (2 Hz) — the regime where an adaptive policy can beat every
fixed rate; the grid brackets the inter-episode 1 / 2 Hz crossover (0.27) and ends at the pooled one (0.41); at 0.4 the
4 Hz cost (18.8 per episode) is still well below the navigation return (51.8), so no member is pushed to stop sensing.

## Estimated cost of the sweep (not launched)

~38 s per iteration measured alone on one GPU (TMP02: smoke ~41 + 11 s, real runs 43–48 s when several ran together):
763 iterations ≈ **8.0 h per member, ~8–10 h** with six members in parallel on six GPUs. GPU memory: torch peak
~15.6 GB in the first update, ~2.3 GB afterwards (TMP02: 38.8 GB; the 10 × 15 image is 31 × smaller), plus the Isaac
Sim process context; one member per GPU fits easily on the 48 GB cards.
