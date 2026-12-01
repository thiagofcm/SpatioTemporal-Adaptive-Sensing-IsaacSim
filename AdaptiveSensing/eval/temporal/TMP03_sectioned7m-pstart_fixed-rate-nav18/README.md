# TMP03_sectioned7m-pstart_fixed-rate-nav18

**Status:** done

**Question:** How does the frozen NAV18 dense navigation policy (7.0 m sectioned corridor) degrade when its whole 15 × 10
LiDAR observation is refreshed at a lower fixed rate (4, 2, 1, 0.5, 0.2 Hz) than the native 4 Hz sensor? Does the
degradation differ between free-space navigation and navigation in the pole section?

**Hypothesis:** Free-space episodes tolerate low rates; crossing the pole section (and starting inside it) needs a
fresh observation and degrades first.

## Setup

| | |
|---|---|
| Created | 2026-12-01 |
| Config | none: command-line `--fixed <hz>`; scenario and policy from the NAV18 training run |
| Navigation policy (frozen) | `Navigation/runs_3d/NAV18_sectioned7m-pstart_lidar3d-dense15x10_cnn/2026-12-01_00-56-49_ppo_cnn_dense_n4096_s42/model_1999.pt` (dense 15 × 10, seed 42, iteration 1999) |
| Evaluations | `AdaptiveSensing/eval/temporal/TMP03_sectioned7m-pstart_fixed-rate-nav18/sec3p_c180/<run>_model_1999_fixed<hz>Hz/` |
| Evaluator | `AdaptiveSensing/scripts/temporal/evaluate_fixed_rate_sectioned.py` |
| Differs from previous experiment | NAV18's own `sec3p_c180` evaluation, with TMP01's scan gate between the environment and the policy |
| Reference experiment | TMP01_chase-ob1ob2_fixed-rate-nav05 (same gate, rates and table schema; NAV05, S-corridor with moving obstacles) |

**Protocol:** `sec3p_c180` (`Navigation/evaluation/sectioned_protocol.py`), unchanged.
- 180 episodes: 30 each of A→A, B→B, A→B, B→A, P→A and P→B. P→A and P→B start inside the pole section.
- Displaced poles from the pool; protocol seed 7000; environment seed 42; 60 s limit; deterministic actions.
- The episodes are identical at every rate (verified per episode: category, pool entry, start, goal).

**Sensing**
- **Environment unchanged:** the native LiDAR runs at 4 Hz (`lidar3d.period_s = 0.25`). Scans are taken at the 5 Hz
  control instants and held in between, so native intervals are 0.2 or 0.4 s. The policy runs at 5 Hz.
- **The gate:** TMP01's real-robot gate (`AdaptiveSensing/evaluation/temporal/scan_gate.py`, unchanged) acts on the
  whole 15 × 10 range image. There is no section-wise gating.
  - The reset scan is always accepted.
  - Afterwards, a new native scan is accepted when its time has reached the next sample time, which then advances by
    whole periods.
- **Policy input:** `{"policy": the env's current navigation features, "lidar": last accepted scan}`.
- **No extra scans and no change to the control rate.**

The evaluator builds the environment, protocol episodes and policy exactly as `Navigation/scripts/dense/evaluate_dense.py`
does. The gate loop, its checks and the sensing diagnostics are TMP01's (`evaluate_fixed_rate.py`).

**Outputs per rate:**
- `episode_NNNN/` recordings. `steps.csv` `scan_fresh` and `lidar.npz` are the ACCEPTED scans (the policy's input);
  `metadata.json` `scan_gate` holds the episode's sensing diagnostics, including the accepted scan times.
- `episodes.csv` in TMP01's reference schema (`AdaptiveSensing/evaluation/temporal/metrics.py`). Collision types are
  wall, pole or obstacle; `pole` was added for this corridor.
- `episodes_detail.csv`: per episode, the category, group, pool entry, outcome, distance, duration and clearance, plus
  the sensing data (accepted scans and points, measured rate, interval mean/std/min/max, observation age).
- `summary.json` and `run_config.json`.

**Protocol folder:** `summary.csv` (reference schema) and `summary_sectioned.csv` (one row per rate, with every metric
below).

**Definitions**
- Counts include the reset scan; rates and intervals exclude it.
- Measured rate = (accepted scans − 1) / duration, pooled over episodes.
- The terminal state is never observed, so episodes that end between two accepted scans make the measured rate lower
  than requested (strongly at 0.5 and 0.2 Hz, as in TMP01).
- Points per episode = accepted scans × 150 rays.
- Groups: intra (A→A, B→B, free space), inter (A→B, B→A, crossing the poles), pole start (P→A, P→B).

## Commands

```bash
bin/isaacrun -g <gpu> -- python AdaptiveSensing/scripts/temporal/evaluate_fixed_rate_sectioned.py --headless --fixed 4   # also 2, 1, 0.5, 0.2
```

Console output of the five runs: `console/evaluate_fixed_rate_<hz>Hz.log`.

## Evaluations

### Navigation

Success rates; outcome rates are over all 180 episodes. Distance and duration are given for all episodes / successful
episodes only.

| Rate | Overall | A→A | B→B | A→B | B→A | P→A | P→B | Intra | Inter | Pole start | Collision (physical) | Safety violation | Timeout | Distance (m) | Duration (s) | Min. clearance, mean (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 Hz | **0.978** | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.90 | 1.00 | 1.00 | 0.93 | 0 | 2.2% | 0 | 2.57 / 2.63 | 12.0 / 12.3 | 0.165 |
| 2 Hz | **0.978** | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.90 | 1.00 | 1.00 | 0.93 | 0 | 2.2% | 0 | 2.60 / 2.65 | 12.2 / 12.4 | 0.164 |
| 1 Hz | **0.917** | 1.00 | 1.00 | 0.93 | 0.93 | 0.83 | 0.80 | 1.00 | 0.93 | 0.82 | 0 | 8.3% | 0 | 2.50 / 2.63 | 11.8 / 12.4 | 0.157 |
| 0.5 Hz | **0.522** | 1.00 | 1.00 | 0.13 | 0.23 | 0.43 | 0.33 | 1.00 | 0.18 | 0.38 | 0 | 47.8% | 0 | 1.57 / 1.63 | 7.7 / 7.8 | 0.130 |
| 0.2 Hz | **0.433** | 1.00 | 0.90 | 0.03 | 0.03 | 0.33 | 0.30 | 0.95 | 0.03 | 0.32 | 0 | 56.7% | 0 | 1.34 / 1.24 | 6.5 / 5.9 | 0.125 |

### Sensing

| Rate | Accepted scans per episode | LiDAR points per episode | Measured rate (pooled) | Accepted interval, mean ± std | Interval values | Observation age, mean / max |
|---|---|---|---|---|---|---|
| 4 Hz | 47.9 ± 29.5 | 7,188 | 3.90 Hz | 0.251 ± 0.087 s | 0.2 / 0.4 s | 0.04 / 0.2 s |
| 2 Hz | 24.5 ± 14.8 | 3,682 | 1.93 Hz | 0.502 ± 0.100 s | 0.4 / 0.6 s | 0.16 / 0.4 s |
| 1 Hz | 12.3 ± 7.6 | 1,838 | 0.95 Hz | 1.000 ± 0 s | 1.0 s | 0.39 / 0.8 s |
| 0.5 Hz | 4.3 ± 2.7 | 644 | 0.43 Hz | 2.000 ± 0 s | 2.0 s | 0.87 / 1.8 s |
| 0.2 Hz | 1.7 ± 0.8 | 255 | 0.11 Hz | 5.000 ± 0 s | 5.0 s | 2.12 / 4.8 s |

### Paired comparison with 4 Hz

Exact McNemar test on per-episode success; same 180 episodes.

| Rate | All: lost / gained (p) | Intra | Inter | Pole start |
|---|---|---|---|---|
| 2 Hz | 1 / 1 (1.0) | 0 / 0 | 0 / 0 | 1 / 1 (1.0) |
| 1 Hz | 11 / 0 (0.001) | 0 / 0 | 4 / 0 (0.12) | 7 / 0 (0.016) |
| 0.5 Hz | 82 / 0 (4e-25) | 0 / 0 | 49 / 0 (4e-15) | 33 / 0 (2e-10) |
| 0.2 Hz | 98 / 0 (6e-30) | 3 / 0 (0.25) | 58 / 0 (7e-18) | 37 / 0 (2e-11) |

### What the failures hit

Nearest surface at the safety violation:

| Rate | Pole | Wall |
|---|---|---|
| 4 Hz | 4 | 0 |
| 2 Hz | 3 | 1 |
| 1 Hz | 12 | 3 |
| 0.5 Hz | 43 | 43 |
| 0.2 Hz | 40 | 62 |

At 0.2 Hz, the 3 free-space failures (B→B) hit walls.

### Successful episodes per group

Mean duration, path and accepted scans:

| Rate | Intra | Inter | Pole start |
|---|---|---|---|
| 4 Hz | 4.7 s, 0.98 m, 18.8 scans | 21.0 s, 4.55 m, 83.6 scans | 11.1 s, 2.34 m, 44.1 scans |
| 2 Hz | 4.7 s, 0.98 m, 9.7 scans | 21.0 s, 4.56 m, 42.2 scans | 11.5 s, 2.40 m, 23.1 scans |
| 1 Hz | 4.8 s, 0.98 m, 5.2 scans | 21.3 s, 4.59 m, 21.7 scans | 11.5 s, 2.41 m, 12.0 scans |
| 0.5 Hz | 4.8 s, 0.99 m, 2.9 scans | 22.2 s, 4.67 m, 11.5 scans | 8.9 s, 1.86 m, 4.9 scans |
| 0.2 Hz | 4.7 s, 0.98 m, 1.3 scans | 20.2 s, 4.33 m, 4.5 scans | 8.1 s, 1.68 m, 2.1 scans |

## Validation

- **Policy:** the NAV18 seed-42 checkpoint was loaded exactly: every actor tensor equals the file's, and the file's
  sha256 and iteration (1999) are recorded in `run_config.json`. The policy stayed frozen (inference mode; actor
  parameters hashed before and after every run, identical). The LiDAR observation is (1, 10, 15), as in training.
- **4 Hz reproduces NAV18's own evaluation bit for bit:** `Navigation/eval_3d/NAV18_…/sec3p_c180/…_s42_model_1999/`.
  Compared per episode:
  - all 18 shared columns of the 180 episodes;
  - every `trajectory.csv`, `steps.csv` (actions, rewards, scan flags) and `lidar.npz`.

  At 4 Hz every native scan is accepted (8,626 / 8,626), and the gated LiDAR equals the native one at every step.
- **Every rate:**
  - native intervals only 0.2 or 0.4 s (native timing unchanged);
  - no scan accepted without a new native scan;
  - the held scan unchanged between acceptances;
  - navigation features equal to the env's current observation at every step;
  - accepted intervals always whole multiples of the native grid: 0.2 / 0.4 s at 4 Hz, 0.4 / 0.6 s at 2 Hz (the gate's
    lattice schedule, as in TMP01), exactly 1, 2 and 5 s at 1, 0.5 and 0.2 Hz.
  - At 4 Hz, 6,283 accepted intervals are shorter than the 0.25 s period: native scans on the 5 Hz grid are 0.2 s
    apart. This is the reference behaviour, not a violation.
- **Protocol placement:** starts and displaced poles placed as specified, to within 3 µm / 0.3 µm.
- **Unit tests:** `tests/unit/test_scan_gate.py`, `test_eval_metrics.py` and the section-gate tests pass. The pole
  collision type in `metrics.py` only applies to recordings with static poles, so TMP01 and TMP02 tables are unchanged.
- **Not repeated:** TMP01's run-to-run check. TMP01 observed one 2 Hz variation across six re-runs.

## Results

- **2 Hz is free:** identical success to 4 Hz (one episode lost and one gained, both pole starts), with half the scans
  (24.5 vs 47.9 per episode).
- **1 Hz** loses 11 of 176 successes (p = 0.001). The losses are in the pole section only: 4 crossings and 7 pole
  starts. Free space stays at 100%.
- **0.5 Hz and below** collapse in the pole section:

  | Rate | Crossings | Pole starts | Free space |
  |---|---|---|---|
  | 0.5 Hz | 18% | 38% | 100% (2.9 scans per episode) |
  | 0.2 Hz | 3% | 32% | 95% |

  - In free space, 0.5 Hz needs only 2.9 scans per episode. At 0.2 Hz the robot reaches the goal on essentially its
    reset scan (1.3 scans), losing 3 of 60 episodes against walls.
- **Every failure is a safety violation.** There are no timeouts: the policy keeps driving at full speed, and successful
  durations and paths are unchanged at every rate. It does not compensate for stale information by slowing down. At low
  rates it hits walls as often as poles, consistent with drifting blind between scans.
- **Comparison with TMP01** (NAV05, S-corridor with moving obstacles): the same knee between 1 and 0.5 Hz.

## Conclusion and next step

Sensing needs are strongly location-dependent:
- free-space navigation in A and B tolerates 0.5 Hz (and nearly 0.2 Hz);
- crossing the pole section needs at least 1 Hz, and 2 Hz to match 4 Hz.

This motivates a temporal adaptive sensing policy that raises the whole-FoV rate in and around the pole section and
lowers it in free space. Using 2 Hz everywhere already halves the scans with no loss. Next: design of the temporal
adaptive sensing experiment, with no training yet.
