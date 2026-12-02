# DIAG01_perception_reliance

**Status:** done (2026-12-01)

**Question:** Do the sectioned-corridor navigation policies avoid the poles by perceiving them, or by localizing themselves
and following a route memorized for the single training layout (zigzag base, displacement pool dx ±10 cm / dy ±2 cm)?

**Policies (fixed at the start):** NAV18 dense 15×10, seed 42, `model_1999.pt` (final); NAV24 sparse 2×10, seed 42,
`model_800.pt` (latest saved checkpoint at the start; training in progress, 2000 iterations planned). Paths in
`policies.sh`.

**Separate from the project:** new files only, in this folder. Training environment, controllers, configurations and the
stored evaluations are unchanged; GPUs 3, 4, 5, 7 (NAV22–24 training on GPUs 0–2 untouched).

## Conditions

All conditions use the 180 sec3p_c180 episodes (30 per category A→A, B→B, A→B, B→A, P→A, P→B), env seed 42 (LiDAR noise
keys), deterministic policy, timeout 60 s. Groups: intra (A→A, B→B), crossing (A→B, B→A), pole start (P→A, P→B).

| Condition | Episodes | Policy input |
|---|---|---|
| reference | sec3p_c180 as stored | normal |
| nolidar_const1 | reference | LiDAR image = 1.0 on every cell, every step |
| nolidar_mean | reference | LiDAR image = per-cell mean of the policy's own LiDAR observations over all control steps of its reference run (`results/<policy>/reference/lidar_mean.npz`) |
| mirrored | each reference episode reflected about the corridor axis (poles, start, goal y → −y, yaw → −yaw) | normal |
| wide_lateral | each reference episode with the same start, goal, heading and per-pole dx; lateral displacement per pole redrawn from U(−8, 8) cm (4× the training bound) until feasible | normal |

**LiDAR constant.** The LiDAR observation is normalized range r / range_max with range_max = 12 m, clipped to [0, 1].
1.0 = every ray at maximum range: "no return within 12 m" (also the value the env gives image cells without a ray).
The input is out of distribution: the floor rows always return a short range in training. The mean-image condition is
the in-distribution control (a plausible scan, constant in time, carrying no information about the episode).
Navigation features (goal distance, goal bearing sin / cos, previous action, linear and angular velocity) unchanged.
The env, its LiDAR, rewards, terminations and recordings are unchanged (recordings hold the true scans).

**Mirrored.** The zigzag mirror variant (never drawn in NAV18+ training). Corridor, robot and LiDAR (columns at
symmetric angles) are symmetric about y = 0, so a mirrored episode is the exact reflection of its reference episode: a
policy that perceives the poles faces an equivalent problem; start / goal stay in the training distribution.

## Feasibility (`conditions.py`, `feasibility.csv`, `feasibility_summary.json`)

Every episode checked with a disc robot R = footprint 0.177 + safety margin 0.05 = 0.227 m (the env's safety violation):
`st_nav.scenes.sectioned.validate` valid (no overlap, poles inside their section, region clearances, path between the
region centres), the episode's own start and goal connected in configuration space (1 cm grid), bottleneck margin
≥ 3 cm (route with ≥ 3 cm beyond the safety margin, the training bank's floor), zigzag structure (x order, alternation),
pole-section starts with footprint clearance ≥ 7 cm (training start constraint).

| Set | Feasible | Bottleneck margin min / median | Straight traversal | Blocked passage physically open | Reference planner route violates the margin |
|---|---|---|---|---|---|
| reference | 180 / 180 | 5.0 / 7.1 cm | 0 | 0 | – |
| mirrored | 180 / 180 | 5.0 / 7.1 cm | 3 (validator grid asymmetry; geometry is the exact reflection) | 0 | 112 (crossing 60, pole start 52) |
| wide_lateral | 180 / 180 (1.07 draws per episode, max 5) | 3.5 / 7.5 cm | 79 | 82 | 66 (crossing 45, pole start 21) |

Lateral displacement beyond about ±2–7 cm per pole cannot keep the training layout's design rules (straight traversal
closed, blocked passages closed, deviation within ±25 % of nominal; `tools/zigzag_randomization_study.py sweep`), so the
wide_lateral set keeps only feasibility and structure: some of its layouts open a straight line or a second passage.

## Results (`analysis/`)

| Policy | Condition | Overall | Intra | Crossing | Pole start | Failures (env outcome: nearest obstacle at termination) |
|---|---|---|---|---|---|---|
| NAV18 dense | reference | 176 / 180 | 60 / 60 | 60 / 60 | 56 / 60 | safety: pole 4 |
| NAV18 dense | LiDAR = 1.0 | 0 / 180 | 0 / 60 | 0 / 60 | 0 / 60 | safety: wall 148, pole 32 |
| NAV18 dense | LiDAR = mean | 81 / 180 | 59 / 60 | 0 / 60 | 22 / 60 | safety: pole 90, wall 9 |
| NAV18 dense | mirrored | 98 / 180 | 60 / 60 | 10 / 60 | 28 / 60 | safety: pole 81, wall 1 |
| NAV18 dense | wide lateral | 161 / 180 | 60 / 60 | 50 / 60 | 51 / 60 | safety: pole 19 |
| NAV24 sparse 2×10 | reference | 172 / 180 | 60 / 60 | 60 / 60 | 52 / 60 | safety: pole 8 |
| NAV24 sparse 2×10 | LiDAR = 1.0 | 83 / 180 | 59 / 60 | 0 / 60 | 24 / 60 | safety: pole 95, wall 2 |
| NAV24 sparse 2×10 | LiDAR = mean | 80 / 180 | 59 / 60 | 3 / 60 | 18 / 60 | safety: pole 69, wall 31 |
| NAV24 sparse 2×10 | mirrored | 82 / 180 | 60 / 60 | 1 / 60 | 21 / 60 | safety: pole 97, wall 1 |
| NAV24 sparse 2×10 | wide lateral | 157 / 180 | 60 / 60 | 47 / 60 | 50 / 60 | safety: pole 23 |

No physical collision or timeout in any condition. Paired exact McNemar tests against the reference
(`analysis/paired_tests.csv`): every crossing and pole-start drop p ≤ 2e-3 except wide-lateral pole start (p 0.13,
0.73); intra unchanged everywhere except NAV18 with LiDAR = 1.0.

**Replay conflicts** (this policy's own reference trajectory checked against the perturbed poles; "violates" = would
come closer than the 5 cm margin). Success of the perturbed run, episodes with a successful reference:

| Policy | Mirrored: replay violates / safe | Wide lateral: replay violates / safe |
|---|---|---|
| NAV18 dense | 31 / 109, 67 / 67 | 6 / 18, 154 / 158 |
| NAV24 sparse | 15 / 105, 67 / 67 | 5 / 18, 149 / 154 |

**Mirror equivariance** (pole-section part of the mirrored run vs the reflected and the unreflected reference
trajectory, median mean lateral deviation; episodes closer to the reflected one):

| Policy | Crossing | Pole start |
|---|---|---|
| NAV18 dense | reflected 0.48 m, unreflected 0.24 m; 10 / 60 closer to reflected | reflected 0.04 m, unreflected 0.57 m; 55 / 60 |
| NAV24 sparse | reflected 0.38 m, unreflected 0.22 m; 10 / 58 | reflected 0.07 m, unreflected 0.56 m; 56 / 60 |

Figures: `analysis/trajectories_inter.png`, `analysis/trajectories_pole_start.png` (every episode of the group, every
condition), `analysis/representative_episodes.png` (episodes 60 A→B, 90 B→A, 150 P→B, both policies, every condition).

## Validation

* Reference NAV18 run vs its stored `Navigation/eval_3d/.../sec3p_c180` evaluation: 179 / 180 episodes identical,
  episode 118 same outcome and length (0.5 mm clearance difference: simulator run-to-run variation).
* Placement checks every run: start error ≤ 3 µm, pole error ≤ 0.3 µm vs the episode definition.
* mirrored.json was written before conditions.py finished and is byte-identical to its output.

## Interpretation

1. **Crossing the poles requires the LiDAR** for both policies (crossing 0–3 / 60 without it, in-distribution mean
   image included); intra-region episodes, which never enter the pole section, do not (59–60 / 60). LiDAR = 1.0 makes
   the dense policy fail everywhere (wall crashes): an out-of-distribution effect, not a statement about the poles.
2. **Neither policy has learned layout-general pole avoidance.** On the mirrored zigzag, an equivalent problem for a
   perceiving policy, crossing success falls to 10 / 60 (dense) and 1 / 60 (sparse), and the trajectories through the
   pole section follow the *unreflected* training route (50 / 60 and 48 / 58 episodes closer to it), into the mirrored
   poles. Dense resolution does not change this: the limit is the training distribution (one layout), not the sensor.
3. **The LiDAR is used mostly to localize along the memorized route**, with local corrections: under ±8 cm lateral
   jitter both policies succeed where a replay of their reference route stays safe (154 / 158, 149 / 154) and fail
   in most episodes where it does not (6 / 18, 5 / 18). The few successes on conflicting layouts show limited
   reactive adjustment, similar for dense and sparse.
4. **Pole-section starts** behave differently: their mirrored trajectories follow the reflected reference (55–56 / 60),
   i.e. the local escape from a pole-section start reacts to the poles, but success still halves (56 → 28, 52 → 21).
5. Dense vs sparse is not distinguishable in any condition at this checkpoint: the 2-column sensor suffices because the
   task as trained does not demand pole perception for crossing.
