# Sectioned corridor 7.0 m: environment specification

Environment redesign so that the dense and sparse policies can learn different trajectories without having to cross
the pole section in every episode. This file records what is decided, what is implemented, and what is still open.

Scene `sectioned_corridor`, task `STNav-TB4-SectionedCorridor-Lidar3D-v0`. Layout code (Kit-free):
`source/st_nav/st_nav/scenes/sectioned/`. Environment config: `source/st_nav/st_nav/tasks/nav2d/sectioned_corridor_lidar3d_cfg.py`.

Corridor frame: x runs along the corridor from the inner face of the start-end wall (x = 0) to the inner face of the
opposite end wall (x = 7.0). y = 0 on the centre line, +y to the left when facing +x.

| Item | Status |
|---|---|
| 1. Corridor geometry | implemented (environment default) |
| 2. Pole layout and displacement pool | implemented (environment default) |
| 3. Start and goal regions | implemented (environment default) |
| 4. Episode categories and probabilities | implemented (environment default, configurable) |
| 5. Goal sampling, minimum robot-to-goal distance | implemented |
| 6. Initial robot orientation | implemented |
| 7. Evaluation protocol `sec3_c120` (stratified by category) | implemented |

## 1. Corridor geometry (implemented)

| | Length (x) | Width (y), inside | Height |
|---|---|---|---|
| Empty A | 2.4 m (x = 0.0 to 2.4) | 1.5 m | 0.6 m |
| Poles | 2.2 m (x = 2.4 to 4.6) | 1.5 m | 0.6 m |
| Empty B | 2.4 m (x = 4.6 to 7.0) | 1.5 m | 0.6 m |
| Whole corridor, inside | 7.0 m | 1.5 m | 0.6 m |
| Whole corridor, outside (walls 0.15 m thick) | 7.3 m | 1.8 m | 0.6 m |

Config: `section_lengths = (2.4, 2.2, 2.4)` (`ENV_SECTION_LENGTHS`). In simulation each environment occupies an 8 m cell.

The old 4-section 6.0 m corridor (start 0.8 | 2.2 | 2.2 | goal 0.8 m) is still available. The NAV06 to NAV13 configs
select it explicitly, so they are unchanged.

## 2. Pole layout (implemented)

- **Layout:** the zigzag base variant only, with probability 1. Diagonal, triangle and the mirrored zigzag are not
  sampled in this corridor (`env_layout_defaults`).
- **Poles:** 4 poles, 0.08 m diameter, 0.6 m high.
- **Nominal positions** (corridor frame):

  | Pole | x (m) | y (m) |
  |---|---|---|
  | P1 | 2.675 | +0.39 |
  | P2 | 3.225 | −0.10 |
  | P3 | 3.775 | +0.10 |
  | P4 | 4.325 | −0.39 |

- **Displacement per episode:** uniform over the 1,079 validated entries of
  `Navigation/layouts/zigzag_jitter/zigzag_dx10_dy2.json`, which displace each pole by up to ±10 cm along the corridor
  and ±2 cm across it.
  - The pool was generated and validated in the 6.0 m corridor.
  - It is accepted here by a local pole-section check: same section length, width, walls, robot and pole radius, and
    at least 0.3 m of empty corridor on each side.
  - It was re-verified in this corridor: 1,079 of 1,079 entries pass
    (`Navigation/layouts/sectioned_v3/zigzag_jitter_verification.json`).
- **Other environment settings changed for this corridor:**
  - `goal_distance_norm` 7.0 (the longest start-to-goal distance is 6.23 m);
  - `episode_length_s` 60.

## 3. Start and goal regions (implemented)

Robots and goals use the same two regions.

| Region | x (m) | y (m) | Size | Area |
|---|---|---|---|---|
| A (in empty A) | [0.4, 2.0] | [−0.45, 0.45] | 1.6 × 0.9 m | 1.44 m² |
| B (in empty B) | [5.0, 6.6] | [−0.45, 0.45] | 1.6 × 0.9 m | 1.44 m² |

Margins, measured from the robot centre, and the resulting clearances:
- **Robot:** footprint radius 0.177 m; 0.227 m including the 5 cm safety margin.
- **End walls:** 0.4 m from the robot centre, so 0.223 m of footprint clearance.
- **Pole section boundaries:** 0.4 m from the robot centre.
- **Side walls:** 0.3 m from the robot centre, so 0.123 m of footprint clearance. This is the smallest clearance, and
  it is still above the 0.05 m safety margin.
- **Nearest pole:** in the worst case over all 1,079 displacements, 0.358 m of footprint clearance.

Figures, to scale:
- `Navigation/layouts/sectioned_v3/start_regions.png`: regions and margins;
- `Navigation/layouts/sectioned_v3/episode_sampling.png`: sampled episodes per category (`tools/plot_episode_sampling.py`).

## 4. Episode categories (implemented, configurable)

| Category | Start region | Goal region | Probability | Task |
|---|---|---|---|---|
| A→A | A | A | 0.25 | free space |
| B→B | B | B | 0.25 | free space |
| A→B | A | B | 0.25 | pole crossing |
| B→A | B | A | 0.25 | pole crossing (reverse direction) |

The default gives 50% free-space and 50% pole-crossing episodes. Override per experiment in the YAML (probabilities
must sum to 1), e.g. `layout.episode_categories: [[A, A, 0.5], [A, B, 0.5]]`, or `layout.start_regions`. The
defaults are in `st_nav/scenes/sectioned/config.py` (`ENV3_*`).

## 5. Per-episode sampling (implemented)

At every reset, the sampler (`st_nav/scenes/sectioned/geometry.py`, `sample_region_episodes`) draws:

1. **Category**, from the probabilities above.
2. **Start**, uniformly within the start region. Exception for same-region categories (A→A, B→B): starts are uniform
   over the part of the region that admits a goal at least 1.0 m away.
3. **Goal:**
   - cross-region: uniform within the goal region;
   - same region: uniform over the region minus the 1.0 m disc around the start.
4. **Heading:** θ = atan2(y_goal − y_start, x_goal − x_start) + Δθ, with Δθ ~ U(−10°, +10°).
5. **Pole displacement:** an independent uniform draw from the 1,079-entry pool.

Every draw is a pure function of the episode seed. Each draw has its own random counter, so the layout and
displacement draws are independent of the category draws.

**Minimum distance, feasibility.** For a start in a central patch of each region, the farthest point of the region is
less than 1.0 m away (0.92 m from the centre). From those starts no valid goal exists, and "resample the goal until
valid" would never terminate. The patch is a diamond-like area of about 0.2 × 0.33 m, 0.040 m² (2.8% of the region).
Decided on 2026-11-30:
- keep 1.0 m;
- same-region starts are drawn outside this patch (by rejection over 16 candidates; the chance that all 16 fall in the
  patch is about 1e-25 per episode);
- the goal is sampled exactly, with no retry loop: a lateral bin is chosen with probability proportional to its valid
  length, y is uniform within the bin, and x is uniform over the valid intervals at that y.

As a consequence, no reset can get stuck. Over 200,000 sampled episodes:
- same-region start-to-goal distance 1.00 to 1.76 m (mean 1.15);
- cross-region distance 3.00 to 6.23 m (mean 4.6);
- heading within ±10° of the goal direction.

The goal distribution matches brute-force rejection sampling (`tests/unit/test_episode_categories.py`).

## 6. Evaluation protocol `sec3_c120` (implemented)

- **Episodes:** 120 = 30 per category, in the order A→A, B→B, A→B, B→A.
- **Draws:** each episode is drawn by the training sampler with its category fixed and the protocol seed 5000.
- **Poles and timeout:** nominal pole positions, 60 s.
- **Outputs:** the evaluation scripts report success per category (`success_by_category`). The 6.0 m protocol
  `sec_c120` is unchanged: it reproduces the recorded NAV06 episodes exactly.

## 6.0 m corridor and earlier experiments

The NAV06 to NAV13 configs set the 4-section corridor explicitly. Its sampling is unchanged:
- start at x = 0.4 m, goal 0.4 m from the far end, lateral positions uniform in ±0.3 m, heading 0° ± 10°;
- 12 layout configurations;
- evaluation protocol `sec_c120`.

## Notes

- **Provenance.** The environment config leaves the corridor-dependent settings as `None` ("corridor default"), so a
  run's `params/env.yaml` shows them as null. The training scripts therefore also write `params/layout.json`, the
  layout as resolved by the environment: regions, categories, layout sampling and digest.
- **Time limit.** The 60 s limit is sized for a full A-to-B crossing. Free-space episodes are at most 1.76 m long.

## 8. Initial-state curriculum: starts inside the pole section (implemented, NAV18 to NAV21)

The goal is to let the agent discover the lane change in the pocket where NAV14 and NAV16 got stuck. The agent starts
in many positions and headings around it, instead of always arriving with similar states. This is opt-in per
experiment; the environment default and NAV14 to NAV17 are unchanged.

- **Region P:** x ∈ [2.4, 4.6] m, |y| ≤ 0.45 m. It is a start region only, never a goal region.
- **Start clearance:** starts need a footprint clearance of at least 0.07 m (`layout.start_min_clearance`) to the
  episode's displaced poles and to the walls. That is the safety margin plus 2 cm.
  - About 58% of the region qualifies, roughly 1.15 m² for every pool entry.
  - Every valid start has a collision-free path (5 cm margin) to both A and B, for all 1,079 displacements (checked
    offline).
  - Sampling takes the first valid one of 32 candidates per episode.
- **Categories** (start region, goal region, probability, heading noise):

  | Category | Probability | Heading noise |
  |---|---|---|
  | A→A | 0.15 | ±10° |
  | B→B | 0.15 | ±10° |
  | A→B | 0.25 | ±10° |
  | B→A | 0.25 | ±10° |
  | P→A | 0.10 | ±30° |
  | P→B | 0.10 | ±30° |

- **Goals:** uniform in A or B and at least 1.0 m from the start. They are sampled exactly where the 1.0 m disc
  reaches into the goal region, and uniformly elsewhere. For A↔B episodes the draws are bit-identical to NAV14 to
  NAV17.
- **Training metrics:** `Episode_Category/pole_start_*` and `P_to_A_goal`, `P_to_B_goal`.
- **Evaluation:** `sec3_c120` covers only the categories whose start region is also a goal region. These are the same
  4 × 30 episodes as for NAV14 to NAV17, verified against the recorded NAV14 evaluation.
- **Figure:** `Navigation/layouts/sectioned_v3/episode_sampling_pstart.png`
  (`tools/plot_episode_sampling.py --config <NAV18 config>`). The plan figure is
  `Navigation/layouts/sectioned_v3/pole_starts_proposal.png`.

## 9. Evaluation protocol `sec3p_c180` (implemented, default for the 7.0 m corridor)

Defined in `Navigation/evaluation/sectioned_protocol.py` (`SEC3P_LAYOUT`, `PROTOCOLS["sec3p_c180"]`).

- **Episodes:** 180, in the order A→A, B→B, A→B, B→A, P→A, P→B, 30 each.
- **Constraints:** the same as NAV18 training:
  - zigzag base, with each episode's pole displacement drawn from the 1,079-entry pool;
  - regions A, B and P;
  - goals at least 1.0 m from the start (same-region and P starts);
  - P starts with at least 0.07 m footprint clearance to the displaced poles;
  - heading towards the goal ± 10° (± 30° for P starts).
- **Fixed and shared:** the episodes are drawn once with protocol seed 7000, which is independent of the training
  seeds (42, 43, 1000) and of `sec3_c120` (5000).
- **Independent of the evaluated model:** the protocol carries its own episode definition, so every model of the 7.0 m
  corridor sees exactly the same episodes, whatever categories it was trained on (verified for NAV14 and NAV18).
- **Poles:** each episode stores its displaced pole positions, and the environment places them. The evaluation reports
  the largest pole placement error (`checks.max_pole_placement_err_m`).
- **Timeout and policy:** 60 s; the policy acts deterministically (mean action); LiDAR noise is keyed by the
  environment seed (default 42).
- **Results:**
  - `summary.json`: `success_by_category` and `success_by_group` (intra: A→A, B→B; inter: A→B, B→A; pole_start:
    P→A, P→B);
  - `summary.csv` (one row per evaluated checkpoint): `success_<category>` and `success_<group>` columns;
  - `episodes.csv`: each episode's category, group and pool entry (`jitter_index`).
- **Other protocols:** `sec3_c120` (nominal poles, A/B categories only, 120 episodes) remains available via
  `--protocol sec3_c120`.

