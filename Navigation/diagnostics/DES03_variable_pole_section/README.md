# DES03_variable_pole_section

**Status:** exploratory study done (2026-12-02). Standalone geometry only: nothing here is used by the environment,
no environment code or configuration was changed, no training was launched.

**Question:** does a variable pole-section length L with a proportional pole count N = round(ρ L) raise the acceptance
rate and the effective diversity of independently placed pole layouts, compared with the 2.2 m / 4-pole baseline (B2),
and which ranges should a future layout bank use?

## Fixed geometry (verified in the code)

| Quantity | Value | Source |
|---|---|---|
| Corridor | 7.0 × 1.5 m, walls 0.15 m | `SEC3P_LAYOUT`, `LayoutCfg` |
| Robot footprint radius | 0.177 m (TB4 front bumper; rear 0.164 m) | `st_nav/envs/corridor_scene.py` `FOOTPRINT_RADIUS` |
| Safety margin | 0.05 m: safety violation when footprint clearance < 0.05 m | `SAFETY_MARGIN`, `corridor_env._get_dones` |
| Robot-centre clearance R | 0.227 m | footprint + margin (`LayoutCfg.effective_radius`) |
| Pole radius / inflated radius | 0.04 m / 0.267 m | `LayoutCfg.pole_radius` |
| Extra passage clearance (C3) | the narrowest point of the widest route through the section admits robot-centre clearance R + 0.03 = 0.257 m (footprint clearance 8 cm; pole-pole physical gap ≥ 0.514 m); 1 cm grid, guaranteed lower bound ≤ 1.3 cm below the exact value | `cspace.CGrid.bottleneck`, existing bank floor `TOL["bottleneck_floor"]` |
| Pole-section starts (C4) | footprint clearance ≥ 7 cm, region \|y\| ≤ 0.45 m over the section, plus (new) connected to A and B, no disconnected pocket, usable share ≥ 25 % | `start_min_clearance` |
| Lateral pole bound | \|y\| ≤ 0.41 m (B2) | this study |

## Method

* Section centred in the corridor, x ∈ [3.5 − L/2, 3.5 + L/2]; pole centres x ~ U(x0 + 0.04, x1 − 0.04), y ~ U(−0.41, 0.41),
  independent; N = ⌊ρ L + 0.5⌋.
* Grid L ∈ {1.5, 2.0, 2.5, 3.0, 3.5, 4.0} m × ρ ∈ {1.5, 2.0, 2.5, 3.0} poles/m: 24 combinations, all distinct in (L, N)
  (no duplicate pair arises on this grid), + baseline (2.2 m, 4 poles): 25 combinations, 100,000 candidates each
  (2.5 M candidates, 42 min on 200 cores; seed 20261202).
* Constraints, in order (first failure is reported): C1 placement, C2 overlap (walls cannot be reached with
  \|y\| ≤ 0.41), C6 exact straight-path test over the whole section (every entry / exit pair on a 5 mm grid, exact
  segment-to-pole distance; depths 0 / 1 / 2 cm), C3 connectivity A ↔ B and passage clearance ≥ 3 cm, C4 starts.
* Population analysis (`study.py population`): 1,200 accepted layouts per combination; reference paths (shortest safe
  path and maximum-clearance path, A side → B side), passing-side patterns, path transfer between layouts, best route
  and greedy route set cover (library: 2,000 random smooth routes in section-normalized coordinates + the layouts'
  reference paths), exit-position uncertainty, kinematic rollout (100 per combination), horizontal LiDAR ray casting
  with 15 / 5 / 4 / 3 / 2 columns over the 28° FoV (300 per combination).
* Cross-length analysis (`pooled`): route libraries in section-normalized coordinates u = (x − x0)/L and in
  centre-aligned absolute coordinates, each tested on pooled layouts of different lengths.
* Distinctness (`distinct`): nearest-neighbour symmetric Chamfer distance between pole sets at sample sizes 250–4000,
  log-log extrapolation to bank sizes.
* Reference paths are study diagnostics only; they are never observations, demonstrations or rewards.

## Results

Full table: `out/comparison_table.md` / `.csv` (all 25 combinations, every requested column). Figures in
`out/figures/`: `fig1_acceptance_heatmaps`, `fig2_rejections`, `fig3_accepted_layouts` (reference paths, inflated
poles, configuration space, start regions), `fig4_rejected_layouts`, `fig5_diversity_transfer`, `fig6_observability`,
`fig7_cover_curves`. Clearance-floor sensitivity: `out/sensitivity_floor_depth.json`.

Selected rows (acceptance at C6 depth 0 / 1 / 2 cm; detection = poles hit before closest approach):

| Config | Acceptance % | Patterns | Best route safe in | Routes for 80 % | Tracker: kept 5 cm margin / reached B (of 100) | Detection 15 / 2 col | First range 15 / 2 col |
|---|---|---|---|---|---|---|---|
| 2.2 m, 4 (baseline) | 5.2 / 3.7 / 2.5 | 14 | 6.4 % | 54 | 97 / 100 | 57 / 44 % | 1.56 / 1.14 m |
| 2.5 m, 5 (ρ 2.0) | 9.9 / 7.8 / 6.0 | 30 | 4.1 % | 109 | 91 / 100 | 60 / 48 % | 1.74 / 1.22 m |
| 3.0 m, 6 (ρ 2.0) | 14.5 / 12.3 / 10.2 | 61 | 3.6 % | 203 | 85 / 100 | 63 / 48 % | 1.93 / 1.24 m |
| 3.5 m, 7 (ρ 2.0) | 17.1 / 15.2 / 13.1 | 114 | 3.7 % | > 400 | 91 / 100 | 66 / 52 % | 2.22 / 1.28 m |
| 4.0 m, 6 (ρ 1.5) | 20.2 / 17.3 / 14.4 | 62 | 3.5 % | 196 | 95 / 100 | 72 / 60 % | 2.37 / 1.27 m |
| 3.0 m, 9 (ρ 3.0) | 6.9 / 6.3 / 5.7 | 212 | 2.1 % | > 400 | 81 / 100 | 57 / 42 % | 1.90 / 1.26 m |
| 1.5 m, 4 (ρ 2.5) | 2.6 / 1.8 / 1.2 | 14 | 6.6 % | 62 | 86 / 100 | 45 / 33 % | 1.20 / 0.94 m |

Findings:
1. **Acceptance rises with L and peaks at ρ ≈ 2.** C6 (no straight path) is the main rejection for sparse layouts;
   C2 and C3 (overlap, no passage) dominate above ρ = 2.5. ρ = 1.5 at L ≤ 2 m and ρ = 3 everywhere are poor.
   L = 1.5 m is too short (≤ 3.2 %). With ρ = 2.0 acceptance goes from 4.6 % (2.0 m) to 18 % (4.0 m), 3–4× the baseline.
2. **Diversity grows with N** (passing patterns 14 → 369; best single route 6.4 % → 1.3 %). Pooled across lengths
   (2.0–3.5 m), the best route covers 3.8 % (section-normalized) / 4.4 % (centre-aligned) and 80 % coverage is not
   reached with 400 routes. Shortest-path transfer between layouts is ≤ 0.4 %.
3. **Exit decision stays uncertain** after the entry and middle: 1.2–1.8 of ~1.7–2.0 bits.
4. **Dynamic feasibility:** a 5 Hz pure-pursuit tracker with the env's action limits and wheel saturation reaches B in
   every tested layout (2,500), but keeps the 5 cm margin in 76–97 % per combination (5th-percentile footprint
   clearance 3.5–5.2 cm); the losses grow with density. The geometry is feasible (turn in place, circular footprint);
   the narrow passages make tracking harder. A C5 gate should use a better tracker or a 4–5 cm passage floor
   (acceptance at 5 cm floor, depth 1 cm: 3.0 m / 6 poles 7.7 %, 2.5 m / 5 poles 4.9 %).
5. **Observability:** dense (15 columns) detects 10–17 points more poles than 2 columns before the closest approach
   and sees them 0.2–1.1 m earlier; both gaps grow with L (range gap 0.42 m at the baseline, 0.69 m at 3.0 m / ρ 2,
   0.94–1.1 m at 3.5–4.0 m). Horizontal-plane approximation (sensor on the path tangent).
6. **Start / goal regions limit L.** Keeping today's 0.4 m clearances (A = [0.4, x0 − 0.4], B symmetric), region A is
   1.95 / 1.6 / 1.45 / 1.2 / 0.95 / 0.7 m long for L = 1.5 / 2.2 / 2.5 / 3.0 / 3.5 / 4.0 m; with the 1.0 m minimum
   same-region distance, the share of A starts that admit a goal falls to 79 % (3.0 m), 51 % (3.5 m), 15 % (4.0 m), and
   the goal area to 8 / 2 / 1 %. Above 3.0 m the A→A and B→B categories degenerate unless their rules change.
7. **Rounding:** 1 of 1,200 re-evaluated baseline layouts flipped after rounding coordinates to 1e-5 m: a bank must be
   validated at its stored precision.

## Recommendation

* **L ~ U(2.2, 3.0) m**, section centred; lower bound = the current section, upper bound = the start / goal region limit.
* **ρ = 2.0 poles/m, N = round(2 L) ∈ {4, 5, 6}** (L < 2.25 → 4, < 2.75 → 5, else 6): the best acceptance per length,
  the smallest tracking losses among ρ ≥ 2, diversity 14–61 patterns, best route ≤ 6.4 %. Pole pool: 6 bodies.
  (Option with more diversity: ρ ~ U(2.0, 2.5) per layout, N up to 8; lower acceptance and margins.)
* **C6 depth > 1 cm** (exact test), **C3 floor 3 cm** plus a **C5 rollout gate**, or a 4–5 cm floor if the gate is
  not implemented.
* Expected acceptance in that range: ≈ 3.7 % (2.2 m) to 12.3 % (3.0 m), mean ≈ 8 %, i.e. about 1.1 CPU-s per
  accepted layout.

## Distinct layouts and bank cost

Median nearest-neighbour Chamfer distance of 4,000 accepted layouts: 9.3 cm (2.2 m / 4), 11.7 cm (2.5 m / 5),
13.8 cm (3.0 m / 6). Extrapolated pool size at which the median falls to 5 cm: 3e5 (2.2 m / 4), 7e6 (2.5 m / 5),
1e8 (3.0 m / 6); continuous L adds a further dimension. Share of a bank within 5 cm of another layout of the same
(L, N), if all its layouts had that combination: 500 k → 64 % (2.2 / 4), 5 % (2.5 / 5), 0.3 % (3.0 / 6). With
L ~ U(2.2, 3.0) only 1/16 of the bank has 4 poles, so ≤ 2–5 % of a 500 k bank is removed by 5 cm deduplication.

| Bank size | Generation + re-validation (~1.4 CPU-s / layout, +12 % dedup / split margin) | + reference paths / diagnostics (~4.4 CPU-s) |
|---|---|---|
| 10,000 | 4.4 CPU-h ≈ 1.5 min on 200 cores | 14 CPU-h ≈ 4 min |
| 50,000 | 22 CPU-h ≈ 7 min | 68 CPU-h ≈ 21 min |
| 100,000 | 44 CPU-h ≈ 13 min | 137 CPU-h ≈ 41 min |
| 500,000 | 218 CPU-h ≈ 65 min | 684 CPU-h ≈ 3.4 h |

**Balanced sampling:** draw the bank per stratum (L in 0.1 m bins; N follows L), with equal quotas; within a stratum
draw L uniformly and redraw only the pole positions until a layout is accepted. The accepted L distribution is then
uniform although acceptance triples from 2.2 to 3.0 m.

**Banks:** one master pool (recorded seed) → deduplicate (Chamfer ≥ 5 cm within equal N, |ΔL| term) → split by a coarse
spatial hash (sorted pole coordinates and L on a 10 cm grid) into train / validation / test 80 / 10 / 10 → enforce
≥ 5 cm to every training layout for validation and test → stratify validation and test by L, N, passage clearance,
C6 depth, path length and observability. Bank file: format id, geometry signature (corridor, R, pole radius, lateral
bound), generator settings (L range, ρ, rounding rule, constraint thresholds), seeds, split, per layout
(uid, L, x0, x1, N, pole coordinates padded to the pool size with an active mask), checksum. Reference paths and
metrics go to a separate sidecar file that the environment never reads.

## Revised implementation plan (not started)

| Area | Change |
|---|---|
| `LayoutCfg` / `SectionedLayoutEnvCfg` | `pole_layout_mode: template` (default) / `random_bank`; `pole_layout_bank`; `pole_pool_size` (random mode only). Omitted from `to_dict()` at defaults: digests and recordings of all existing runs unchanged. |
| Pole pool | Template mode keeps 4 bodies (scene unchanged). Random mode creates `pole_pool_size` bodies; inactive rows (r = 0) are already parked by `SectionedCorridorScene._reset_start_goal`. |
| Section bounds per env | New per-env tensors x0, x1 (and region A / B / P bounds) set at reset from the bank entry; template mode fills them with the constant values. |
| `sample_region_episodes` | Region bounds per env instead of the config constants (template mode: identical values, bit-identical draws, verified by golden tensors); same categories, probabilities, 1.0 m distance, 7 cm start clearance. |
| `geometry.py` | `load_layout_bank`; random-mode branch of `sample_episodes` (bank index on the jitter bank's crng counter). |
| New `scenes/sectioned/random_layouts.py`, `tools/random_pole_layouts.py` | Sampler and constraints (this study's `geom.py`, hardened), bank generation, dedup, split, C7 report, sidecar diagnostics. |
| `sectioned_protocol.py` | New protocol (e.g. `sec3v_c180`) from the test bank: 30 episodes per category, explicit L, N, poles, start, goal; `layout_episodes` carries the section bounds; `sec3p_c180` unchanged. |
| Recorder / evaluators | Record section bounds, N, bank uid (`recorder.py`, `evaluate_dense.py`, `evaluate_sparse*.py`, `evaluate_fixed_rate_sectioned.py`, `evaluate_adaptive_sec7m.py`). |
| Checkpoints | Observation and action spaces unchanged: NAV18-24 evaluable zero-shot; `goal_distance_norm` 7.0 still covers every start-goal distance. |
| Tests | Unit: default digests and template-mode draws bit-identical; bank format; exact straight test vs brute force; constraint fixtures; validation after rounding; split separation; balanced strata. Simulator: pole placement and parking; section bounds and starts; scripted follower on ~200 bank layouts; NAV18 `sec3p_c180` re-run identical to the stored evaluation. |

## Caveats

Horizontal-plane observability with the sensor on the path tangent; pure-pursuit tracker without the calibrated
delay / lag; route libraries are finite (random routes + reference paths), so "best route" is a lower bound on what an
optimized universal route could cover; distinctness capacities are log-log extrapolations from ≤ 4,000 samples.

## Commands

```bash
bin/isaacrun -g 7 -- bash -c "cd Navigation/diagnostics/DES03_variable_pole_section && python study.py accept --n 100000"
#   then: study.py population | pooled --routes 1000 | distinct --workers 30; python figures.py; sensitivity.py; make_table.py
```
