# STS02_chase-ob1ob2_adaptive-nav05

**Status:** implemented and validated (2026-11-26); not trained (frame-cost values to be decided after the TMP02
results and the STS01 review)

**Question:** Can a recurrent sensing policy choose the rate (0.2-4 Hz) of each of the three horizontal sections of the
3D range image (left / center / right) for the frozen NAV05 navigation policy, to save full-scan equivalents (FSE) while
keeping its navigation performance?

**Hypothesis:** STS01 showed that no constant spatial split beats uniform sensing at equal FSE, and that a fast center
with slow sides (e.g. 1/4/1 Hz) is harmful. Any gain over TMP02 must therefore come from state-dependent allocation
(slowing sections only when and where nothing changes), and the policy must learn to avoid harmful asynchronous
combinations.

**Code independence** (2026-11-26 reorganization): the spatiotemporal sensing wrapper, gate, agent, update, tables,
trainer and evaluation scripts are written from the temporal ones as templates but import nothing from them
(`AdaptiveSensing/{scripts,training,evaluation}/spatiotemporal/`); shared with TMP only: the simulation, NAV05
loading (`AdaptiveSensing/common/nav_policy.py`), `Navigation/` recorder and `tools/`. The temporal code is imported
only by the equivalence tests. Behaviour after the reorganization is bitwise that of the version validated below
(see "Reorganization check").

## Setup

| | |
|---|---|
| Created | 2026-11-26 |
| Git commit at creation | `c624260` (plus uncommitted STS02 work) |
| Config | [AdaptiveSensing/configs/spatiotemporal/STS02_chase-ob1ob2_adaptive-nav05.yaml](../../../configs/spatiotemporal/STS02_chase-ob1ob2_adaptive-nav05.yaml) |
| Trainer | `AdaptiveSensing/scripts/spatiotemporal/train_spatiotemporal_ppo.py` |
| Evaluation | `AdaptiveSensing/scripts/spatiotemporal/evaluate_adaptive.py` (protocol `ref_chase_c10`, as TMP01 / TMP02 / STS01) |
| Runs | `AdaptiveSensing/runs/spatiotemporal/STS02_chase-ob1ob2_adaptive-nav05/` |
| Navigation policy (frozen) | NAV05 `model_1499.pt` (as TMP01 / TMP02 / STS01) |
| Differs from previous experiment | TMP02 with one rate per section (STS01 gate) instead of one rate for the whole scan |
| Reference equivalent | ST05 / ST07 in `~/adaptive_sensor_policy` (branch `spatiotemporal`) |
| Plan | [docs/spatiotemporal_sensing_plan.md](../../../../docs/spatiotemporal_sensing_plan.md) |

**Env, NAV05, scale, PPO hyperparameters: exactly TMP02's** (1024 envs x 256 steps, 8 minibatches of 128 envs,
4 epochs, chunk 128, 763 iterations = 200,015,872 steps, lr 3e-4, gamma 0.99, lambda 0.98, clip 0.2, clipped value
loss, ent 0.05, vf 0.5, grad 0.5, seed 1, checkpoint every 50 iterations, env fast path `all`). The env's native
LiDAR (4 Hz) and the 5 Hz control are unchanged.

**Sections** (`AdaptiveSensing/evaluation/spatiotemporal/sections.py`, from the env's ray table): columns 0-45 /
46-92 / 93-138 = 1,564 / 1,598 / 1,564 rays of 4,726; w = 0.33094 / 0.33813 / 0.33094.

**Sensing timing** (`AdaptiveSensing/training/spatiotemporal/spatiotemporal_sensing.py`): TMP02's mechanism, once per section, on
the STS01 gate (`evaluation/spatiotemporal/scan_gate.py`). At control instant t_k the policy sees the held composite image and the nine
ratios built BEFORE the scan of t_k is gated, and selects (a_L, a_C, a_R). Each section s then gates the native scan
of t_k with its own deadline: if it accepts it, only its columns of the held image are replaced, its deadline advances
on its lattice, and set_target_fps(fps[a_s]) re-anchors the deadline when the rate changes; otherwise a_s is
discarded. NAV05 receives the composite image and the current navigation features. Reset: every section accepts the
reset scan, 4 Hz, acquisitions 1, age 0, not charged. Terminal tick and reset attribution as TMP02.

**Observation:** held composite image (1, 34, 139) + x_k = [phi_L, phi_C, phi_R, alpha_L, alpha_C, alpha_R,
beta_L, beta_C, beta_R] (variable-major): phi_s = f_s / 4 Hz (rate in force), alpha_s = clip(c_s / 25, 0, 1)
(control ticks since the section's last acquisition / (5 Hz / 0.2 Hz)), beta_s = clip(n_s / 500, 0, 1) (acquisitions
incl. the reset scan / budget). Normalization: sum_s w_s beta_s = FSE / 500 exactly (the clip never binds: at most
281 per 70 s). With identical actions every section's (phi, alpha, beta) equals TMP02's three ratios.

**Reward:** r_k = NAV05 env reward - frame_cost * sum_s w_s m_{k,s} - budget_penalty * [first tick with FSE > 500].
All three sections once cost exactly frame_cost (integer rays: 4,726 / 4,726), so frame-cost values are directly
comparable with TMP02. Budget penalty 15, inactive at budget 500 (as TMP02). `frame_cost` is set per run
(`agent.frame_cost`); the sweep in the config is TMP02's and **provisional**.

**Sensing policy** (`training/spatiotemporal/sensing_agent.py`, `SectionSensingAgent`): a complete CNN-LSTM
actor-critic with TMP02's layers and initialization (NAV05-architecture CNN -> 128, random init) with 128 + 9 = 137 trunk inputs and an actor head of 3 x 5 = 15 logits read as three independent
categoricals; single scalar critic. 476,432 parameters (TMP02 475,398; +384 trunk, +650 actor). Initial entropy
ln 5 per section.

**Update** (`training/spatiotemporal/recurrent_ppo.py`; reference `masked_policy_terms`): m_{t,s} = 1 iff section s accepted the
scan of tick t, stored at the action's own tick (T, N, 3). Joint log-ratio over applied sections
rho_t = sum_s m_{t,s} (log pi_s^new - log pi_s^old), one clipped ratio per tick (joint clipping), advantages
normalized over ticks with >= 1 applied decision, entropy averaged over applied decisions, KL / clipfrac over applied
ticks; value loss and GAE over every tick. An unapplied component gets exactly zero policy and entropy gradient. Chunked
gradient accumulation as TMP02 (minibatch-level denominators, one optimizer step per minibatch).

**Logging** (TMP02 tags, extended per section where the quantity is per section):
`charts/episode_frame_count` = mean FSE per episode (reset scan incl.), `charts/mean_frame_consumption` = charged FSE,
`charts/mean_applied_fps_<s>`, `charts/mean_obs_age_s_<s>`, `losses/entropy_<s>` (per applied decision),
`rollout/causal_tick_fraction` (ticks with >= 1 applied decision), `rollout/applied_decisions_per_tick`,
`rollout/section_applied_frac_<s>`, `rollout/{applied,selected}_action_frac_<s>_<f>Hz`; all other TMP02 tags
unchanged (`charts/mean_applied_fps`, `charts/mean_obs_age_s` and the unsectioned action fractions are replaced by the
per-section ones). Checkpoints carry `sections` (layout, rays, weights) and `obs_layout` (the nine names).

**Evaluation tables** (`scripts/spatiotemporal/evaluate_adaptive.py`, `evaluation/spatiotemporal/metrics.py`): `episodes.csv` = the 24 reference columns of
`AdaptiveSensing/evaluation/temporal/metrics.py` (policy_type `adaptive`; `mean_fps` = sum_s w_s mean rate in force of s;
`episode_frame_count` = FSE) + two ordered section tuples (left, center, right): `section_mean_fps`,
`section_frame_count`. Everything else (applied decisions per rate and section, ages, native scans) is in
`summary.json`. Per-episode recordings only with `--record`.

## Commands

```bash
# train one sweep member (GPU <g>); resume: the same command + --resume auto
bin/isaacrun -g <g> -- python AdaptiveSensing/scripts/spatiotemporal/train_spatiotemporal_ppo.py --headless \
    --config AdaptiveSensing/configs/spatiotemporal/STS02_chase-ob1ob2_adaptive-nav05.yaml --sweep_index <i> \
    [--set agent.frame_cost=<v>]
# evaluate a checkpoint on ref_chase_c10
bin/isaacrun -g <g> -- python AdaptiveSensing/scripts/spatiotemporal/evaluate_adaptive.py --headless \
    --checkpoint <run>/checkpoints/model_00763.pt [--record]
# validation
bin/isaacrun -g 6 -- python tests/sim/sts02_validation.py --headless --uniform <hz>     # = TMP01
bin/isaacrun -g 6 -- python tests/sim/sts02_validation.py --headless --random [--budget 6 --tag budget6]
bin/isaacrun -g 6 -- python AdaptiveSensing/scripts/spatiotemporal/evaluate_adaptive.py --headless \
    --checkpoint <any STS02 checkpoint> --force_sections 4 1 0.2 --frame_cost 0 --fast_path none --out_dir <dir>
python tests/sim/sts02_vs_sts01.py <dir>                                                 # = STS01
```

Resume a member after an interruption: the training command + `--resume auto` (newest run folder of the member) or
`--resume <run folder | checkpoint>`.

## Validation (2026-11-26; `validation/`)

* **Unit tests** (CPU; whole suite 106 passed, 1 skipped):
  * `tests/unit/test_spatiotemporal_sensing.py` (9), on the TMP02 FakeEnv (an independent copy) widened to a 2 x 7 image with unequal
    sections 2 / 3 / 2:
    * identical actions in all sections equal `TemporalSensing` bitwise over 900 ticks and several episodes per env
      (rewards, masks, every section's ratios = TMP02's ratios, NAV05 inputs, episode counters, budget penalty);
    * random independent actions: every section follows the literal real-robot rule with re-anchoring;
    * every column of the observation and of NAV05's input is its section's last accepted scan of the same episode;
    * nine ratios, sum_s w_s beta_s = FSE / budget, per-tick FSE and reward, episode FSE / acquisitions / return /
      cost, reset observation (1, 1, 1, 0, 0, 0, 1/500 x 3), terminal tick;
    * flipping every unapplied action component changes nothing (images, ratios, rewards, masks, NAV05 inputs);
    * budget penalty once per episode, in FSE;
    * constant actions with fixed reset rates run lock-step with the STS01 evaluation's gate (masks, composite,
      deadlines, counters) for 4/1/0.2, 0.2/2/0.5, 1/4/2 Hz.
  * `tests/unit/test_spatiotemporal_agent_ppo.py` (13):
    * agent with S = 1 = TMP02 `SensingAgent` (parameters, log-probs, entropy, value); shapes; initial entropy ln 5;
      argmax per section;
    * replay reproduces the rollout log-probs (KL 0, clipfrac 0);
    * chunked update (chunks 1, 3, 4, none) = the literal reference minibatch with the verbatim reference
      `masked_policy_terms` (policy / value loss, entropy, both KLs, clipfrac, every parameter gradient; clipping
      exercised);
    * S = 1 update = TMP02 `minibatch_update`;
    * the logit gradient is exactly 0 for every unapplied component, including those of ticks where another section
      acquired, and non-zero for every applied one;
    * a never-applied section's actor rows have zero gradient and stay bitwise unchanged after 3 Adam steps;
    * joint ratio = product of the applied sections' ratios;
    * an all-unapplied minibatch gives exactly 0 policy terms and finite gradients.
  * Six injected faults are each caught: cost per scan instead of per FSE, age reset by another section, rate applied
    when another section acquires, unmasked joint ratio, entropy over all components of an applied tick, advantage
    statistics over all ticks.
* **Simulator, real env + NAV05** (`tests/sim/sts02_validation.py`, 100 envs, `ref_chase_c10` start poses):
  * `--uniform 4 / 2 / 1 / 0.5 / 0.2`: every first episode equals the TMP01 recording (outcome, steps, return,
    frames = FSE, native scans, mean / max observation age of every section; sections never out of sync). 2 Hz against
    the common TMP01 re-run `reproducibility/fixed2Hz_reruns/rerun1_gpu1`, as STS01. Success 76 / 76 / 66 / 14 / 1 %.
  * `--random`: 1,200 ticks x 100 envs = 120,000 ticks, 3,374 episodes, 29,444 ticks with a partial acquisition.
    0 violations of the per-section rule (accept, re-anchor, discard), nine ratios, FSE from the ratios, rewards, FSE,
    acquisitions, returns, reset observations, native intervals (20 / 40 ticks only) and composite image (each
    section's columns = the native scan of its last acquisition). `--budget 6`: 906 budget penalties, 0 violations.
  * NAV05 parameters unchanged in every run.
* **Equivalence with STS01** (`validation/forced_vs_sts01/`, `tests/sim/sts02_vs_sts01.py`): the evaluation script with
  `--force_sections` (training wrapper, constant actions) equals the stored STS01 evaluation in every reference column
  and in the per-section acquisitions, for all 100 episodes, at 4/1/0.2, 0.2/2/0.5 and 1/4/2 Hz.
* **Trainer** (GPU 6): smoke run (64 envs, 2 iterations); resume from `model_00001.pt` (model restored bitwise, 32
  optimizer steps restored, episode counters continue, TensorBoard purge); checkpoint contents; NAV05 unchanged.
  Policy-mode evaluation of the 3-iteration benchmark checkpoint with `--record` (`validation/policy_bench_model3/`;
  recordings deleted after the check, tables kept): adaptive_return = sum of the sensing rewards (max diff 5e-4, from
  the 3-decimal nav return), FSE = sum_s w_s n_s (max diff 9e-16).

## Reorganization check (2026-11-26; `validation/reorganization_2026-11-26/`)

After the code was split into independent temporal / spatiotemporal implementations (no cross-imports; AST audit of
every AdaptiveSensing module and script):
* **CPU, bitwise vs the pre-reorganization code** (`regress_old_new.py`, run against a snapshot of the old package):
  agent initialization (3 seeds) and outputs, update losses / diagnostics / gradients and 2 Adam steps, GAE, the
  sensing wrapper over 900 FakeEnv ticks (random actions; fixed 4/1/0.2 Hz), the tables -- all identical; the same for
  the temporal agent, update and wrapper. Unit suite: 106 passed, 1 skipped.
* **Simulator** (new code): `--random` 120,000 ticks with 0 violations and the same counts as before (3,374 episodes,
  29,444 partial-acquisition ticks); `--uniform 1` = TMP01; `--force_sections 4 1 0.2` = STS01 (every column);
  policy-mode evaluation of the benchmark checkpoint `model_00003` = the earlier evaluation (every column).
* **Training**: the smoke run (64 envs, 2 iterations) with the new code reproduces the pre-reorganization run's
  rollouts exactly (episodes, returns, success, FSE, masks), while the update losses differ at ~1e-7 relative and the
  weights by ~1e-3 after 32 Adam steps. The OLD code re-run differs from its own earlier run by the same amount: GPU
  floating-point non-determinism of the update (pre-existing; not from the reorganization). Resume of the earlier
  smoke checkpoint with the new code: model restored bitwise. All STS02 checkpoints load.

## Performance (2026-11-26)

1024 envs x 256 steps, chunk 128, 3 iterations, run side by side with the unchanged TMP02 trainer on the other GPU
(GPUs 6 / 7, nothing else on the node; TMP02 output in a scratch folder):

| | rollout (s / iteration) | update (s / iteration) | SPS after 3 iterations | peak GPU memory (allocated) |
|---|---|---|---|---|
| STS02 | 38.0 / 37.6 / 37.5 | 10.2 / 6.8 / 6.4 | 5,750 | 38.8 GB (iteration 1), 15.7 GB after; rollout 6.5 GB |
| TMP02 | 34.7 / 34.4 / 34.0 | 9.9 / 6.7 / 6.7 | 6,203 | 38.8 GB (iteration 1), 15.7 GB after; rollout 6.4 GB |

Same memory, same update time; rollout about 10 % slower. The randomly initialized STS02 policy also ended 40 % more
episodes per iteration (7,486 vs 5,047, more resets); the two causes were not separated. Estimated duration for 200 M
steps: 763 iterations x ~45 s = ~9.5-10 h per run (TMP02's six production runs, side by side on six GPUs, held 5,950-
6,360 SPS = ~9.1 h; rollout time changes as the policy learns longer episodes).

## Differences from the reference and from TMP02

* From the reference (ST05 / ST07): CNN encoder on the 34 x 139 range image instead of a 40-beam 2D scan; three
  column sections instead of four 90-degree sectors; per-section acquisition ratios (9 variables) instead of one global
  FSE ratio; TMP02 timing (the action of t_k gates the native scan of t_k) instead of `_advance_with_native_scans`;
  ray-exact weights instead of beams / 40; GPU vectorized Isaac Lab env with the NAV05 reward; chunked gradient
  accumulation (= the reference minibatch, tested). Loss, masks, clipping, advantage and entropy normalization are the
  reference's.
* From TMP02: aux 3 -> 9, actor 5 -> 15 logits, (T, N, 3) actions / log-probs / masks, reference masked loss (identical
  to TMP02 for S = 1), sensing cost and budget in FSE, per-section logs, evaluation tuples. Trainer, storage,
  checkpoints, resumption and hyperparameters unchanged.

## Next steps

Decide the frame costs (with the TMP02 results), then train the sweep members and evaluate the final checkpoints on
`ref_chase_c10`.

## Aggregation convention and Pareto front (2026-12-02)

Summary tables (`ref_chase_c10/summary.csv`, `summary.json["summary"]`) regenerated from the stored `episodes.csv` (not
modified) by `AdaptiveSensing/scripts/regenerate_summaries.py`: every navigation and sensing performance metric
(mean_fps, frame count / FSE, returns, n_steps, final goal distance, distance travelled, section tuples) is now a mean /
population std over the SUCCESSFUL episodes only; success rate, n_episodes and outcome counts stay over all episodes.
Previously only mean_fps and the frame count were over successes. Previous tables: `ref_chase_c10/legacy_v2/summary.csv`
and `<evaluation>/legacy_v2/summary.json`. The run-level diagnostic blocks of `summary.json` (e.g. `sensing`,
`min_clearance_m_mean_min`) are unchanged and remain over all episodes.
Pareto front (maximize success rate over all episodes, minimize mean FSE over successful episodes):
`pareto_optimal.csv` in this folder, from `AdaptiveSensing/scripts/pareto_front.py --preset STS02`. Adaptive points: final checkpoints (model_00763).
