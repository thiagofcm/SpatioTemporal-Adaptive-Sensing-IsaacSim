# varsec_v1: variable-section pole-layout banks

Built by `tools/build_varsec_layout_banks.py` (2026-12-01) from the 206,507 layouts saved by
`Navigation/diagnostics/DES03_variable_pole_section` (no new layouts generated, no additional geometric filter).

| | Layouts |
|---|---|
| Saved in DES03 | 206,507 |
| Failed re-validation at the stored 1e-5 m precision | 13 |
| Near-duplicates (symmetric Chamfer < 5 cm, same section length and pole count) | 455 |
| `train.npz` / `val.npz` / `test.npz` (80 / 10 / 10 per configuration) | 164,830 / 20,603 / 20,606 |

24 configurations: section length 1.5–4.0 m, 3–12 poles (pole radius 0.04 m, |y| ≤ 0.41 m), section centred at
x = 3.5 m. Per layout: `uid`, `config`, `L`, `x0`, `x1`, `n_poles`, `poles` (12 × 2, NaN beyond `n_poles`),
`blocking_depth`, `passage_clearance`, `pstart_frac`, `p_fallback` (safe pole-section start, footprint clearance
≥ 0.196 m), `p_fallback_clearance`. `manifest.json`: geometry signature, constraints, region rules, seeds, file
checksums (verified by the env loader). `report.json`: per-configuration counts, blocking depths, clearances,
category checks, split separation.

## Use

Env mode `layout.pole_layout_mode: varsec_bank` (`st_nav.scenes.sectioned`): per episode a configuration uniformly
(1/24), then a layout uniformly within it; regions A = [0.4, x0 − 0.4], B = [x1 + 0.4, 6.6], P = [x0, x1]
(|y| ≤ 0.45 m); 12 pole bodies, unused ones parked below the floor. Configs: `NAV25_*` (dense, from NAV18) and
`NAV26_*` (sparse, from NAV19). Protocols: `varsec_val_c240` (validation split, checkpoint selection),
`varsec_test_c480` (test split, final evaluation); the template protocols (`sec3p_c180`, incl. A→A / B→B) are
unchanged.

## Validation (2026-12-01)

* `tests/sim/varsec_validation.py` (NAV25 and NAV26 envs, 1,024 envs × 20 forced resets = 20,480 episodes each):
  PASS — pole bodies at the bank coordinates (error 0, bank 2.4e-7 m), parked bodies at −2h, pole counts and
  section bounds = bank; start footprint clearance ≥ 0.0701 m; starts / goals in their regions; pole-section goals
  ≥ 1.0015 m; 400 start-goal pairs connected at R = 0.227 m; 3.07 M LiDAR hits all on floor / walls / active poles
  (none on parked poles; 20–21 % on poles); category shares 0.352 / 0.349 / 0.145 / 0.154; all 24 configurations,
  shares 0.040–0.044; draws reproducible (discrete draws bit-identical CPU / GPU, coordinates within 1e-5 m, as the
  template mode); fallback starts 0, unresolved 0. Results: `validation/`.
* `tests/unit/test_varsec_bank.py`: fallback starts of all three splits safe (≥ 0.07 m, inside P, goals ≥ 1 m);
  forced fallback path (required clearance 0.19 m) used and safe; sampling shares; NAV18 layout digest unchanged.
* Backward compatibility: template-mode draws of 20,000 seeds (CPU and GPU), protocol episodes and layout digests
  byte-identical before / after; NAV18 `sec3p_c180` re-run identical to the stored evaluation (180 / 180 rows,
  trajectories); existing sectioned unit tests pass (43).
* Throughput (4,096 envs, iterations 2–8): NAV18 24.2 k steps/s vs NAV25 19.2 k (−20 %); NAV19 25.8 k vs
  NAV26 23.0 k (−11 %).
