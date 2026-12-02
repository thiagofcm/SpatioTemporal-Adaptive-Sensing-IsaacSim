# DES02_random_pole_layouts (preserved prototype)

Standalone geometric prototype (2026-12-01, run in the session scratchpad, copied here unchanged on 2026-12-02 so that
it is not lost): four poles placed independently and uniformly in the fixed 2.2 m pole section, constraints C1-C6,
population diversity (C7). Not used by the environment.

* `study.py`: sampler (lateral bounds B1 |y| <= 0.68 m, B2 |y| <= 0.41 m), constraints, exact straight-path test
  (C6 on the pole-zone window), population metrics; also evaluates the zigzag jitter bank and zigzag + mirror.
* `analysis.py`: C6 depth sensitivity, C3 breakdown, kinematic rollouts, observability, transfer, nearest neighbours,
  figures. `universal.py`: best route among 3000 random smooth routes.
* `out/`: `summary.json`, `analysis.json`, `universal_random_routes.json`, figures `fig1`-`fig5`;
  `candidates.json.gz` = the 203,237 candidate records (gzipped; the scripts read `out/candidates.json`, so gunzip
  first). Absolute paths in the scripts point to the original scratchpad output folder (`--out` to override).

Main results (100,000 candidates per bound): acceptance 1.8 % (B1) / 4.1 % (B2) with C6 on the pole-zone window;
best single route safe in 6.5 % of accepted layouts (zigzag bank: 100 %); 46 routes for 80 % (zigzag: 1); 17.9 % of
the existing zigzag bank has an exact collision-free straight path missed by the validator's sampled test. Follow-up:
`../DES03_variable_pole_section/`.
