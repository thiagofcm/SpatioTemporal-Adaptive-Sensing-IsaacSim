"""DES03: acceptance vs passage-clearance floor (bottleneck margin) and C6 depth, from the stored survivors (no new sampling)."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
s = json.load(open(os.path.join(HERE, "out", "accept_summary.json")))
rows = {}
for c in s["combos"]:
    S = np.load(os.path.join(HERE, "out", "accept", f"{c['id']}.npz"))["survivors"]
    n = c["candidates"]
    if len(S) == 0:
        continue
    acc = S[:, 6] > 0
    rows[c["id"]] = {f"floor{int(f*100)}cm_depth{int(d*100)}cm": round(float((acc & (S[:, 2] >= f) & (S[:, 0] < -d)).sum() / n), 4)
                     for f in (0.03, 0.04, 0.05) for d in (0.0, 0.01, 0.02)}
json.dump(rows, open(os.path.join(HERE, "out", "sensitivity_floor_depth.json"), "w"), indent=1)
for k in ("L2.0_N4", "L2.2_N4", "L2.5_N5", "L2.5_N6", "L3.0_N6", "L3.0_N8", "L3.5_N7"):
    print(k, rows[k])
