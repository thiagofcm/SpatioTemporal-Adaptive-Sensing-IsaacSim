import json, os, sys
import numpy as np
sys.argv=["x","--n","1"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study as S
res = json.load(open(os.path.join(S.args.out, "candidates.json")))
rng = np.random.default_rng(5)
xs = np.arange(2.0, 5.0, 0.02)
wx = np.linspace(2.0, 5.0, 7)
curves = [np.stack([xs, np.interp(xs, wx, rng.uniform(-0.52, 0.52, 7))], 1) for _ in range(3000)]
out = {}
for k in ("B1", "B2", "zigzag", "zigzag+mirror"):
    L = np.asarray([r["pts"] for r in res if r["kind"] == k and r.get("accept_zone")])
    if len(L) > 1500: L = L[rng.choice(len(L), 1500, replace=False)]
    C = S.coverage(curves, L)
    cov, curve = S.greedy_cover(C)
    out[k] = {"best_random_route_coverage": round(float(C.mean(1).max()), 3), "routes_needed_random_library": cov}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(S.args.out, "universal_random_routes.json"), "w"), indent=1)
