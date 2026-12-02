"""DIAG01 episode sets (Kit-free): the sec3p_c180 protocol episodes and two paired layout perturbations, with a
geometric feasibility check of every episode. No simulator, no change to the environment or the protocol.

    reference      sec3p_c180 as stored (zigzag base, displacement pool dx +-10 cm / dy +-2 cm, protocol seed 7000)
    mirrored       every reference episode reflected about the corridor axis (y -> -y: poles, start, goal; yaw -> -yaw).
                   The pole layout is the zigzag "mirror" variant (never drawn in NAV18+ training); start / goal stay in
                   the training distribution (regions symmetric about y = 0). Geometry is the exact reflection of the
                   reference episode (corridor, robot and LiDAR are symmetric), so the episode pair is equivalent for
                   a policy that perceives the poles.
    wide_lateral   every reference episode with the same start, goal, heading and per-pole dx, and the lateral pole
                   displacement redrawn from U(-D, D) per pole (D = --dy, default 0.08 m, i.e. 4x the training bound),
                   per episode with np.random.default_rng([seed, episode]); redrawn until the episode is feasible.

Feasibility (every episode of every set; disc robot R = footprint 0.177 + safety margin 0.05 m, as the env's safety
violation): st_nav.scenes.sectioned.validate valid (no overlap / pole inside its section / region clearances / path
between the region centres), the episode's own start and goal connected in configuration space (cspace.CGrid at R),
bottleneck margin >= 0.03 m (the bank's floor: a route with >= 3 cm beyond the safety margin), zigzag structure
(x order, alternation y1 > y2 < y3 > y4, y1 > 0 > y4), pole-section starts with footprint clearance >= 0.07 m
(training start constraint). Recorded, not required: straight traversal / lateral bypass / blocked passage opening.
Reference-route conflict: the shortest safe path of the reference episode (cspace, R) checked against the
perturbed poles: a perfect replay of the reference route violates the safety margin when its clearance < R.

    bin/isaacrun -g <gpu> -- python Navigation/diagnostics/DIAG01_perception_reliance/conditions.py [--dy 0.08]
Output: Navigation/diagnostics/DIAG01_perception_reliance/episodes/<set>.json, feasibility.csv, feasibility_summary.json
"""
import argparse
import csv
import os as _os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))

from Navigation.evaluation.sectioned_protocol import PROTOCOLS, SEC3P_LAYOUT, protocol_episodes  # noqa: E402
from st_nav.scenes.sectioned import cspace as CS  # noqa: E402
from st_nav.scenes.sectioned.config import LayoutCfg  # noqa: E402
from st_nav.scenes.sectioned.geometry import build_geometry, enumerate_keys, pole_section_center  # noqa: E402
from st_nav.scenes.sectioned.templates import variants  # noqa: E402
from st_nav.scenes.sectioned.validate import _extent, _obstacles, validate  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dy", type=float, default=0.08, help="wide_lateral: lateral displacement half-width per pole (m)")
p.add_argument("--seed", type=int, default=20261201)
p.add_argument("--max_draws", type=int, default=500)
p.add_argument("--bottleneck_floor", type=float, default=0.03)
p.add_argument("--workers", type=int, default=96)
args = p.parse_args()

L = LayoutCfg(**SEC3P_LAYOUT)
KEY = enumerate_keys(L)[0]
CX = pole_section_center(L, KEY.order)
NOM = np.asarray(variants("zigzag")["base"], float)
R = L.effective_radius
START_MIN_CLEAR = L.start_min_clearance
OUT = os.path.join(HERE, "episodes")
os.makedirs(OUT, exist_ok=True)


def structure_ok(q):                                       # section-centred (4, 2)
    return bool(np.all(np.diff(q[:, 0]) > 0) and q[0, 1] > q[1, 1] < q[2, 1] > q[3, 1] and q[0, 1] > 0 > q[3, 1])


def geom(poles_corr):
    return build_geometry(KEY, L, np.asarray(poles_corr, float) - [CX, 0.0])


def route(g, a, b):
    grid = CS.CGrid(_obstacles(g), R, _extent(L), L.grid_resolution)
    if not grid.connected(a, b):
        return grid, None
    path, _ = grid.shortest_path(a, b, 0.01)
    return grid, path


def check(e, ref_path=None):
    """Feasibility record of one episode; ref_path: reference route to test against these poles."""
    g = geom(e["poles"])
    rec = validate(g)
    q = np.asarray(e["poles"], float) - [CX, 0.0]
    if e.get("variant") == "mirror":                       # structure / blocked passages in base-variant coordinates
        q = q * [1.0, -1.0]
    m = rec.get("metrics", {})
    obs = _obstacles(g)
    s, gl = np.asarray(e["start"][:2]), np.asarray(e["goal"])
    start_fp_clear = float(obs.clearance(s[None])[0]) - L.footprint_radius
    goal_clear = float(obs.clearance(gl[None])[0])
    _, path = route(g, s, gl)
    gaps = {"P1_left": L.width / 2 - q[0, 1] - L.pole_radius, "P4_right": L.width / 2 + q[3, 1] - L.pole_radius}
    out = {"valid": rec["valid"], "reasons": ";".join(rec["reasons"]), "connected": path is not None,
           "bottleneck_margin": m.get("bottleneck_margin"), "structure_ok": structure_ok(q),
           "start_footprint_clearance": round(start_fp_clear, 4), "goal_clearance": round(goal_clear, 4),
           "straight_traversal": (m.get("criteria") or {}).get("no_straight_traversal") is False,
           "lateral_bypass": (m.get("criteria") or {}).get("no_lateral_bypass") is False,
           "blocked_passage_open": max(gaps.values()) > 2 * L.footprint_radius,
           "route_length": None if path is None else round(float(np.hypot(*np.diff(path, axis=0).T).sum()), 4)}
    need_start = START_MIN_CLEAR if e["group"] == "pole_start" else R - L.footprint_radius
    out["feasible"] = bool(out["valid"] and out["connected"] and (out["bottleneck_margin"] or -1) >= args.bottleneck_floor
                           and out["structure_ok"] and start_fp_clear >= need_start and goal_clear >= R)
    if ref_path is not None:
        pts = CS.resample(ref_path, 0.01)
        c = float(obs.clearance(pts).min())
        out["ref_route_clearance_m"] = round(c, 4)
        out["ref_route_conflict"] = c < R
    return out, path


def wide_draw(e):
    """wide_lateral episode for reference episode e (deterministic per episode: rng([seed, index]))."""
    q = np.asarray(e["poles"], float) - [CX, 0.0]
    dx = q[:, 0] - NOM[:, 0]
    rng = np.random.default_rng([args.seed, e["index"]])
    for k in range(1, args.max_draws + 1):
        dy = rng.uniform(-args.dy, args.dy, 4)
        pp = NOM + np.stack([dx, dy], 1) + [CX, 0.0]
        cand = {**e, "poles": tuple((round(float(x), 6), round(float(y), 6)) for x, y in pp), "perturbation": f"dy+-{args.dy:g}",
                "dy_draws": k, "dy": [round(float(v), 5) for v in dy]}
        if check(cand)[0]["feasible"]:
            return cand
    raise SystemExit(f"episode {e['index']}: no feasible lateral draw in {args.max_draws}")


def check_pair(task):
    name, e, r0 = task
    ref_path = None if name == "reference" else route(geom(r0["poles"]), np.asarray(r0["start"][:2]), np.asarray(r0["goal"]))[1]
    return check(e, ref_path)[0]


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    ref = protocol_episodes(L, "sec3p_c180")
    sets = {"reference": ref}
    sets["mirrored"] = [{**e, "start": (e["start"][0], -e["start"][1], -e["start"][2]), "goal": (e["goal"][0], -e["goal"][1]),
                         "poles": tuple((x, -y) for x, y in e["poles"]), "variant": "mirror", "perturbation": "mirror"}
                        for e in ref]
    with ProcessPoolExecutor(args.workers) as ex:
        wide = list(ex.map(wide_draw, ref))
        sets["wide_lateral"] = wide
        draws = [w["dy_draws"] for w in wide]
        checks = {name: list(ex.map(check_pair, [(name, e, r0) for e, r0 in zip(eps, ref)])) for name, eps in sets.items()}

rows, summ = [], {}
for name, eps in (sets.items() if __name__ == "__main__" else ()):
    json.dump({"set": name, "protocol": "sec3p_c180", "protocol_settings": {k: v for k, v in PROTOCOLS["sec3p_c180"].items() if k != "layout"},
               "layout_id": KEY.id, "pole_section_center_x": CX, "dy_half_width": args.dy if name == "wide_lateral" else None,
               "episodes": eps}, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
    recs = []
    for e, r in zip(eps, checks[name]):
        recs.append(r)
        rows.append({"set": name, "episode": e["index"], "category": e["category"], "group": e["group"], **r})
    f = lambda k: int(sum(bool(r.get(k)) for r in recs))  # noqa: E731
    bm = [r["bottleneck_margin"] for r in recs if r["bottleneck_margin"] is not None]
    summ[name] = {"episodes": len(recs), "feasible": f("feasible"), "valid": f("valid"), "connected": f("connected"),
                  "structure_ok": f("structure_ok"), "bottleneck_margin_min_median": [min(bm), float(np.median(bm))],
                  "straight_traversal": f("straight_traversal"), "lateral_bypass": f("lateral_bypass"),
                  "blocked_passage_open": f("blocked_passage_open"),
                  "ref_route_conflict": f("ref_route_conflict") if name != "reference" else None,
                  "ref_route_conflict_by_group": {gname: int(sum(bool(r.get("ref_route_conflict")) for r, e in zip(recs, eps) if e["group"] == gname))
                                                  for gname in ("intra", "inter", "pole_start")} if name != "reference" else None}
if __name__ == "__main__":
    summ["wide_lateral"]["dy_draws_mean_max"] = [float(np.mean(draws)), int(max(draws))]
    summ["robot_radius_R_m"] = R
    with open(os.path.join(HERE, "feasibility.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) + [k for k in ("ref_route_clearance_m", "ref_route_conflict") if k not in rows[0]])
        w.writeheader()
        w.writerows(rows)
    json.dump(summ, open(os.path.join(HERE, "feasibility_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
