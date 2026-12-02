"""DES01 design study (Kit-free, no simulator, no change to the environment or its generator): candidate pole-placement
strategies for the 7.0 m sectioned corridor's pole section, evaluated with the existing geometric validator
(st_nav.scenes.sectioned.validate) and population-level diversity measures.

Fixed: corridor 7.0 m x 1.5 m (A 2.4 | poles 2.2 | B 2.4), walls, robot footprint 0.177 m + safety margin 0.05 m
(R = 0.227), pole radius 0.04 m, start / goal regions and categories. Section-centred coordinates: x in [-1.1, 1.1],
y in [-0.75, 0.75] (= the recording frame of the 7.0 m corridor, centred at x = 3.5).

Strategies (candidates drawn, then the proposed acceptance rules below):
  T   templates: zigzag base / mirror, diagonal and triangle variants, +-10 cm x / +-2 cm y jitter (existing families)
  S   slalom: 4 single-pole rows, sorted x with >= 0.35 m spacing, y ~ U(-0.62, 0.62) per pole
  G   gates: 2-3 transverse gates (>= 0.5 m apart) of 1-2 poles; a 2-pole gate leaves a lane of physical width
      U(0.50, 0.62) m centred at U(-0.35, 0.35); 1-pole gate y ~ U(-0.62, 0.62); 4 poles in total
  F4  free scatter: 4 poles uniform in x in [-1.0, 1.0], y in [-0.62, 0.62], centre distance >= 0.25 m
  F6  free scatter with 5-6 poles (needs a larger pole pool in the env: MAX_POLES = 4 today)
  R   route-first: a smooth random reference route (lateral waypoints U(-0.35, 0.35) at 5 stations), 4 poles placed
      beside it (alternating sides, clearance R + pole radius + U(0.04, 0.15) m from the route)

Proposed acceptance (essential): validator-valid (no pole / wall overlap, poles inside the section, >= 3 cm pole-wall
fabrication gap, region clearances, path between A and B in configuration space at R), bottleneck margin >= 3 cm, pole-
section starts possible (>= 20 % of the P region (|y| <= 0.45) with footprint clearance >= 7 cm and connected to A and B).
Task relevance: poles deviate the shortest path by >= 10 cm ("accepted"); "accepted_strict" additionally requires no
straight traversal through the pole zone (the current rule). Recorded only: straight traversal (relaxed set), lateral
bypass, zigzag structure, blocked passages, deviation band, templates. Population measures on the relaxed set.

    bin/isaacrun -g <gpu> -- python Navigation/diagnostics/DES01_pole_layout_diversity/layout_study.py [--n 1500] [--workers 120]
Output: Navigation/diagnostics/DES01_pole_layout_diversity/results/
"""
import argparse
import glob
import json
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))
from Navigation.evaluation.sectioned_protocol import SEC3P_LAYOUT  # noqa: E402
from st_nav.scenes.sectioned import cspace as CS  # noqa: E402
from st_nav.scenes.sectioned.config import LayoutCfg  # noqa: E402
from st_nav.scenes.sectioned.geometry import build_geometry, enumerate_keys, pole_section_center  # noqa: E402
from st_nav.scenes.sectioned.templates import variants  # noqa: E402
from st_nav.scenes.sectioned.validate import _extent, _obstacles, validate  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=1500, help="candidates per strategy")
p.add_argument("--workers", type=int, default=120)
p.add_argument("--seed", type=int, default=20261202)
args = p.parse_args()

CFG = LayoutCfg(**SEC3P_LAYOUT)
KEY = enumerate_keys(CFG)[0]
CX = pole_section_center(CFG, KEY.order)                     # 3.5
R, PR, FOOT = CFG.effective_radius, CFG.pole_radius, CFG.footprint_radius
RHO = R + PR                                                 # 0.267: robot-centre exclusion radius of a pole
YMAX = CFG.width / 2 - PR - CFG.fabrication_min_gap          # 0.68: pole centre bound (fabrication gap)
STATIONS = (-0.8, 0.0, 0.8)                                  # section-centred x where the route's lateral position is read
OUT = os.path.join(HERE, "results")
STRATS = ("T", "S", "G", "F4", "F6", "R")
NAMES = {"T": "templates + jitter", "S": "slalom rows", "G": "gates", "F4": "free scatter, 4 poles",
         "F6": "free scatter, 5-6 poles", "R": "route-first"}


# ------------------------------------------------------------------------------------------------ samplers --
def sorted_x(rng, k, lo, hi, gap):
    for _ in range(1000):
        x = np.sort(rng.uniform(lo, hi, k))
        if k == 1 or np.diff(x).min() >= gap:
            return x
    raise RuntimeError("spacing")


TEMPLATES = [(f, v, np.asarray(pt)) for f in ("zigzag", "diagonal", "triangle") for v, pt in variants(f).items()
             if not (f == "zigzag" and v == "reverse")]          # zigzag reverse = mirror (point symmetry)


def sample(strategy, rng):
    if strategy == "T":
        f, v, pt = TEMPLATES[rng.integers(len(TEMPLATES))]
        return pt + np.stack([rng.uniform(-0.10, 0.10, len(pt)), rng.uniform(-0.02, 0.02, len(pt))], 1), f"{f}-{v}"
    if strategy == "S":
        x = sorted_x(rng, 4, -1.0, 1.0, 0.35)
        return np.stack([x, rng.uniform(-0.62, 0.62, 4)], 1), "slalom"
    if strategy == "G":
        ng = rng.choice([2, 3])
        comp = {2: [(2, 2)], 3: [(2, 1, 1), (1, 2, 1), (1, 1, 2)]}[ng]
        comp = comp[rng.integers(len(comp))]
        xs = sorted_x(rng, ng, -0.95, 0.95, 0.5)
        pts = []
        for gx, m in zip(xs, comp):
            if m == 1:
                pts.append((gx + rng.uniform(-0.05, 0.05), rng.uniform(-0.62, 0.62)))
            else:
                c, w = rng.uniform(-0.35, 0.35), rng.uniform(0.50, 0.62)
                h = w / 2 + PR
                pts += [(gx + rng.uniform(-0.05, 0.05), c - h), (gx + rng.uniform(-0.05, 0.05), c + h)]
        return np.asarray(pts), "gates-" + "".join(map(str, comp))
    if strategy in ("F4", "F6"):
        k = 4 if strategy == "F4" else int(rng.choice([5, 6]))
        for _ in range(1000):
            q = np.stack([rng.uniform(-1.0, 1.0, k), rng.uniform(-0.62, 0.62, k)], 1)
            d = np.hypot(*(q[:, None] - q[None]).transpose(2, 0, 1))
            if d[np.triu_indices(k, 1)].min() >= 0.25:
                return q[np.argsort(q[:, 0])], f"free{k}"
    if strategy == "R":
        wx = np.linspace(-1.1, 1.1, 5)
        wy = rng.uniform(-0.35, 0.35, 5)
        xs = sorted_x(rng, 4, -0.9, 0.9, 0.3)
        side = rng.choice([-1, 1]) * np.array([1, -1, 1, -1])
        yr = np.interp(xs, wx, wy)                                  # piecewise-linear route (smoothness irrelevant)
        ys = yr + side * (RHO + rng.uniform(0.04, 0.15, 4))
        return np.stack([xs, np.clip(ys, -YMAX, YMAX)], 1), "route"
    raise ValueError(strategy)


# ------------------------------------------------------------------------------------------------ evaluation --
def pstart_fraction(g):
    """Share of the P region (pole section, |y| <= 0.45) usable as a pole-section start: footprint clearance >= 7 cm and
    in the configuration-space component that joins A and B."""
    obs = _obstacles(g)
    grid = CS.CGrid(obs, R, _extent(CFG), CFG.grid_resolution)
    from scipy import ndimage
    f = grid.free()
    lab, _ = ndimage.label(f, structure=np.ones((3, 3), bool))
    la, lb = lab[grid.cell((1.2, 0.0))], lab[grid.cell((5.8, 0.0))]
    xs = np.arange(2.42, 4.58, 0.02)
    ys = np.arange(-0.45, 0.4501, 0.02)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel()], 1)
    ok = obs.clearance(P) - FOOT >= CFG.start_min_clearance
    comp = np.array([lab[grid.cell(q)] for q in P])
    return float((ok & (comp == la) & (la == lb) & (la > 0)).mean())


def route_word(path, poles):
    w = ""
    for px, py in poles[np.argsort(poles[:, 0])]:
        k = int(np.clip(np.searchsorted(path[:, 0], px), 1, len(path) - 1))
        a, b = path[k - 1], path[k]
        y = a[1] + (b[1] - a[1]) * (px - a[0]) / (b[0] - a[0]) if b[0] != a[0] else a[1]
        w += "L" if y > py else "R"
    return w


def evaluate(task):
    strategy, i = task
    rng = np.random.default_rng([args.seed, STRATS.index(strategy), i])
    pts, label = sample(strategy, rng)
    g = build_geometry(KEY, CFG, pts)
    rec = validate(g)
    out = {"strategy": strategy, "i": i, "label": label, "pts": pts.round(4).tolist(), "valid": rec["valid"],
           "reasons": rec["reasons"]}
    if not rec["valid"]:
        out["accepted"], out["fails"] = False, ["invalid:" + r for r in rec["reasons"]]
        return out
    m, cx = rec["metrics"], rec["_complexity"]
    path = np.asarray(cx["with_poles"]["path"]) - [CX, 0.0]
    ps = pstart_fraction(g)
    fails = []
    if (m["bottleneck_margin"] or -1) < 0.03:
        fails.append("bottleneck<3cm")
    if ps < 0.20:
        fails.append("pstart_area<20%")
    if not m["criteria"]["poles_require_deviation"]:
        fails.append("no_deviation")
    strict = not fails and m["criteria"]["no_straight_traversal"]
    q = CS.resample(path, 0.02)
    out.update({"accepted": not fails, "accepted_strict": bool(strict), "fails": fails,
                "straight_traversal": not m["criteria"]["no_straight_traversal"], "bottleneck_margin": m["bottleneck_margin"],
                "straight_margin": m["straight_margin"], "bypass": not m["criteria"]["no_lateral_bypass"],
                "pole_deviation": m["pole_deviation"], "tortuosity": m["tortuosity"], "pstart_fraction": round(ps, 3),
                "n_sparse_never": m["n_sparse_never"], "n_dense_never": m["n_dense_never"],
                "word": route_word(path, np.asarray(pts)),
                "station_y": [float(np.interp(s, q[:, 0], q[:, 1])) for s in STATIONS],
                "path": q[(q[:, 0] > -1.4) & (q[:, 0] < 1.4)].round(4).tolist()})
    return out


# ------------------------------------------------------------------------------------------------ population --
def entropy(xs):
    _, c = np.unique(xs, return_counts=True, axis=0)
    pr = c / c.sum()
    return float(-(pr * np.log2(pr)).sum())


def coverage(paths, layouts):
    """(P, L) bool: path p keeps clearance >= R from every pole of layout l (walls: every path is wall-safe already)."""
    out = np.zeros((len(paths), len(layouts)), bool)
    for j, poles in enumerate(layouts):
        P = np.asarray(poles)
        for i, q in enumerate(paths):
            d = np.hypot(q[:, None, 0] - P[None, :, 0], q[:, None, 1] - P[None, :, 1]).min()
            out[i, j] = d - PR >= R
    return out


def greedy_cover(C, targets=(0.5, 0.8, 0.9)):
    """Number of paths (greedy set cover over the rows of C (P, L)) needed to keep >= t of the layouts collision-free."""
    covered = np.zeros(C.shape[1], bool)
    out, k = {}, 0
    for t in sorted(targets):
        while covered.mean() < t:
            gain = (C & ~covered).sum(1)
            if gain.max() == 0:
                break
            covered |= C[int(np.argmax(gain))]
            k += 1
        out[f"paths_for_{int(100 * t)}pct"] = k if covered.mean() >= t else None
    return out


def nn_layout_distance(A, B):
    """Per layout of A: mean matched pole distance (Hungarian) to its nearest layout of B with the same pole count."""
    from scipy.optimize import linear_sum_assignment
    res = []
    for a in A:
        a = np.asarray(a)
        best = np.inf
        for b in B:
            b = np.asarray(b)
            if len(b) != len(a):
                continue
            C = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
            r, c = linear_sum_assignment(C)
            best = min(best, float(C[r, c].mean()))
        res.append(best)
    return np.asarray(res)


def memorized_routes():
    """Pole-section part of the NAV18 / NAV24 crossing trajectories recorded in DIAG01 (reference condition)."""
    out = {}
    for name, d in (("NAV18", "NAV18_model_1999"), ("NAV24", "NAV24_model_800")):
        rows = []
        base = os.path.join(ROOT, "Navigation/diagnostics/DIAG01_perception_reliance/results", d, "reference")
        import csv
        for r in csv.DictReader(open(os.path.join(base, "episodes.csv"))):
            if r["group"] != "inter" or r["success"] != "True":
                continue
            t = np.genfromtxt(os.path.join(base, f"episode_{int(r['episode']):04d}", "trajectory.csv"), delimiter=",", names=True)
            q = CS.resample(np.stack([t["x"], t["y"]], 1), 0.02)
            rows.append(q[(q[:, 0] > -1.4) & (q[:, 0] < 1.4)])
        out[name] = rows
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(OUT, exist_ok=True)
    tasks = [(s, i) for s in STRATS for i in range(args.n)]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(evaluate, tasks, chunksize=4))
    json.dump(res, open(os.path.join(OUT, "candidates.json"), "w"))
    acc = {s: [r for r in res if r["strategy"] == s and r["accepted"]] for s in STRATS}
    mem = memorized_routes()
    rng = np.random.default_rng(0)
    lib = [np.asarray(r["path"]) for s in STRATS for r in acc[s]]
    lib = [lib[k] for k in rng.choice(len(lib), min(600, len(lib)), replace=False)]
    lanes = [np.stack([np.arange(-1.4, 1.4, 0.02), np.full(140, y)], 1) for y in np.arange(-0.52, 0.5201, 0.02)]
    from collections import Counter
    summary = {}
    for s in STRATS:
        A = acc[s]
        cand = [r for r in res if r["strategy"] == s]
        fails = Counter(f for r in cand for f in r["fails"])
        fails["(strict only) straight_traversal"] = sum(r.get("straight_traversal", False) for r in A)
        L = [r["pts"] for r in A]
        Cfull = coverage(lib + [np.asarray(r["path"]) for r in A], L)
        cov_lib = Cfull.mean(1)
        cov_lanes = coverage(lanes, L).mean(1)
        cov_mem = {k: coverage(v, L).mean(1) for k, v in mem.items()}
        Y = np.array([r["station_y"] for r in A])
        b = np.digitize(Y, [-0.25, 0.0, 0.25])                         # 4 lateral bins per station
        H3 = entropy(b[:, 2])
        H3g1 = entropy(b[:, [0, 2]]) - entropy(b[:, 0])
        H3g12 = entropy(b) - entropy(b[:, :2])
        words = [r["word"] for r in A]
        idx = rng.permutation(len(A))
        nh = max(1, len(A) // 10)
        held, train = [L[k] for k in idx[:nh]], [L[k] for k in idx[nh:]]
        nn = nn_layout_distance(held, train)
        wtrain = {words[k] for k in idx[nh:]}
        summary[s] = {
            "name": NAMES[s], "candidates": len(cand), "accepted": len(A), "acceptance": round(len(A) / len(cand), 3),
            "accepted_strict": sum(r["accepted_strict"] for r in A), "straight_traversal_share": round(float(np.mean([r["straight_traversal"] for r in A])), 3),
            "rejections": dict(fails.most_common()),
            "lateral_bypass_share": round(float(np.mean([r["bypass"] for r in A])), 3),
            "bottleneck_margin_median_m": round(float(np.median([r["bottleneck_margin"] for r in A])), 3),
            "pole_deviation_median_m": round(float(np.median([r["pole_deviation"] for r in A])), 3),
            "pstart_fraction_median": round(float(np.median([r["pstart_fraction"] for r in A])), 3),
            "route_words": len(set(words)), "route_word_entropy_bits": round(entropy(words), 2),
            "top_words": Counter(words).most_common(5),
            "station_y_std_m": [round(float(v), 3) for v in Y.std(0)],
            "station_bins_H(y3)_bits": round(H3, 2), "H(y3|y1)_bits": round(H3g1, 2), "H(y3|y1,y2)_bits": round(H3g12, 2),
            "corr_y1_y3": round(float(np.corrcoef(Y[:, 0], Y[:, 2])[0, 1]), 2),
            "universal_path_max_coverage": round(float(cov_lib.max()), 3),
            "universal_path_coverage_p95": round(float(np.percentile(cov_lib, 95)), 3),
            "set_cover": greedy_cover(Cfull),
            "straight_lane_max_coverage": round(float(cov_lanes.max()), 3),
            "memorized_route_coverage_mean": {k: round(float(v.mean()), 3) for k, v in cov_mem.items()},
            "memorized_route_coverage_max": {k: round(float(v.max()), 3) for k, v in cov_mem.items()},
            "sparse_never_detected_poles_mean": round(float(np.mean([r["n_sparse_never"] for r in A])), 2),
            "heldout_nn_distance_m_median_p5": [round(float(np.median(nn)), 3), round(float(np.percentile(nn, 5)), 3)],
            "heldout_nn_below_5cm": round(float((nn < 0.05).mean()), 3),
            "heldout_words_unseen_in_train": round(float(np.mean([words[k] not in wtrain for k in idx[:nh]])), 3)}
        best = int(np.argmax(cov_lib))
        summary[s]["_best_universal_path"] = (lib + [np.asarray(r["path"]) for r in A])[best].round(3).tolist()
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    for s in STRATS:
        print(s, json.dumps({k: v for k, v in summary[s].items() if not k.startswith("_")}))
