"""DES03 standalone geometric study: variable pole-section length L (centred in the 7.0 m corridor) with N = round(rho L)
independently placed poles (|y| <= 0.41 m), rejection by C1-C6, population analysis (C7), reference paths, dynamic
feasibility, LiDAR observability, distinctness and bank-cost estimates. Not used by the environment.

    bin/isaacrun -g <gpu> -- python Navigation/diagnostics/DES03_variable_pole_section/study.py accept --n 100000
    ... study.py population | pooled | distinct
Outputs: Navigation/diagnostics/DES03_variable_pole_section/out/
"""
import argparse
import json
import math
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

import geom as G  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
L_GRID = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
RHO_GRID = (1.5, 2.0, 2.5, 3.0)
BASELINE = (2.2, 4)
DELTAS = (0.0, 0.01, 0.02)
CHUNK = 500


def combos():
    """Distinct (L, N) combinations of the grid (+ the 2.2 m / 4-pole baseline), with the densities that produce them."""
    d = {}
    for L in L_GRID:
        for rho in RHO_GRID:
            d.setdefault((L, G.n_poles(rho, L)), []).append(rho)
    d.setdefault(BASELINE, []).append(round(BASELINE[1] / BASELINE[0], 3))
    return [{"L": L, "N": N, "rhos": r, "id": f"L{L:.1f}_N{N}"} for (L, N), r in sorted(d.items())]


COMBOS = combos()


# --------------------------------------------------------------------------------------------- stage: accept --
def accept_chunk(task):
    ci, start, n, seed = task
    c = COMBOS[ci]
    t0 = time.process_time()
    cnt = dict(candidates=0, C1=0, C2=0, C6=0, C3_no_path=0, C3_bottleneck=0, C4_pocket=0, C4_area=0, accepted=0)
    surv, acc, ex = [], [], {}
    for i in range(start, start + n):
        rng = np.random.default_rng([seed, ci, i])
        pts = G.sample(c["L"], c["N"], rng)
        r = G.evaluate(c["L"], c["N"], pts)
        cnt["candidates"] += 1
        reason = None
        if not r["C1"]:
            reason = "C1"
        elif not r["C2"]:
            reason = "C2"
        elif not r["C6_0"]:
            reason = "C6"
        elif not r["connected"]:
            reason = "C3_no_path"
        elif not r["C3"]:
            reason = "C3_bottleneck"
        elif r["pocket"]:
            reason = "C4_pocket"
        elif not r["C4"]:
            reason = "C4_area"
        if reason:
            cnt[reason] += 1
            if len(ex.setdefault(reason, [])) < 3:
                ex[reason].append(pts.round(4).tolist())
        else:
            cnt["accepted"] += 1
            acc.append(pts.round(5))
        if r.get("C6_0"):
            surv.append([r["straight_margin"], r["straight_margin_zone"], r["bottleneck"], r["pstart_frac"],
                         r["pstart_area_m2"], float(r["pocket"]), float(r["accepted"])])
    return ci, cnt, surv, acc, ex, time.process_time() - t0


def stage_accept(a):
    from multiprocessing import Pool
    os.makedirs(os.path.join(OUT, "accept"), exist_ok=True)
    tasks = [(ci, s, min(CHUNK, a.n - s), a.seed) for ci in range(len(COMBOS)) for s in range(0, a.n, CHUNK)]
    agg = {ci: {"cnt": None, "surv": [], "acc": [], "ex": {}, "cpu": 0.0} for ci in range(len(COMBOS))}
    t = time.time()
    with Pool(a.workers) as pool:
        for k, (ci, cnt, surv, acc, ex, cpu) in enumerate(pool.imap_unordered(accept_chunk, tasks, chunksize=1)):
            A = agg[ci]
            A["cnt"] = cnt if A["cnt"] is None else {q: A["cnt"][q] + cnt[q] for q in cnt}
            A["surv"] += surv
            A["acc"] += acc
            A["cpu"] += cpu
            for q, v in ex.items():
                A["ex"].setdefault(q, [])
                A["ex"][q] += v[:max(0, 3 - len(A["ex"][q]))]
            if k % 500 == 0:
                print(f"{k}/{len(tasks)} chunks, {time.time() - t:.0f} s", flush=True)
    rows = []
    for ci, c in enumerate(COMBOS):
        A = agg[ci]
        S = np.asarray(A["surv"]) if A["surv"] else np.zeros((0, 7))
        n = A["cnt"]["candidates"]
        accd = {f"{d:.2f}": int(((S[:, 6] > 0) & (S[:, 0] < -d)).sum()) for d in DELTAS} if len(S) else {f"{d:.2f}": 0 for d in DELTAS}
        accm = S[S[:, 6] > 0] if len(S) else S
        q = lambda v: [round(float(x), 4) for x in np.percentile(v, [5, 25, 50, 75, 95])] if len(v) else None  # noqa: E731
        row = {**c, "candidates": n, "counts": A["cnt"], "acceptance": A["cnt"]["accepted"] / n,
               "rejection_share": {k: A["cnt"][k] / n for k in ("C1", "C2", "C6", "C3_no_path", "C3_bottleneck", "C4_pocket", "C4_area")},
               "accepted_by_C6_depth": accd, "acceptance_by_C6_depth": {k: v / n for k, v in accd.items()},
               "accepted_C6_zone_window": int(((S[:, 6] > 0) & (S[:, 1] < 0)).sum()) if len(S) else 0,
               "bottleneck_q5_25_50_75_95": q(accm[:, 2]) if len(accm) else None,
               "pstart_frac_q": q(accm[:, 3]) if len(accm) else None, "pstart_area_m2_q": q(accm[:, 4]) if len(accm) else None,
               "cpu_s_total": A["cpu"], "cpu_s_per_candidate": A["cpu"] / n,
               "cpu_s_per_accepted": A["cpu"] / max(1, A["cnt"]["accepted"]), "examples_rejected": A["ex"]}
        rows.append(row)
        acc = np.asarray(A["acc"]) if A["acc"] else np.zeros((0, c["N"], 2))
        np.savez_compressed(os.path.join(OUT, "accept", f"{c['id']}.npz"), accepted=acc,
                            survivors=S, survivor_cols=np.array(["straight_margin", "straight_margin_zone", "bottleneck",
                                                                  "pstart_frac", "pstart_area_m2", "pocket", "accepted"]))
        print(f"{c['id']:>10} rho {c['rhos']}: {A['cnt']['accepted']}/{n} = {100 * row['acceptance']:.2f} %  "
              f"depth1 {100 * row['acceptance_by_C6_depth']['0.01']:.2f} % depth2 {100 * row['acceptance_by_C6_depth']['0.02']:.2f} %  "
              f"rej {json.dumps({k: round(v, 3) for k, v in row['rejection_share'].items()})}  cpu/acc {row['cpu_s_per_accepted']:.2f} s", flush=True)
    json.dump({"seed": a.seed, "n_per_combo": a.n, "wall_s": time.time() - t, "combos": rows},
              open(os.path.join(OUT, "accept_summary.json"), "w"), indent=1)


# ----------------------------------------------------------------------------------------- stage: population --
def random_routes(n, seed=5, du=None):
    rng = np.random.default_rng(seed)
    wu = np.linspace(-0.15, 1.15, 7)
    return [np.stack([wu, rng.uniform(-G.BAND + 0.003, G.BAND - 0.003, 7)], 1) for _ in range(n)]


def route_points(wp, L, step=0.04):
    """Normalized waypoints -> absolute robot-centre polyline for section length L, sampled every `step` m."""
    a = G.denormalize(wp, L)
    seg = [np.linspace(a[k], a[k + 1], max(2, int(np.ceil(np.hypot(*(a[k + 1] - a[k])) / step)) + 1))[:-1] for k in range(len(a) - 1)]
    return np.concatenate(seg + [a[-1:]], 0)


def coverage(paths, layouts):
    """(K, M) bool: path k keeps robot-centre clearance >= R to every pole of layout m."""
    lens = [len(p) for p in paths]
    allp = np.concatenate(paths, 0)
    idx = np.repeat(np.arange(len(paths)), lens)
    out = np.zeros((len(paths), len(layouts)), bool)
    for m, P in enumerate(layouts):
        P = np.asarray(P)
        d = np.hypot(allp[:, None, 0] - P[None, :, 0], allp[:, None, 1] - P[None, :, 1]).min(1)
        dmin = np.full(len(paths), np.inf)
        np.minimum.at(dmin, idx, d)
        out[:, m] = dmin - G.PR >= G.R
    return out


def greedy_cover(C, targets=(0.5, 0.8, 0.9)):
    covered = np.zeros(C.shape[1], bool)
    curve = []
    while covered.mean() < max(targets) and len(curve) < 400:
        gain = (C & ~covered).sum(1)
        if gain.max() == 0:
            break
        covered |= C[int(np.argmax(gain))]
        curve.append(float(covered.mean()))
    return {f"{int(100 * t)}%": next((j + 1 for j, v in enumerate(curve) if v >= t), None) for t in targets}, curve


def entropy(xs):
    _, c = np.unique(np.asarray(xs), return_counts=True, axis=0)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def layout_detail(task):
    ci, k, pts, do_kin, do_obs = task
    c = COMBOS[ci]
    pts = np.asarray(pts)
    r = G.evaluate(c["L"], c["N"], pts, full=True)
    if not r.get("accepted"):                     # stored coordinates rounded to 1e-5 m: borderline layouts may flip
        return {"ci": ci, "k": k, "flipped": True}
    ref = G.reference_paths(c["L"], pts, r["bottleneck"])
    sp, sl = ref["shortest"]
    out = {"ci": ci, "k": k, "word": G.route_word(sp, pts), "len_shortest": sl, "bottleneck": r["bottleneck"],
           "shortest": sp.astype(np.float32), "straight_margin": r["straight_margin"],
           "station_y": [float(np.interp(G.section(c["L"])[0] + u * c["L"], sp[:, 0], sp[:, 1])) for u in (0.2, 0.5, 0.8)]}
    if "max_clearance" in ref:
        mp, ml = ref["max_clearance"]
        out.update(max_clearance=mp.astype(np.float32), len_maxclear=ml, word_maxclear=G.route_word(mp, pts),
                   maxclear_clearance=G.path_clearance(mp, pts))
    out["shortest_clearance"] = G.path_clearance(sp, pts)
    if do_kin:
        out["kin"] = G.kinematic_rollout(c["L"], pts)
    if do_obs:
        out["obs"] = G.observability(pts, sp)
    return out


def stage_population(a):
    from multiprocessing import Pool
    os.makedirs(os.path.join(OUT, "population"), exist_ok=True)
    rng = np.random.default_rng(11)
    sel = {}
    tasks = []
    for ci, c in enumerate(COMBOS):
        acc = np.load(os.path.join(OUT, "accept", f"{c['id']}.npz"))["accepted"]
        if len(acc) == 0:
            continue
        idx = rng.choice(len(acc), min(a.m, len(acc)), replace=False)
        sel[ci] = acc[idx]
        for j, k in enumerate(idx):
            tasks.append((ci, int(k), acc[k], j < a.kin, j < a.obs))
    t = time.time()
    det, flips = {}, {}
    with Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(layout_detail, tasks, chunksize=2)):
            if r.get("flipped"):
                flips[r["ci"]] = flips.get(r["ci"], 0) + 1
                continue
            det.setdefault(r["ci"], []).append(r)
            if n % 2000 == 0:
                print(f"details {n}/{len(tasks)} {time.time() - t:.0f} s", flush=True)
    lib = random_routes(a.routes)
    with Pool(min(a.workers, len(det))) as pool:
        rows = pool.map(population_summary, [(ci, det[ci], lib) for ci in sorted(det)])
    for r in rows:
        ci = next(i for i, c in enumerate(COMBOS) if c["id"] == r["id"])
        r["rounding_flips"] = flips.get(ci, 0)
    import pickle
    pickle.dump({ci: [{k: v for k, v in r.items() if k not in ("grid", "free", "P", "ok", "conn")} for r in det[ci][:400]] for ci in det},
                open(os.path.join(OUT, "population", "details_sample.pkl"), "wb"))
    json.dump(rows, open(os.path.join(OUT, "population_summary.json"), "w"), indent=1)
    for r in rows:
        print(json.dumps({k: v for k, v in r.items() if k not in ("cover_curve",)}), flush=True)


def population_summary(task):
    ci, D, lib = task
    c = COMBOS[ci]
    D = sorted(D, key=lambda r: r["k"])
    layouts = [np.load(os.path.join(OUT, "accept", f"{c['id']}.npz"))["accepted"][r["k"]] for r in D]
    words = [r["word"] for r in D]
    own = []
    for r in D[:300]:
        own.append(r["shortest"])
        if "max_clearance" in r:
            own.append(r["max_clearance"])
    libp = [route_points(w, c["L"]) for w in lib]
    C = coverage(libp + own, layouts)
    cover, curve = greedy_cover(C)
    n300 = min(300, len(D))
    Tm = coverage([r["shortest"] for r in D[:n300]], layouts[:n300])
    Tmc = coverage([r["max_clearance"] for r in D[:n300] if "max_clearance" in r],
                   [layouts[i] for i, r in enumerate(D[:n300]) if "max_clearance" in r])
    off = ~np.eye(n300, dtype=bool)
    kin = [r["kin"] for r in D if r.get("kin")]
    Y = np.array([r["station_y"] for r in D])
    b = np.digitize(Y, [-0.25, 0.0, 0.25])
    obs = [r["obs"] for r in D if r.get("obs")]
    ob = {}
    for nc in G.COLUMNS:
        det = np.concatenate([np.asarray(o[nc]["detected"]) for o in obs]) if obs else np.zeros(0)
        rngs = np.concatenate([np.asarray(o[nc]["first_range_m"]) for o in obs]) if obs else np.zeros(0)
        ob[str(nc)] = {"detection_rate": round(float(det.mean()), 3) if len(det) else None,
                       "first_range_m_median": round(float(np.nanmedian(rngs)), 2) if len(rngs) and np.isfinite(rngs).any() else None,
                       "first_range_m_p25": round(float(np.nanpercentile(rngs, 25)), 2) if len(rngs) and np.isfinite(rngs).any() else None}
    alt = [r["word"] != r["word_maxclear"] for r in D if "word_maxclear" in r]
    return {**{k: c[k] for k in ("id", "L", "N", "rhos")}, "layouts_analysed": len(D),
            "distinct_words": len(set(words)), "word_entropy_bits": round(entropy(words), 2),
            "max_possible_words": 2 ** c["N"], "alt_strategy_share": round(float(np.mean(alt)), 3) if alt else None,
            "transfer_shortest_mean": round(float(Tm[off].mean()), 4),
            "transfer_maxclear_mean": round(float(Tmc[~np.eye(len(Tmc), dtype=bool)].mean()), 4) if len(Tmc) > 1 else None,
            "best_single_coverage": round(float(C.mean(1).max()), 3),
            "best_single_coverage_random_library": round(float(C[:len(libp)].mean(1).max()), 3),
            "routes_needed": cover, "cover_curve": [round(v, 3) for v in curve[:120]],
            "H_exit": round(entropy(b[:, 2]), 2), "H_exit_given_entry_mid": round(entropy(b) - entropy(b[:, :2]), 2),
            "path_len_shortest_median": round(float(np.median([r["len_shortest"] for r in D])), 3),
            "detour_ratio_median": round(float(np.median([r["len_shortest"] for r in D])) / (c["L"] + 0.6), 3),
            "kinematic": {"layouts": len(kin), "reached": int(sum(k["reached"] for k in kin)),
                          "margin_kept": int(sum(k["min_footprint_clearance"] >= 0.05 for k in kin)),
                          "min_clear_p5": round(float(np.percentile([k["min_footprint_clearance"] for k in kin], 5)), 3) if kin else None,
                          "time_s_median_max": [round(float(np.median([k["time_s"] for k in kin])), 1),
                                                round(float(max(k["time_s"] for k in kin)), 1)] if kin else None},
            "observability": ob}


# --------------------------------------------------------------------------------------------- stage: pooled --
def stage_pooled(a):
    """Cross-length comparison on pooled populations: normalized-coordinate routes (u = (x - x0) / L) and
    centre-aligned absolute routes, each tested on layouts of every length."""
    rng = np.random.default_rng(13)
    lib = random_routes(a.routes, seed=7)
    rng_abs = np.random.default_rng(17)
    wx = np.linspace(G.CENTER - 2.3, G.CENTER + 2.3, 9)
    lib_abs = []
    for _ in range(a.routes):
        wy = rng_abs.uniform(-G.BAND + 0.003, G.BAND - 0.003, 9)
        xs = np.arange(wx[0], wx[-1], 0.04)
        lib_abs.append(np.stack([xs, np.interp(xs, wx, wy)], 1))
    out = {}
    for name, Ls in (("all", L_GRID + (2.2,)), ("L2.5-3.5", (2.5, 3.0, 3.5)), ("L2.0-3.5", (2.0, 2.5, 3.0, 3.5)),
                     ("L3.0-4.0", (3.0, 3.5, 4.0))):
        lays = []
        for c in COMBOS:
            if c["L"] not in Ls:
                continue
            acc = np.load(os.path.join(OUT, "accept", f"{c['id']}.npz"))["accepted"]
            if len(acc) < 20:
                continue
            for k in rng.choice(len(acc), min(100, len(acc)), replace=False):
                lays.append((c["L"], acc[k]))
        Cn = np.zeros((len(lib), len(lays)), bool)
        for L in sorted({l for l, _ in lays}):
            cols = [i for i, (l, _) in enumerate(lays) if l == L]
            Cn[:, cols] = coverage([route_points(w, L) for w in lib], [lays[i][1] for i in cols])
        Ca = coverage(lib_abs, [p for _, p in lays])
        out[name] = {"layouts": len(lays), "normalized": {"best_single": round(float(Cn.mean(1).max()), 3), "routes_needed": greedy_cover(Cn)[0]},
                     "centre_aligned_absolute": {"best_single": round(float(Ca.mean(1).max()), 3), "routes_needed": greedy_cover(Ca)[0]}}
        print(name, json.dumps(out[name]), flush=True)
    json.dump(out, open(os.path.join(OUT, "pooled_summary.json"), "w"), indent=1)


# ------------------------------------------------------------------------------------------- stage: distinct --
def chamfer_nn(A):
    """Per layout: symmetric mean nearest-pole distance (Chamfer) to its nearest other layout (same L and N)."""
    A = np.asarray(A)
    nn = np.full(len(A), np.inf)
    for i in range(len(A)):
        d = np.hypot(A[i][None, :, None, 0] - A[:, None, :, 0], A[i][None, :, None, 1] - A[:, None, :, 1])
        ch = 0.5 * (d.min(2).mean(1) + d.min(1).mean(1))
        ch[i] = np.inf
        nn[i] = ch.min()
    return nn


def distinct_one(c):
    acc = np.load(os.path.join(OUT, "accept", f"{c['id']}.npz"))["accepted"]
    if len(acc) < 300:
        return {"id": c["id"], "accepted": int(len(acc))}
    rng = np.random.default_rng(3)
    sizes = [s for s in (250, 500, 1000, 2000, 4000) if s <= len(acc)]
    med = {}
    last = None
    for s in sizes:
        nn = chamfer_nn(acc[rng.choice(len(acc), s, replace=False)])
        med[s] = float(np.median(nn))
        last = (s, nn)
    xs, ys = np.log(list(med)), np.log(list(med.values()))
    slope = float(np.polyfit(xs, ys, 1)[0]) if len(xs) > 1 else float("nan")
    s, nn = last
    est = {}
    for M in (10_000, 50_000, 100_000, 500_000):
        f = (M / s) ** slope if np.isfinite(slope) else float("nan")
        est[str(M)] = {"median_nn_m": round(float(np.median(nn) * f), 4), "share_within_5cm": round(float((nn * f < 0.05).mean()), 3)}
    m_at_5cm = float(s * (0.05 / np.median(nn)) ** (1 / slope)) if np.isfinite(slope) and slope < 0 else None
    return {"id": c["id"], "L": c["L"], "N": c["N"], "accepted": int(len(acc)), "median_nn_by_sample_size": med,
            "loglog_slope": round(slope, 3), "extrapolated": est, "pool_size_where_median_nn_is_5cm": m_at_5cm}


def stage_distinct(a):
    from multiprocessing import Pool
    with Pool(min(a.workers, len(COMBOS))) as pool:
        rows = pool.map(distinct_one, COMBOS)
    json.dump(rows, open(os.path.join(OUT, "distinct_summary.json"), "w"), indent=1)
    for r in rows:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("combos", "accept", "population", "pooled", "distinct"))
    p.add_argument("--n", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--workers", type=int, default=200)
    p.add_argument("--m", type=int, default=1200, help="population: accepted layouts analysed per combination")
    p.add_argument("--kin", type=int, default=100)
    p.add_argument("--obs", type=int, default=300)
    p.add_argument("--routes", type=int, default=2000)
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "combos":
        for c in COMBOS:
            print(c)
    else:
        {"accept": stage_accept, "population": stage_population, "pooled": stage_pooled, "distinct": stage_distinct}[a.stage](a)
