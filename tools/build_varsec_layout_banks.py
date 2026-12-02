#!/usr/bin/env python3
"""Variable-section pole-layout banks from the saved DES03 layouts (no new layouts are generated).

Input: Navigation/diagnostics/DES03_variable_pole_section/out/accept/<config>.npz (206,507 accepted layouts, 24
configurations, pole coordinates stored at 1e-5 m). Steps:
  1. re-validation at the stored precision with the DES03 constraints (geom.evaluate: C1 placement, C2 no overlap,
     C6 no straight path across the whole section, C3 path + 3 cm passage clearance, C4 pole-section starts);
     layouts that no longer pass are dropped;
  2. start-goal check of the four training categories with section-dependent regions
     (A = [0.4, x0 - 0.4], B = [x1 + 0.4, 6.6], P = [x0, x1], |y| <= 0.45 m; start footprint clearance >= 7 cm;
     goals of P starts >= 1.0 m away): every valid P start admits a goal >= 1.0 m away in A and in B, A and B are
     pole-free and connected to the P starts (C3 / C4); probability that the env's 32 start candidates all miss the
     valid P area = (1 - valid share)^32;
  3. deduplication within each configuration (different (L, N) are distinct by construction): symmetric Chamfer
     distance (mean nearest-pole distance, both directions) < --dedup_m (default 0.05 m) -> keep the first in a seeded
     random order (exact, all pairs, GPU);
  4. split per configuration 80 / 10 / 10 (train / val / test), seeded; after step 3 any two layouts of a
     configuration are >= --dedup_m apart, so the splits are separated by at least that distance.
No passage-clearance or blocking-depth filter beyond the DES03 constraints.

    bin/isaacrun -g 0 -- python tools/build_varsec_layout_banks.py [--out Navigation/layouts/varsec_v1]
Output: <out>/{train,val,test}.npz, manifest.json, report.json, report.md
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DES03 = os.path.join(ROOT, "Navigation", "diagnostics", "DES03_variable_pole_section")
sys.path.insert(0, DES03)
import geom as G  # noqa: E402

POOL = 12
REGION_END, REGION_GAP, REGION_Y = 0.4, 0.4, 0.45
MIN_GOAL = 1.0
START_TRIES = 32                       # st_nav.scenes.sectioned.geometry: 2 x _START_TRIES candidates
CATEGORIES = (("A", "B", 0.35), ("B", "A", 0.35), ("P", "A", 0.15), ("P", "B", 0.15))


def regions(L):
    x0, x1 = G.section(L)
    return {"A": (REGION_END, x0 - REGION_GAP), "B": (x1 + REGION_GAP, G.LENGTH - REGION_END), "P": (x0, x1)}


def check(task):
    cid, L, N, k, pts = task
    r = G.evaluate(L, N, pts, full=True)
    out = {"cid": cid, "k": k, "valid": bool(r.get("accepted"))}
    if not out["valid"]:
        out["reason"] = next((c for c in ("C1", "C2", "C6_0", "C3", "C4") if not r.get(c)), "?")
        return out
    reg = regions(L)
    P, ok, conn = r["P"], r["ok"], r["conn"]
    vp = P[ok & conn]

    def far(pts_, region):
        x0, x1 = region
        corners = np.array([[x0, -REGION_Y], [x0, REGION_Y], [x1, -REGION_Y], [x1, REGION_Y]])
        return np.hypot(pts_[:, None, 0] - corners[None, :, 0], pts_[:, None, 1] - corners[None, :, 1]).max(1)

    # A / B pole-free (footprint clearance of the region's closest point to the poles) and non-empty
    a_clear = min(float(np.hypot(*(np.asarray(pts) - [reg["A"][1], 0]).T).min()),
                  float(np.hypot(*(np.asarray(pts) - [reg["B"][0], 0]).T).min())) - G.PR - G.FOOT
    # safe fallback start inside the pole section (used by the env if all 32 random candidates are invalid): the valid,
    # connected grid point with the largest footprint clearance (every valid point admits goals >= 1.0 m in A and B)
    cl = r["grid"].obs.clearance(vp) - G.FOOT
    jb = int(np.argmax(cl))
    out.update(p_fallback=vp[jb].tolist(), p_fallback_clearance=float(cl[jb]))
    out.update(blocking_depth=-r["straight_margin"], clearance=r["bottleneck"], pstart_frac=r["pstart_frac"],
               pstart_miss_prob=(1.0 - r["pstart_frac"]) ** START_TRIES,
               p_to_a_min_far=float(far(vp, reg["A"]).min()), p_to_b_min_far=float(far(vp, reg["B"]).min()),
               ab_region_pole_clearance_lb=a_clear, a_len=reg["A"][1] - reg["A"][0])
    out["categories_ok"] = bool(out["p_to_a_min_far"] >= MIN_GOAL + 1e-3 and out["p_to_b_min_far"] >= MIN_GOAL + 1e-3
                                and a_clear >= G.PSTART_CLEAR and out["a_len"] > 0)
    return out


def chamfer_pairs(A, thr, dev):
    """Index pairs (i < j) with symmetric Chamfer distance < thr, exact, chunked on the GPU."""
    import torch
    T = torch.tensor(A, dtype=torch.float32, device=dev)                     # (M, N, 2)
    M = len(T)
    pairs = []
    ch = max(1, int(2e8 // (M * T.shape[1] ** 2)))
    for s in range(0, M, ch):
        a = T[s:s + ch]                                                       # (c, N, 2)
        d = torch.cdist(a.reshape(-1, 2)[None], T.reshape(-1, 2)[None])[0]   # (c N, M N)
        d = d.view(len(a), T.shape[1], M, T.shape[1])
        c = 0.5 * (d.min(3).values.mean(1) + d.min(1).values.mean(2))       # (c, M)
        ii, jj = torch.nonzero(c < thr, as_tuple=True)
        ii = ii + s
        keep = ii < jj
        pairs.append(torch.stack([ii[keep], jj[keep]], 1).cpu().numpy())
    return np.concatenate(pairs, 0) if pairs else np.zeros((0, 2), int)


def nn_cross(Aq, Ab, dev):
    """Per layout of Aq: Chamfer distance to the nearest layout of Ab (same configuration)."""
    import torch
    if len(Aq) == 0 or len(Ab) == 0:
        return np.zeros(0)
    Q = torch.tensor(Aq, dtype=torch.float32, device=dev)
    B = torch.tensor(Ab, dtype=torch.float32, device=dev)
    out = []
    ch = max(1, int(2e8 // (len(B) * B.shape[1] ** 2)))
    for s in range(0, len(Q), ch):
        a = Q[s:s + ch]
        d = torch.cdist(a.reshape(-1, 2)[None], B.reshape(-1, 2)[None])[0].view(len(a), Q.shape[1], len(B), B.shape[1])
        c = 0.5 * (d.min(3).values.mean(1) + d.min(1).values.mean(2))
        out.append(c.min(1).values.cpu().numpy())
    return np.concatenate(out)


def q(v, ps=(0, 5, 25, 50, 75, 95, 100)):
    return [round(float(x), 4) for x in np.percentile(v, ps)] if len(v) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "Navigation", "layouts", "varsec_v1"))
    ap.add_argument("--dedup_m", type=float, default=0.05)
    ap.add_argument("--split_seed", type=int, default=20261203)
    ap.add_argument("--workers", type=int, default=200)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(DES03, "out", "accept", "*.npz")),
                   key=lambda f: (float(re.search(r"L([\d.]+)_", f).group(1)), int(re.search(r"_N(\d+)", f).group(1))))
    cfgs, tasks = [], []
    for f in files:
        L = float(re.search(r"L([\d.]+)_", f).group(1))
        N = int(re.search(r"_N(\d+)", f).group(1))
        A = np.load(f)["accepted"].astype(np.float64)
        if len(A) == 0:
            continue
        cid = len(cfgs)
        cfgs.append({"cid": cid, "id": os.path.basename(f)[:-4], "L": L, "N": N, "saved": int(len(A)), "pts": A,
                     "source_sha256": hashlib.sha256(open(f, "rb").read()).hexdigest()})
        tasks += [(cid, L, N, k, A[k]) for k in range(len(A))]
    print(f"{len(tasks)} saved layouts in {len(cfgs)} configurations", flush=True)
    from multiprocessing import Pool
    res = [None] * len(tasks)
    with Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(check, tasks, chunksize=16)):
            res_key = (r["cid"], r["k"])
            res[n] = r
            if n % 20000 == 0:
                print(f"validated {n}/{len(tasks)} {time.time() - t0:.0f} s", flush=True)
    by = {}
    for r in res:
        by.setdefault(r["cid"], {})[r["k"]] = r
    rng = np.random.default_rng(a.split_seed)
    splits = {s: [] for s in ("train", "val", "test")}
    rep_cfg = []
    for c in cfgs:
        R = by[c["cid"]]
        valid = np.array([k for k in range(c["saved"]) if R[k]["valid"]])
        flips = c["saved"] - len(valid)
        cat_bad = np.array([k for k in valid if not R[k]["categories_ok"]])
        keep = np.array([k for k in valid if R[k]["categories_ok"]])
        order = keep[rng.permutation(len(keep))]
        pairs = chamfer_pairs(c["pts"][order], a.dedup_m, a.device)
        drop = np.zeros(len(order), bool)
        nb = {}
        for i, j in pairs:
            nb.setdefault(int(i), []).append(int(j))
        for i in range(len(order)):                         # greedy in the seeded order: keep i, drop its later neighbours
            if drop[i]:
                continue
            for j in nb.get(i, ()):
                drop[j] = True
        kept = order[~drop]
        n = len(kept)
        ntr, nva = int(round(0.8 * n)), int(round(0.1 * n))
        part = {"train": kept[:ntr], "val": kept[ntr:ntr + nva], "test": kept[ntr + nva:]}
        sep = {f"{s}_to_train": q(nn_cross(c["pts"][part[s]], c["pts"][part["train"]], a.device), (0, 5, 50))
               for s in ("val", "test")}
        for s, ks in part.items():
            for k in ks:
                splits[s].append((c, int(k), R[int(k)]))
        bd = np.array([R[int(k)]["blocking_depth"] for k in kept])
        rep_cfg.append({"config": c["id"], "L": c["L"], "N": c["N"], "saved": c["saved"], "revalidation_dropped": int(flips),
                        "category_check_dropped": int(len(cat_bad)), "near_duplicates_dropped": int(drop.sum()),
                        "kept": n, "train": len(part["train"]), "val": len(part["val"]), "test": len(part["test"]),
                        "blocking_depth_cm_q0_5_25_50_75_95_100": [round(100 * v, 3) for v in q(bd)],
                        "share_depth_below_1cm": round(float((bd < 0.01).mean()), 4),
                        "share_depth_below_2cm": round(float((bd < 0.02).mean()), 4),
                        "clearance_cm_q": [round(100 * v, 2) for v in q([R[int(k)]["clearance"] for k in kept])],
                        "pstart_frac_min": round(min(R[int(k)]["pstart_frac"] for k in kept), 3),
                        "p_fallback_clearance_min_m": round(min(R[int(k)]["p_fallback_clearance"] for k in kept), 4),
                        "pstart_miss_prob_max": float(max(R[int(k)]["pstart_miss_prob"] for k in kept)),
                        "p_to_a_min_far_m": round(min(R[int(k)]["p_to_a_min_far"] for k in kept), 3),
                        "p_to_b_min_far_m": round(min(R[int(k)]["p_to_b_min_far"] for k in kept), 3),
                        "ab_region_pole_clearance_lb_m": round(min(R[int(k)]["ab_region_pole_clearance_lb"] for k in kept), 3),
                        "region_A_m": [round(v, 3) for v in regions(c["L"])["A"]],
                        "region_B_m": [round(v, 3) for v in regions(c["L"])["B"]],
                        "region_P_m": [round(v, 3) for v in regions(c["L"])["P"]],
                        "split_separation_chamfer_m_q0_5_50": sep,
                        "drop_reasons": {k: sum(1 for kk in range(c["saved"]) if not R[kk]["valid"] and R[kk]["reason"] == k)
                                         for k in ("C1", "C2", "C6_0", "C3", "C4")}})
        print(json.dumps({k: v for k, v in rep_cfg[-1].items() if k in ("config", "saved", "revalidation_dropped", "category_check_dropped",
                                                                          "near_duplicates_dropped", "train", "val", "test")}), flush=True)
    manifest = {
        "format": "st_nav.varsec_layout_bank/1",
        "geometry": {"corridor_length_m": G.LENGTH, "corridor_width_m": 2 * G.HW, "wall_thickness_m": 0.15,
                     "pole_radius_m": G.PR, "pole_height_m": 0.6, "footprint_radius_m": G.FOOT, "safety_margin_m": 0.05,
                     "robot_centre_clearance_m": G.R, "pole_lateral_bound_m": G.YB, "section_centre_x_m": G.CENTER,
                     "frame": "corridor frame: x from the inner face of the start end-wall, y lateral (+ left)"},
        "constraints": {"C1": "pole centres in [x0 + 0.04, x1 - 0.04] x [-0.41, 0.41]", "C2": "pole centre distance > 0.08 m",
                        "C6": "no straight robot-centre segment x0 -> x1 (entry / exit |y| <= 0.523 m, 5 mm grid) with "
                              "clearance >= 0.267 m to every pole centre (blocking depth > 0)",
                        "C3": "A side and B side connected at robot-centre clearance 0.227 m (1 cm grid) and passage "
                              "clearance >= 0.03 m beyond it", "C4": "pole-section start points (|y| <= 0.45, 2 cm grid) with "
                              "footprint clearance >= 0.07 m all connected to A and B, share >= 25 %",
                        "categories": "A = [0.4, x0 - 0.4], B = [x1 + 0.4, 6.6], P = [x0, x1], |y| <= 0.45; every valid "
                                      "P start admits a goal >= 1.0 m away in A and in B"},
        "regions": {"end_margin_m": REGION_END, "section_gap_m": REGION_GAP, "lateral_m": REGION_Y},
        "training_categories": [list(c) for c in CATEGORIES],
        "source": {"study": "Navigation/diagnostics/DES03_variable_pole_section", "generation_seed": 20261202,
                   "candidates_per_config": 100000, "coordinates_precision_m": 1e-5,
                   "configs": [{k: c[k] for k in ("id", "L", "N", "saved", "source_sha256")} for c in cfgs]},
        "dedup": {"metric": "symmetric Chamfer distance (mean nearest-pole distance, both directions), same (L, N)",
                  "threshold_m": a.dedup_m, "order": "seeded random", "seed": a.split_seed},
        "split": {"fractions": [0.8, 0.1, 0.1], "per_configuration": True, "seed": a.split_seed},
        "configs": [{"cid": c["cid"], "id": c["id"], "L": c["L"], "N": c["N"]} for c in cfgs],
        "fallback_start": "p_fallback: per layout, the valid connected pole-section start (2 cm grid) with the largest "
                          "footprint clearance; used when all random start candidates of a pole-section start are invalid",
        "pool_size": POOL, "built_by": "tools/build_varsec_layout_banks.py", "built_s": None, "files": {}}
    for s, rows in splits.items():
        M = len(rows)
        poles = np.full((M, POOL, 2), np.nan, np.float64)
        for i, (c, k, _) in enumerate(rows):
            poles[i, :c["N"]] = c["pts"][k]
        arr = {"uid": np.array([c["cid"] * 1_000_000 + k for c, k, _ in rows], np.int64),
               "config": np.array([c["cid"] for c, _, _ in rows], np.int16),
               "L": np.array([c["L"] for c, _, _ in rows]), "x0": np.array([G.section(c["L"])[0] for c, _, _ in rows]),
               "x1": np.array([G.section(c["L"])[1] for c, _, _ in rows]),
               "n_poles": np.array([c["N"] for c, _, _ in rows], np.int16), "poles": poles,
               "blocking_depth": np.array([r["blocking_depth"] for _, _, r in rows]),
               "passage_clearance": np.array([r["clearance"] for _, _, r in rows]),
               "pstart_frac": np.array([r["pstart_frac"] for _, _, r in rows]),
               "p_fallback": np.array([r["p_fallback"] for _, _, r in rows]),
               "p_fallback_clearance": np.array([r["p_fallback_clearance"] for _, _, r in rows])}
        path = os.path.join(a.out, f"{s}.npz")
        np.savez_compressed(path, **arr)
        manifest["files"][s] = {"path": f"{s}.npz", "layouts": M, "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
    manifest["built_s"] = round(time.time() - t0, 1)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    # stratified sampling: uniform over configurations -> share of episodes per configuration and section length
    nc = len(cfgs)
    tot = {s: len(v) for s, v in splits.items()}
    alld = np.array([r["blocking_depth"] for s in splits for _, _, r in splits[s]])
    rep = {"saved": int(sum(c["saved"] for c in cfgs)), "configs": rep_cfg, "split_sizes": tot,
           "blocking_depth_cm_all_q0_5_25_50_75_95_100": [round(100 * v, 3) for v in q(alld)],
           "blocking_depth_share": {"<0.5cm": round(float((alld < 0.005).mean()), 4), "<1cm": round(float((alld < 0.01).mean()), 4),
                                    "<2cm": round(float((alld < 0.02).mean()), 4), ">=5cm": round(float((alld >= 0.05).mean()), 4)},
           "sampling": {"rule": "configuration uniform (1/24), then layout uniform within the configuration's split",
                        "episode_share_per_config": round(1 / nc, 4),
                        "episode_share_per_length": {f"{L}": round(sum(1 for c in cfgs if c["L"] == L) / nc, 4) for L in sorted({c["L"] for c in cfgs})},
                        "episode_share_per_pole_count": {f"{N}": round(sum(1 for c in cfgs if c["N"] == N) / nc, 4) for N in sorted({c["N"] for c in cfgs})},
                        "unweighted_episode_share_per_config": {r["config"]: round(r["train"] / tot["train"], 4) for r in rep_cfg}}}
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "configs"}, indent=1))


if __name__ == "__main__":
    main()
