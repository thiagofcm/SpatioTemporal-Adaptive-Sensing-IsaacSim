#!/usr/bin/env python3
"""Design study: controlled random displacement of the zigzag poles (st_nav.scenes.sectioned), geometric validation only.
Kit-free (numpy, scipy, matplotlib); no simulator, no change to the environment.

Every configuration is evaluated with the same validator that accepted the nominal layouts
(st_nav.scenes.sectioned.validate: feasibility, straight traversal, lateral bypass, bottleneck, path deviation), plus the
zigzag-specific checks below. Displacements are applied to the zigzag-base template (pole i: x_i + dx_i, y_i + dy_i,
section-centred coordinates); the mirror variant is the y -> -y image, so a symmetric distribution covers it too.

    python tools/zigzag_randomization_study.py sweep              # one pole / one axis at a time (geometric margins)
    python tools/zigzag_randomization_study.py grid  [--n 1000]   # Monte Carlo over candidate bounds
    python tools/zigzag_randomization_study.py final [--n 10000]  # proposed bounds: acceptance, metrics, figures
    python tools/zigzag_randomization_study.py bank --n 1200 --dx 0.10 --dy 0.02 --out Navigation/layouts/zigzag_jitter
        # pool of accepted displacements (both section orders) for LayoutCfg.pole_jitter_bank (per-episode draw)
    python tools/zigzag_randomization_study.py verify --bank <bank.json> --section_lengths 2.4 2.2 2.4 \
        --out Navigation/layouts/sectioned_v3     # re-check every bank entry in another corridor (same checks)
    (--out Navigation/layouts/zigzag_randomization, --workers N)

Zigzag-specific checks (in addition to the validator):
  * blocked passages stay blocked: physical gap P1-left wall and P4-right wall < robot diameter - buffer;
  * structure: pole order along x preserved, alternation y1 > y2 < y3 > y4, outer poles stay against their walls;
  * route: sides (L / R) on which the shortest path passes the four poles.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))

import numpy as np  # noqa: E402

from st_nav.scenes.sectioned.config import LayoutCfg  # noqa: E402
from st_nav.scenes.sectioned.geometry import LayoutKey, build_geometry, pole_section_center  # noqa: E402
from st_nav.scenes.sectioned.templates import variants  # noqa: E402
from st_nav.scenes.sectioned.validate import validate  # noqa: E402

CFG = LayoutCfg()
NOMINAL = np.asarray(variants("zigzag")["base"], float)          # (4, 2) section-centred
D_ROBOT = 2 * CFG.footprint_radius                                # 0.354 m
CLOSED_BUFFER = 0.010                                             # blocked gaps must stay <= D_ROBOT - this
OUT_DEFAULT = os.path.join(ROOT, "Navigation", "layouts", "zigzag_randomization")


# ------------------------------------------------------------------------------------------------ evaluation --
def named_gaps(p: np.ndarray) -> dict:
    """Physical surface gaps (m) of the zigzag passages; p (4, 2) section-centred pole centres."""
    r, hw = CFG.pole_radius, CFG.width / 2
    d = lambda i, j: float(np.hypot(*(p[i] - p[j])) - 2 * r)  # noqa: E731
    return {"P1_left": hw - p[0, 1] - r, "P4_right": hw + p[3, 1] - r,          # blocked by design
            "P2_right": hw + p[1, 1] - r, "P3_left": hw - p[2, 1] - r,          # open lanes past the inner poles
            "P1_P2": d(0, 1), "P2_P3": d(1, 2), "P3_P4": d(2, 3),
            "P1_right": hw + p[0, 1] - r, "P4_left": hw - p[3, 1] - r}


def structure_ok(p: np.ndarray) -> bool:
    return bool(np.all(np.diff(p[:, 0]) > 0) and p[0, 1] > p[1, 1] < p[2, 1] > p[3, 1]
                and p[0, 1] > 0 > p[3, 1])


def route_sides(cx: dict, poles: np.ndarray) -> str:
    path = cx["with_poles"]["path"]
    out = ""
    for px, py, _ in poles:
        k = np.searchsorted(path[:, 0], px)
        k = int(np.clip(k, 1, len(path) - 1))
        a, b = path[k - 1], path[k]
        y = a[1] + (b[1] - a[1]) * (px - a[0]) / (b[0] - a[0]) if b[0] != a[0] else a[1]
        out += "L" if y > py else "R"
    return out


def evaluate(task):
    pts, order = task
    pts = np.asarray(pts, float)
    g = build_geometry(LayoutKey(order, "zigzag", "base"), CFG, pts)
    rec = validate(g)
    out = {"pts": pts.round(5).tolist(), "order": order, "valid": rec["valid"], "reasons": rec["reasons"],
           "gaps": {k: round(v, 5) for k, v in named_gaps(pts).items()}, "structure_ok": structure_ok(pts)}
    if rec["valid"]:
        m = rec["metrics"]
        out.update({k: m[k] for k in ("straight_margin", "bypass_margin", "bottleneck_margin", "pole_deviation",
                                       "pole_extra_length", "tortuosity", "path_length", "meets_requirements",
                                       "straight_angle_deg")})
        out["criteria"] = m["criteria"]
        out["route"] = route_sides(rec["_complexity"], g.poles)
        out["path"] = np.asarray(rec["_complexity"]["with_poles"]["path"]).round(4).tolist()
    return out


def run(tasks, workers):
    from concurrent.futures import ProcessPoolExecutor
    if workers <= 1:
        return [evaluate(t) for t in tasks]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(evaluate, tasks, chunksize=max(1, len(tasks) // (workers * 8))))


# ----------------------------------------------------------------------------------------------- acceptance --
def accept(r: dict, nominal: dict, tol: dict) -> tuple:
    """(accepted, failed checks). Hard checks: validity, structure, blocked passages closed, the validator's
    requirements (no straight traversal, no lateral bypass, deviation), bottleneck >= floor; difficulty band:
    deviation and bottleneck within tol of the nominal values."""
    fails = []
    if not r["valid"]:
        return False, ["invalid:" + ",".join(r["reasons"])]
    if not r["structure_ok"]:
        fails.append("structure")
    if max(r["gaps"]["P1_left"], r["gaps"]["P4_right"]) > D_ROBOT - CLOSED_BUFFER:
        fails.append("blocked_passage_opens")
    for k, v in r["criteria"].items():
        if not v:
            fails.append(k)
    if r["bottleneck_margin"] < tol["bottleneck_floor"]:
        fails.append("bottleneck_below_floor")
    if abs(r["pole_deviation"] - nominal["pole_deviation"]) > tol["deviation_rel"] * nominal["pole_deviation"]:
        fails.append("deviation_out_of_band")
    return not fails, fails


TOL = {"bottleneck_floor": 0.03, "deviation_rel": 0.25}


def sample(rng, n, dx, dy):
    """dx, dy: scalars or (4,) per-pole half-widths."""
    dx, dy = np.broadcast_to(dx, (4,)), np.broadcast_to(dy, (4,))
    d = np.stack([rng.uniform(-1, 1, (n, 4)) * dx, rng.uniform(-1, 1, (n, 4)) * dy], -1)
    return NOMINAL[None] + d


def summarize(res, nominal):
    ok = [accept(r, nominal, TOL) for r in res]
    from collections import Counter
    c = Counter(f for a, fs in ok for f in fs)
    val = [r for r in res if r["valid"]]
    acc = [r for r, (a, _) in zip(res, ok) if a]

    def q(rs, k):
        v = np.array([r[k] for r in rs if r.get(k) is not None], float)
        return [round(float(x), 4) for x in np.percentile(v, [0, 5, 50, 95, 100])] if len(v) else None
    return {"n": len(res), "valid": len(val), "accepted": len(acc), "acceptance": round(len(acc) / len(res), 4),
            "fail_counts": dict(c.most_common()),
            "all_valid": {k: q(val, k) for k in ("straight_margin", "bypass_margin", "bottleneck_margin",
                                                  "pole_deviation", "pole_extra_length")},
            "accepted_q": {k: q(acc, k) for k in ("straight_margin", "bypass_margin", "bottleneck_margin",
                                                   "pole_deviation", "pole_extra_length")},
            "routes_accepted": dict(Counter(r["route"] for r in acc).most_common()),
            "closed_gap_max_accepted": round(max([max(r["gaps"]["P1_left"], r["gaps"]["P4_right"]) for r in acc],
                                                 default=float("nan")), 4)}


# ------------------------------------------------------------------------------------------------------ stages --
def stage_sweep(out, workers):
    ds = np.round(np.arange(-0.20, 0.2001, 0.005), 4)
    tasks, keys = [], []
    for i in range(4):
        for ax in (0, 1):
            for d in ds:
                p = NOMINAL.copy()
                p[i, ax] += d
                tasks.append((p, "poles_first"))
                keys.append((i, "xy"[ax], float(d)))
    res = run(tasks, workers)
    nominal = evaluate((NOMINAL, "poles_first"))
    rows = []
    for (i, ax, d), r in zip(keys, res):
        a, fs = accept(r, nominal, TOL)
        rows.append({"pole": i + 1, "axis": ax, "d": d, "accepted": a, "fails": fs,
                     **{k: r.get(k) for k in ("straight_margin", "bypass_margin", "bottleneck_margin", "pole_deviation",
                                              "route")}, "gaps": r["gaps"]})
    # admissible interval per pole / axis (contiguous around 0)
    intervals = {}
    for i in range(1, 5):
        for ax in "xy":
            rr = sorted([q for q in rows if q["pole"] == i and q["axis"] == ax], key=lambda q: q["d"])
            k0 = next(k for k, q in enumerate(rr) if q["d"] == 0)
            lo = k0
            while lo > 0 and rr[lo - 1]["accepted"]:
                lo -= 1
            hi = k0
            while hi < len(rr) - 1 and rr[hi + 1]["accepted"]:
                hi += 1
            first_fail = lambda k: rr[k]["fails"] if 0 <= k < len(rr) else ["sweep_limit"]  # noqa: E731
            intervals[f"P{i}_{ax}"] = {"min": rr[lo]["d"], "max": rr[hi]["d"], "limit_low": first_fail(lo - 1),
                                       "limit_high": first_fail(hi + 1)}
    json.dump({"nominal": {k: v for k, v in nominal.items() if k != "path"}, "tol": TOL, "closed_buffer": CLOSED_BUFFER,
               "intervals": intervals, "rows": rows}, open(os.path.join(out, "sweep.json"), "w"), indent=1)
    plot_sweep(rows, nominal, os.path.join(out, "sweep.png"))
    for k, v in intervals.items():
        print(f"{k}: [{v['min']:+.3f}, {v['max']:+.3f}] m   limited by {v['limit_low']} / {v['limit_high']}")


def stage_grid(out, workers, n):
    rng = np.random.default_rng(20261130)
    nominal = evaluate((NOMINAL, "poles_first"))
    cands = [(dx, dy) for dx in (0.0, 0.02, 0.05, 0.08, 0.12) for dy in (0.0, 0.01, 0.02, 0.03, 0.05) if dx or dy]
    tasks, idx = [], []
    for c, (dx, dy) in enumerate(cands):
        for p in sample(rng, n, dx, dy):
            tasks.append((p, "poles_first"))
            idx.append(c)
    t = time.time()
    res = run(tasks, workers)
    print(f"{len(tasks)} configurations in {time.time() - t:.0f} s")
    table = []
    for c, (dx, dy) in enumerate(cands):
        s = summarize([r for r, k in zip(res, idx) if k == c], nominal)
        table.append({"dx": dx, "dy": dy, **s})
        print(f"dx {dx:.2f} dy {dy:.2f}: accepted {s['acceptance']:.1%}  fails {s['fail_counts']}")
    json.dump({"nominal": {k: v for k, v in nominal.items() if k != "path"}, "tol": TOL, "n_per_candidate": n,
               "table": table}, open(os.path.join(out, "grid.json"), "w"), indent=1)


def stage_final(out, workers, n, dx, dy, figs_only=False):
    rng = np.random.default_rng(42)
    nominal = {o: evaluate((NOMINAL, o)) for o in ("poles_first", "poles_second")}
    tasks = [(p, o) for o in ("poles_first", "poles_second") for p in sample(rng, n // 2, dx, dy)]
    t = time.time()
    res = run(tasks, workers)
    print(f"{len(tasks)} configurations in {time.time() - t:.0f} s")
    summ = {o: summarize([r for r in res if r["order"] == o], nominal[o]) for o in nominal}
    for o, s in summ.items():
        print(o, json.dumps({k: s[k] for k in ("acceptance", "fail_counts", "routes_accepted", "closed_gap_max_accepted")}))
        print("   accepted quantiles [min, 5, 50, 95, max]:", json.dumps(s["accepted_q"]))
    json.dump({"bounds": {"dx": list(np.broadcast_to(dx, (4,)).astype(float)), "dy": list(np.broadcast_to(dy, (4,)).astype(float))},
               "tol": TOL, "closed_buffer": CLOSED_BUFFER, "nominal": {o: {k: v for k, v in r.items() if k != "path"}
                                                                        for o, r in nominal.items()},
               "summary": summ}, open(os.path.join(out, "final.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(out, "final_samples.npz"),
                        pts=np.array([r["pts"] for r in res]), order=np.array([r["order"] for r in res]),
                        accepted=np.array([accept(r, nominal[r["order"]], TOL)[0] for r in res]))
    plot_distributions(res, nominal["poles_first"], os.path.join(out, "distributions.png"))
    plot_gallery(res, nominal["poles_first"], os.path.join(out, "gallery.png"))


def stage_bank(out, workers, n, dx, dy, seed=20261130):
    """Draw n displacement sets from U(-dx, dx) x U(-dy, dy) per pole, validate each in BOTH section orders, keep the
    sets accepted in both (accept()), write <out>/zigzag_dx<cm>_dy<cm>.json for st_nav.scenes.sectioned.geometry."""
    if CFG.orders != ("poles_first", "poles_second"):
        raise SystemExit("bank: generated in the 4-section corridor (both section orders); use verify for other corridors")
    rng = np.random.default_rng(seed)
    nominal = {o: evaluate((NOMINAL, o)) for o in ("poles_first", "poles_second")}
    pts = sample(rng, n, dx, dy)
    tasks = [(p, o) for p in pts for o in ("poles_first", "poles_second")]
    t = time.time()
    res = run(tasks, workers)
    print(f"{len(tasks)} validations in {time.time() - t:.0f} s")
    from collections import Counter
    keep, fails, acc_res = [], Counter(), []
    for k in range(n):
        ok = True
        for r in res[2 * k:2 * k + 2]:
            a, fs = accept(r, nominal[r["order"]], TOL)
            ok &= a
            for f in fs:
                fails[f"{r['order']}:{f}"] += 1
        if ok:
            keep.append(k)
            acc_res += res[2 * k:2 * k + 2]
    disp = np.round(pts[keep] - NOMINAL[None], 5)
    dxa, dya = np.broadcast_to(dx, (4,)).astype(float), np.broadcast_to(dy, (4,)).astype(float)
    name = f"zigzag_dx{round(100 * float(dxa.max()))}_dy{round(100 * float(dya.max()))}.json"

    def q(rs, k):
        v = np.array([r[k] for r in rs], float)
        return [round(float(x), 4) for x in np.percentile(v, [0, 5, 50, 95, 100])]
    doc = {"format": "st_nav.pole_jitter_bank/1", "family": "zigzag", "reference_variant": "base",
           "note": "displacements (dx, dy) per pole of the base template, section-centred; other variants of the family "
                   "use the variant's transform of the displacement (mirror: dy -> -dy); drawn uniformly per episode",
           "distribution": {"dx_half_width_m": dxa.tolist(), "dy_half_width_m": dya.tolist(), "seed": seed,
                            "n_candidates": n, "n_accepted": len(keep), "acceptance": round(len(keep) / n, 4)},
           "geometry": geometry_signature(), "nominal_points": NOMINAL.tolist(),
           "acceptance_rules": {"validator": "st_nav.scenes.sectioned.validate: valid, no_straight_traversal, "
                                             "no_lateral_bypass, poles_require_deviation",
                                "bottleneck_floor_m": TOL["bottleneck_floor"],
                                "deviation_band_rel": TOL["deviation_rel"],
                                "blocked_gap_max_m": round(D_ROBOT - CLOSED_BUFFER, 4),
                                "structure": "x order, alternation y1 > y2 < y3 > y4, y1 > 0 > y4",
                                "orders": ["poles_first", "poles_second"]},
           "rejections": dict(fails.most_common()),
           "accepted_metrics_quantiles_0_5_50_95_100": {
               o: {k: q([r for r in acc_res if r["order"] == o], k)
                   for k in ("straight_margin", "bottleneck_margin", "pole_deviation", "pole_extra_length")}
               for o in ("poles_first", "poles_second")},
           "nominal_metrics": {o: {k: nominal[o][k] for k in ("straight_margin", "bottleneck_margin", "pole_deviation",
                                                               "pole_extra_length")} for o in nominal},
           "generated_by": "tools/zigzag_randomization_study.py bank", "displacements": disp.tolist()}
    path = os.path.join(out, name)
    json.dump(doc, open(path, "w"), indent=1)
    print(f"accepted {len(keep)} / {n} ({len(keep) / n:.1%}) -> {path}")
    print("rejections:", dict(fails.most_common()))
    plot_distributions(res, nominal["poles_first"], os.path.join(out, name.replace(".json", "_distributions.png")))
    plot_gallery(res, nominal["poles_first"], os.path.join(out, name.replace(".json", "_gallery.png")))


def stage_verify(out, workers, bank_path):
    """Every entry of a bank, validated with the same acceptance rules in the corridor CFG (every section order of it),
    compared with the nominal of that corridor. Writes <out>/zigzag_jitter_verification.json."""
    bank = json.load(open(bank_path))
    disp = np.asarray(bank["displacements"], float)
    nominal = {o: evaluate((NOMINAL, o)) for o in CFG.orders}
    tasks = [(NOMINAL + d, o) for d in disp for o in CFG.orders]
    t = time.time()
    res = run(tasks, workers)
    print(f"{len(tasks)} validations in {time.time() - t:.0f} s")
    from collections import Counter
    fails, ok = Counter(), 0
    for k in range(len(disp)):
        rs = res[k * len(CFG.orders):(k + 1) * len(CFG.orders)]
        a = [accept(r, nominal[r["order"]], TOL) for r in rs]
        ok += all(x[0] for x in a)
        for r, (_, fs) in zip(rs, a):
            for f in fs:
                fails[f"{r['order']}:{f}"] += 1

    def q(rs, k):
        v = np.array([r[k] for r in rs if r.get(k) is not None], float)
        return [round(float(x), 4) for x in np.percentile(v, [0, 5, 50, 95, 100])]
    doc = {"bank": os.path.relpath(os.path.abspath(bank_path), ROOT), "corridor": geometry_signature(),
           "orders": list(CFG.orders), "entries": len(disp), "accepted": ok, "rejections": dict(fails),
           "acceptance_rules": {"tol": TOL, "blocked_gap_max_m": round(D_ROBOT - CLOSED_BUFFER, 4)},
           "nominal_metrics": {o: {k: nominal[o][k] for k in ("straight_margin", "bottleneck_margin", "pole_deviation",
                                                               "pole_extra_length")} for o in nominal},
           "metrics_quantiles_0_5_50_95_100": {o: {k: q([r for r in res if r["order"] == o], k)
                                                    for k in ("straight_margin", "bottleneck_margin", "pole_deviation",
                                                              "pole_extra_length")} for o in CFG.orders}}
    path = os.path.join(out, "zigzag_jitter_verification.json")
    json.dump(doc, open(path, "w"), indent=1)
    print(f"accepted {ok} / {len(disp)} in the corridor {list(CFG.section_lengths)} -> {path}")
    print("rejections:", dict(fails))


def geometry_signature(cfg: LayoutCfg | None = None) -> dict:
    """Layout parameters the validation depends on (checked when a bank is loaded)."""
    cfg = cfg or CFG
    return {"pole_section_length": cfg.section_lengths[1], "section_lengths": list(cfg.section_lengths),
            "width": cfg.width, "wall_thickness": cfg.wall_thickness,
            "footprint_radius": cfg.footprint_radius, "safety_margin": cfg.safety_margin, "pole_radius": cfg.pole_radius}


# ---------------------------------------------------------------------------------------------------- figures --
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_sweep(rows, nominal, path):
    plt = _plt()
    fig, axs = plt.subplots(2, 4, figsize=(17, 7), sharex=True)
    for i in range(4):
        for a, ax_name in enumerate("xy"):
            ax = axs[a, i]
            rr = sorted([q for q in rows if q["pole"] == i + 1 and q["axis"] == ax_name], key=lambda q: q["d"])
            d = np.array([q["d"] for q in rr]) * 100
            for k, lab in (("straight_margin", "straight traversal margin"), ("bottleneck_margin", "bottleneck margin"),
                           ("bypass_margin", "bypass margin")):
                ax.plot(d, [100 * q[k] if q[k] is not None else np.nan for q in rr], label=lab)
            ax.plot(d, [100 * (D_ROBOT - max(q["gaps"]["P1_left"], q["gaps"]["P4_right"])) for q in rr], "k--",
                    label="blocked-gap reserve (D - gap)")
            acc = np.array([q["accepted"] for q in rr])
            for k in range(len(d)):
                if not acc[k]:
                    ax.axvspan(d[k] - 0.25, d[k] + 0.25, color="red", alpha=0.08, lw=0)
            ax.axhline(0, color="0.5", lw=0.8)
            ax.set_title(f"P{i + 1}: displacement along {ax_name}", fontsize=10)
            ax.grid(alpha=0.3)
            if a == 1:
                ax.set_xlabel("displacement (cm)")
            if i == 0:
                ax.set_ylabel("margin (cm)")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("Zigzag: one pole moved at a time (others nominal). Shaded red: rejected. Straight / bypass margin must "
                 "stay < 0, bottleneck >= 3 cm, blocked-gap reserve >= 1 cm", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_distributions(res, nominal, path):
    plt = _plt()
    first = [r for r in res if r["order"] == "poles_first"]
    ok = [accept(r, nominal, TOL)[0] for r in first]
    acc = [r for r, a in zip(first, ok) if a]
    val = [r for r in first if r["valid"]]
    fig, axs = plt.subplots(2, 3, figsize=(16, 8))
    for ax, k, lab in ((axs[0, 0], "straight_margin", "straight traversal margin (cm), must be < 0"),
                       (axs[0, 1], "bottleneck_margin", "bottleneck margin (cm)"),
                       (axs[0, 2], "pole_deviation", "required lateral deviation (Hausdorff, cm)"),
                       (axs[1, 0], "pole_extra_length", "extra path length due to poles (cm)"),
                       (axs[1, 1], "bypass_margin", "lateral bypass margin (cm), must be < 0")):
        bins = 40
        ax.hist([100 * r[k] for r in val], bins=bins, color="0.75", label=f"all valid samples ({len(val)})")
        ax.hist([100 * r[k] for r in acc], bins=bins, color="#1f6fd1", alpha=0.8, label=f"accepted ({len(acc)})")
        ax.axvline(100 * nominal[k], color="#c2410c", lw=2, label="nominal")
        ax.set_title(lab, fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    ax = axs[1, 2]
    g = np.array([[r["gaps"]["P1_left"], r["gaps"]["P4_right"]] for r in acc]).ravel() * 100
    ax.hist(g, bins=30, color="#1f6fd1")
    ax.axvline(100 * D_ROBOT, color="k", ls="--", label="robot diameter (35.4 cm)")
    ax.axvline(100 * nominal["gaps"]["P1_left"], color="#c2410c", lw=2, label="nominal")
    ax.set_title("blocked passages (P1-left, P4-right) physical gap, accepted (cm)", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.suptitle("Zigzag randomization, poles-first, Monte Carlo", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def draw_section(ax, r, title, color="#1f6fd1"):
    from matplotlib.patches import Circle, Rectangle
    xc = pole_section_center(CFG, r["order"])
    hw, th = CFG.width / 2, CFG.wall_thickness
    x0, x1 = xc - 1.1, xc + 1.1
    ax.add_patch(Rectangle((x0 - 0.3, hw), x1 - x0 + 0.6, th, color="#3a3f47"))
    ax.add_patch(Rectangle((x0 - 0.3, -hw - th), x1 - x0 + 0.6, th, color="#3a3f47"))
    for k, (px, py) in enumerate(NOMINAL):
        ax.add_patch(Circle((xc + px, py), CFG.pole_radius, fill=False, ls=":", color="0.5", lw=0.8))
    for k, (px, py) in enumerate(r["pts"]):
        ax.add_patch(Circle((xc + px, py), CFG.pole_inflated_radius, color="#e8a0a0", alpha=0.35, lw=0))
        ax.add_patch(Circle((xc + px, py), CFG.pole_radius, color="k"))
        ax.text(xc + px, py + 0.06, f"P{k + 1}", fontsize=6, ha="center")
    for k, (y, nm) in enumerate(((hw - CFG.effective_radius, ""), (-hw + CFG.effective_radius, ""))):
        ax.axhline(y, color="#e8a0a0", lw=0.8, ls="--")
    if r.get("path"):
        p = np.array(r["path"])
        ax.plot(p[:, 0], p[:, 1], "-", color=color, lw=1.4)
    for x in (x0, x1):
        ax.axvline(x, color="0.6", ls=":", lw=0.8)
    ax.set_xlim(x0 - 0.3, x1 + 0.3)
    ax.set_ylim(-hw - th, hw + th)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=7.5)


def plot_gallery(res, nominal, path, k=11):
    plt = _plt()
    first = [r for r in res if r["order"] == "poles_first"]
    acc = [r for r in first if accept(r, nominal, TOL)[0]]
    rej = [(r, accept(r, nominal, TOL)[1]) for r in first if not accept(r, nominal, TOL)[0]]
    rng = np.random.default_rng(0)
    pick = [acc[i] for i in rng.choice(len(acc), min(k, len(acc)), replace=False)]
    seen, rpick = set(), []
    for r, fs in rej:                        # one example per rejection reason
        key = fs[0]
        if key not in seen:
            seen.add(key)
            rpick.append((r, fs))
    panels = [(nominal, "NOMINAL zigzag-base", "#c2410c")]
    for r in pick:
        panels.append((r, f"accepted: dev {100 * r['pole_deviation']:.0f} cm, bottleneck {100 * r['bottleneck_margin']:+.1f} cm, "
                          f"straight {100 * r['straight_margin']:+.1f} cm, route {r['route']}", "#1f6fd1"))
    for r, fs in rpick[:4]:
        panels.append((r, "REJECTED: " + ", ".join(fs), "#d62728"))
    cols = 2
    rows = math.ceil(len(panels) / cols)
    fig, axs = plt.subplots(rows, cols, figsize=(14, 2.0 * rows))
    for ax, (r, t, c) in zip(axs.ravel(), panels):
        draw_section(ax, r, t, c)
    for ax in axs.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle("Pole section (poles-first). Dotted circles: nominal pole positions. Pink: poles inflated by R = 0.227 m "
                 "(robot centre must stay outside); dashed: wall inflation. Line: shortest path.", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("sweep", "grid", "final", "bank", "verify"))
    ap.add_argument("--bank", default=None, help="verify: bank file")
    ap.add_argument("--section_lengths", type=float, nargs="+", default=None,
                    help="corridor (3 or 4 sections); default LayoutCfg (4-section, the bank's corridor)")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--workers", type=int, default=min(200, os.cpu_count() or 1))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--dx", type=float, nargs="+", default=[0.05], help="final: half-width(s), 1 or 4 values")
    ap.add_argument("--dy", type=float, nargs="+", default=[0.02], help="final: half-width(s), 1 or 4 values")
    a = ap.parse_args()
    global CFG
    if a.section_lengths:
        CFG = LayoutCfg(section_lengths=tuple(a.section_lengths))
    os.makedirs(a.out, exist_ok=True)
    if a.stage == "sweep":
        stage_sweep(a.out, a.workers)
    elif a.stage == "grid":
        stage_grid(a.out, a.workers, a.n or 1000)
    elif a.stage == "verify":
        stage_verify(a.out, a.workers, a.bank)
    elif a.stage == "bank":
        stage_bank(a.out, a.workers, a.n or 1200, np.array(a.dx), np.array(a.dy))
    else:
        stage_final(a.out, a.workers, a.n or 10000, np.array(a.dx), np.array(a.dy))


if __name__ == "__main__":
    main()
