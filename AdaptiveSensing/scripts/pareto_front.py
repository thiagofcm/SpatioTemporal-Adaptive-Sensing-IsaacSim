"""Pareto fronts of the sensing evaluations (no simulation): two objectives, read from the protocol's summary.csv row
of each evaluation (and cross-checked against its episodes.csv),
    success_rate      maximize, over all evaluated episodes
    mean_frame_count  minimize, mean episode frame count over the SUCCESSFUL episodes only (frame consumption per
                      episode), in full-scan equivalents (FSE: a full scan = 1; a section scan = its share of the rays;
                      reset scan included; the temporal families' frame count is the number of full scans, i.e. FSE).
                      Not mean_fps.
A point is non-dominated if no other point of the same family has success_rate >= and mean_frame_count <= with at
least one strict; points with identical objectives are all kept. Evaluations without successful episodes have an
undefined mean_frame_count (NaN): they are reported (status no_success) and take no part in the front. Each family is
analysed on its own.

Families: one protocol folder each, e.g.
    TMP01  AdaptiveSensing/eval/temporal/TMP01_chase-ob1ob2_fixed-rate-nav05/ref_chase_c10           (fixed rate)
    TMP02  AdaptiveSensing/eval/temporal/TMP02_chase-ob1ob2_adaptive-nav05/ref_chase_c10             (TA)
    STS01  AdaptiveSensing/eval/spatiotemporal/STS01_chase-ob1ob2_fixed-sections-nav05/ref_chase_c10 (fixed sections)
    STS02  AdaptiveSensing/eval/spatiotemporal/STS02_chase-ob1ob2_adaptive-nav05/ref_chase_c10       (STA)
Output per family: <experiment folder>/pareto_optimal.csv = the protocol's summary.csv restricted to the non-dominated
evaluations: the same header and the same lines, copied byte for byte in their original order (the experiment folder is
the protocol folder's parent; summary.csv itself is not modified). The full point list with its status is printed on
the console (or written with --all_points <csv>).

    python AdaptiveSensing/scripts/pareto_front.py --preset TA STA            # or TMP01 TMP02 STS01 STS02 / all
    python AdaptiveSensing/scripts/pareto_front.py --family <protocol dir> [--filter <regex>] [--name <label>]
Presets filter the adaptive families to their final checkpoint (model_00763); --filter overrides (regex on the
evaluation folder name).
"""
import argparse
import csv
import json
import math
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
E = "AdaptiveSensing/eval"
PRESETS = {"TMP01": (f"{E}/temporal/TMP01_chase-ob1ob2_fixed-rate-nav05/ref_chase_c10", None),
           "TMP02": (f"{E}/temporal/TMP02_chase-ob1ob2_adaptive-nav05/ref_chase_c10", r"_model_00763$"),
           "STS01": (f"{E}/spatiotemporal/STS01_chase-ob1ob2_fixed-sections-nav05/ref_chase_c10", None),
           "STS02": (f"{E}/spatiotemporal/STS02_chase-ob1ob2_adaptive-nav05/ref_chase_c10", r"_model_00763$")}
ALIASES = {"TA": ["TMP02"], "STA": ["STS02"], "all": ["TMP01", "TMP02", "STS01", "STS02"]}
FIELDS = ["family", "protocol", "policy_type", "operating_point", "frame_cost", "fixed_configuration",
          "sensing_checkpoint", "nav_checkpoint", "evaluation_dir", "n_episodes", "n_success", "success_rate",
          "mean_frame_count", "fse_unit"]


def rel(p):
    return os.path.relpath(os.path.abspath(p), ROOT) if p else ""


def point(eval_dir, family, protocol):
    rows = list(csv.DictReader(open(os.path.join(eval_dir, "episodes.csv"))))
    succ = [float(r["episode_frame_count"]) for r in rows if str(r["success"]) == "True"]
    rc = json.load(open(os.path.join(eval_dir, "run_config.json"))) if os.path.exists(os.path.join(eval_dir, "run_config.json")) else {}
    ptype = rows[0]["policy_type"]
    cols = rows[0].keys()
    if ptype == "adaptive":
        fc = float(rows[0]["frame_cost"])
        op, fixed = f"frame_cost={fc:g}", ""
        sens_ck = (rc.get("sensing") or {}).get("checkpoint", "")
        nav_ck = rc.get("nav_checkpoint", "")
    else:
        fc = ""
        hz = [(c[3:], float(rows[0][c])) for c in cols if c.startswith("hz_")]
        if hz:                                                             # fixed sections (STS01)
            fixed = "sections " + "/".join(f"{h:g}" for _, h in hz) + " Hz (" + "/".join(n for n, _ in hz) + ")"
        else:                                                              # fixed rate (TMP01)
            fixed = f"{float(rows[0]['fixed_fps']):g} Hz"
        op = fixed
        sens_ck = "none (fixed sensing configuration)"
        nav_ck = rc.get("checkpoint", rc.get("nav_checkpoint", ""))
    n = len(rows)
    return {"family": family, "protocol": protocol, "policy_type": ptype, "operating_point": op, "frame_cost": fc,
            "fixed_configuration": fixed, "sensing_checkpoint": rel(sens_ck) if sens_ck and not sens_ck.startswith("none") else sens_ck,
            "nav_checkpoint": rel(nav_ck), "evaluation_dir": rel(eval_dir), "n_episodes": n, "n_success": len(succ),
            "success_rate": len(succ) / n, "mean_frame_count": (sum(succ) / len(succ)) if succ else math.nan,
            "fse_unit": "full-scan equivalents per successful episode (reset scan incl.)"}


def front(points):
    """Non-dominated points (max success_rate, min mean_frame_count) among those with a defined mean_frame_count; ties
    all kept."""
    ok = [p for p in points if not math.isnan(p["mean_frame_count"])]
    nd = []
    for a in ok:
        dom = any(b["success_rate"] >= a["success_rate"] and b["mean_frame_count"] <= a["mean_frame_count"]
                  and (b["success_rate"] > a["success_rate"] or b["mean_frame_count"] < a["mean_frame_count"]) for b in ok)
        if not dom:
            nd.append(a)
    return sorted(nd, key=lambda p: (p["mean_frame_count"], -p["success_rate"]))


def objectives_from_summary(proto, pts):
    """Set success_rate / mean_frame_count of every point from its summary.csv row (the objectives), after checking them
    against the values recomputed from episodes.csv."""
    rows = {r["run_name"]: r for r in csv.DictReader(open(os.path.join(proto, "summary.csv")))}
    for p in pts:
        name = os.path.basename(p["evaluation_dir"])
        if name not in rows:
            raise SystemExit(f"{proto}/summary.csv: no row for {name}")
        sr, fc = float(rows[name]["success_rate"]), float(rows[name]["mean_frame_count"])
        same_fc = (math.isnan(fc) and math.isnan(p["mean_frame_count"])) or abs(fc - p["mean_frame_count"]) <= 1e-9 * max(1.0, abs(fc))
        if abs(sr - p["success_rate"]) > 1e-12 or not same_fc:
            raise SystemExit(f"{name}: summary.csv (success_rate {sr}, mean_frame_count {fc}) differs from episodes.csv "
                             f"({p['success_rate']}, {p['mean_frame_count']}); regenerate the summaries first")
        p["success_rate"], p["mean_frame_count"] = sr, fc


def analyse(proto, regex, name):
    proto = os.path.abspath(proto)
    exp_dir = os.path.dirname(proto)
    family = name or os.path.basename(exp_dir)
    dirs = sorted(d for d in os.listdir(proto) if os.path.isfile(os.path.join(proto, d, "episodes.csv"))
                  and (regex is None or re.search(regex, d)))
    pts = [point(os.path.join(proto, d), family, os.path.basename(proto)) for d in dirs]
    objectives_from_summary(proto, pts)
    nd = front(pts)
    ids = {id(p) for p in nd}
    for p in pts:
        p["status"] = "no_success" if math.isnan(p["mean_frame_count"]) else ("non_dominated" if id(p) in ids else "dominated")
    out = os.path.join(exp_dir, "pareto_optimal.csv")
    write_subset(os.path.join(proto, "summary.csv"), out, {os.path.basename(p["evaluation_dir"]) for p in nd})
    return family, pts, nd, out


def write_subset(summary_csv, out, run_names):
    """Copy the header and the lines of summary_csv whose run_name is in run_names, unchanged and in order."""
    with open(summary_csv, newline="") as fh:
        lines = fh.read().splitlines(keepends=True)
    keep = [lines[0]]
    found = set()
    for line in lines[1:]:
        if not line.strip():
            continue
        name = next(csv.reader([line]))[0]
        if name in run_names:
            keep.append(line)
            found.add(name)
    missing = set(run_names) - found
    if missing:
        raise SystemExit(f"{summary_csv}: no summary row for {sorted(missing)}")
    with open(out, "w", newline="") as fh:
        fh.writelines(keep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", nargs="*", default=[], help="TMP01 TMP02 STS01 STS02, or TA / STA / all")
    ap.add_argument("--family", action="append", default=[], help="protocol folder of a family (repeatable)")
    ap.add_argument("--filter", default=None, help="regex on evaluation folder names (overrides the preset filter)")
    ap.add_argument("--name", action="append", default=[], help="labels for --family (same order)")
    ap.add_argument("--all_points", default=None, help="also write every evaluated point with its status to this csv")
    a = ap.parse_args()
    jobs = []
    for pr in a.preset:
        for k in ALIASES.get(pr, [pr]):
            d, rx = PRESETS[k]
            jobs.append((os.path.join(ROOT, d), a.filter if a.filter is not None else rx, None))
    for i, d in enumerate(a.family):
        jobs.append((d, a.filter, a.name[i] if i < len(a.name) else None))
    if not jobs:
        ap.error("give --preset and / or --family")
    allp = []
    for proto, rx, nm in jobs:
        family, pts, nd, out = analyse(proto, rx, nm)
        allp += pts
        print(f"\n== {family}  ({len(pts)} evaluations, filter {rx!r}; {sum(p['status'] == 'no_success' for p in pts)} without "
              f"successful episodes) -> {rel(out)}")
        print(f"   {'operating point':42s} {'success':>8s} {'frames':>9s}  status   (frames = mean_frame_count, FSE)")
        for p in sorted(pts, key=lambda p: (math.isnan(p["mean_frame_count"]), p["mean_frame_count"] if not math.isnan(p["mean_frame_count"]) else 0)):
            fse = "undefined" if math.isnan(p["mean_frame_count"]) else f"{p['mean_frame_count']:.2f}"
            mark = "*" if p["status"] == "non_dominated" else " "
            print(f" {mark} {p['operating_point']:42s} {p['success_rate']:8.2f} {fse:>9s}  {p['status']}")
    if a.all_points:
        with open(a.all_points, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS + ["status"])
            w.writeheader()
            for p in allp:
                w.writerow({k: (round(p[k], 6) if isinstance(p[k], float) else p[k]) for k in FIELDS + ["status"]})
