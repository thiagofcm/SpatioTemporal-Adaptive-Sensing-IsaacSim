"""Rebuild the evaluation summaries from the stored per-episode tables (no simulation) with the project aggregation
convention (2026-12-02): every navigation / sensing performance metric over the successful episodes only, success rate
and outcome counts over all episodes (AdaptiveSensing/evaluation/{temporal,spatiotemporal}/metrics.py).

For every evaluation folder (one with episodes.csv) of each protocol folder:
    episodes.csv                               read only (never modified)
    summary.json["summary"]                    replaced by the rebuilt row; "summary_aggregation" added
    <protocol>/summary.csv                     rebuilt from all evaluation folders (same columns, same sort)
Previous files are copied once to <eval>/legacy_v2/summary.json and <protocol>/legacy_v2/summary.csv (never
overwritten). Table kind from the episode columns: section_frame_count -> STS02 (summarize_adaptive), acq_<section>
-> STS01 (summarize; section rates from hz_<section>, config from the previous summary row), else temporal (summarize).
Checks: unchanged columns (success, counts, FSE, mean_fps, section tuples, settings) must equal the previous values;
changed columns are reported.

    python AdaptiveSensing/scripts/regenerate_summaries.py <protocol dir> [...]
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from AdaptiveSensing.evaluation.spatiotemporal import metrics as SM  # noqa: E402
from AdaptiveSensing.evaluation.temporal import metrics as TM  # noqa: E402

AGGREGATION = ("performance metrics (mean_fps, frame count / FSE, returns, n_steps, goal distance, distance travelled, "
               "section metrics) over the successful episodes only; success_rate, n_episodes and outcome counts over "
               "all episodes (convention of 2026-12-02; previous summary in legacy_v2/)")
UNCHANGED = ("n_episodes", "success_rate", "n_success", "n_collision", "n_timeout", "mean_frame_count", "std_frame_count",
             "policy_type", "frame_cost", "budget", "section_mean_fps", "section_mean_frame_count", "mean_fse_success",
             "config", "hz_left", "hz_center", "hz_right")


def keep_once(src, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, os.path.basename(src))
    if not os.path.exists(dst) and os.path.exists(src):
        shutil.copy2(src, dst)


def same(a, b):
    """Equality of two summary values as written in a csv (floats to rounding, NaN == NaN, strings exact)."""
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
    if math.isnan(fa) or math.isnan(fb):
        return math.isnan(fa) and math.isnan(fb)
    return abs(fa - fb) <= 1e-9 * max(1.0, abs(fa))


def rebuild(proto):
    proto = os.path.abspath(proto)
    old_rows = {r["run_name"]: r for r in csv.DictReader(open(os.path.join(proto, "summary.csv")))}
    dirs = sorted(d for d in os.listdir(proto) if os.path.isfile(os.path.join(proto, d, "episodes.csv")))
    keep_once(os.path.join(proto, "summary.csv"), os.path.join(proto, "legacy_v2"))
    new_rows, fields, report = [], None, {"evaluations": len(dirs), "unchanged_violations": [], "changed": {}}
    for d in dirs:
        ed = os.path.join(proto, d)
        rows = list(csv.DictReader(open(os.path.join(ed, "episodes.csv"))))
        cols = rows[0].keys()
        if "section_frame_count" in cols:
            s, f = SM.summarize_adaptive(rows, d), SM.ADAPTIVE_SUMMARY_FIELDS
        elif "acq_left" in cols or any(c.startswith("acq_") for c in cols):
            names = [c[3:] for c in cols if c.startswith("hz_")]
            hz = [float(rows[0][f"hz_{n}"]) for n in names]
            hz = [int(h) if h == int(h) else h for h in hz]
            s, f = SM.summarize(rows, d, names, hz, old_rows.get(d, {}).get("config", "")), SM.summary_fields(names)
        else:
            s, f = TM.summarize(rows, d), TM.SUMMARY_FIELDS
        fields = fields or f
        old = old_rows.get(d)
        if old is None:
            report["unchanged_violations"].append((d, "not in the previous summary.csv"))
        else:
            for k in UNCHANGED:
                if k in s and k in old and not same(s[k], old[k]):
                    report["unchanged_violations"].append((d, k, old[k], s[k]))
            if not same(s["mean_fps"], old["mean_fps"]):
                ok_nan = math.isnan(float(s["mean_fps"])) and s["n_success"] == 0      # fixed configuration, no success
                if not ok_nan:
                    report["unchanged_violations"].append((d, "mean_fps", old["mean_fps"], s["mean_fps"]))
                report["changed"].setdefault("mean_fps (no successful episode -> NaN)", []).append(d)
            for k in s:
                if k in old and k not in UNCHANGED and k != "mean_fps" and not same(s[k], old[k]):
                    report["changed"].setdefault(k, []).append(d)
        sj = os.path.join(ed, "summary.json")
        if os.path.exists(sj):
            keep_once(sj, os.path.join(ed, "legacy_v2"))
            js = json.load(open(sj))
            js["summary"] = s
            js["summary_aggregation"] = AGGREGATION
            json.dump(js, open(sj, "w"), indent=1)
        new_rows.append(s)
    new_rows.sort(key=lambda r: (math.isnan(float(r["mean_fps"])), float(r["mean_fps"]) if not math.isnan(float(r["mean_fps"])) else 0.0,
                                 str(r.get("config", r["run_name"]))))
    tmp = os.path.join(proto, "summary.csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(new_rows)
    os.replace(tmp, os.path.join(proto, "summary.csv"))
    report["changed"] = {k: len(v) for k, v in report["changed"].items()}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("protocol_dirs", nargs="+")
    a = p.parse_args()
    out = {os.path.relpath(os.path.abspath(d), ROOT): rebuild(d) for d in a.protocol_dirs}
    print(json.dumps(out, indent=1, default=str))
