"""STS02 validation: an STS02 evaluation with forced constant section rates (scripts/spatiotemporal/evaluate_adaptive.py
--force_sections fL fC fR, i.e. the training wrapper SpatiotemporalSensing with constant actions) must reproduce the
STS01 fixed-section evaluation of the same rates episode by episode (offline, csv only):

    python tests/sim/sts02_vs_sts01.py <sts02 forced run dir> [<sts01 run dir>]   (default: the stored STS01 run)

Compared: every reference-schema column of episodes.csv (seed, policy_type, fixed_fps, mean_fps, outcome, collision
type, steps, returns, FSE, distances, final pose, start, goal; frame_cost / budget / adaptive_return only when the two
runs used the same values) and the STS02 section_frame_count tuple against STS01's acq_<section> columns.
Prints a JSON report; exit code 0 = identical.
"""
import ast
import csv
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STS01 = os.path.join(ROOT, "AdaptiveSensing/eval/spatiotemporal/STS01_chase-ob1ob2_fixed-sections-nav05/ref_chase_c10")
sys.path.insert(0, ROOT)
from AdaptiveSensing.evaluation.spatiotemporal import metrics as M  # noqa: E402


def main():
    a = os.path.abspath(sys.argv[1])
    cfg = json.load(open(os.path.join(a, "run_config.json")))
    hz = cfg["settings"]["force_sections"]
    names = cfg["sensing"]["section_tuple_order"]
    tag = "sections" + "-".join(f"{h:g}" for h in hz) + "Hz"
    b = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else next(
        os.path.join(STS01, x) for x in sorted(os.listdir(STS01)) if x.endswith("_" + tag))
    ra, rb = list(csv.DictReader(open(os.path.join(a, "episodes.csv")))), list(csv.DictReader(open(os.path.join(b, "episodes.csv"))))
    assert len(ra) == len(rb), "different episode counts"
    same_cost = ra[0]["frame_cost"] == rb[0]["frame_cost"] and ra[0]["budget"] == rb[0]["budget"]
    cols = [c for c in M.EPISODE_FIELDS if same_cost or c not in ("frame_cost", "budget", "adaptive_return")]
    rep = {"sts02": os.path.relpath(a, ROOT), "sts01": os.path.relpath(b, ROOT), "section_hz": hz, "episodes": len(ra),
           "columns_compared": cols, "episodes_csv_mismatch": {}, "section_frame_count_mismatch": []}
    for col in cols:
        bad = [i for i, (x, y) in enumerate(zip(ra, rb)) if x[col] != y[col]]
        if bad:
            rep["episodes_csv_mismatch"][col] = bad[:20]
    for i, (x, y) in enumerate(zip(ra, rb)):
        if list(ast.literal_eval(x["section_frame_count"])) != [int(y[f"acq_{nm}"]) for nm in names]:
            rep["section_frame_count_mismatch"].append(i)
    rep["success_sts02_sts01"] = [sum(r["success"] == "True" for r in ra) / len(ra),
                                  sum(r["success"] == "True" for r in rb) / len(rb)]
    rep["identical"] = not rep["episodes_csv_mismatch"] and not rep["section_frame_count_mismatch"]
    print(json.dumps(rep, indent=1))
    sys.exit(0 if rep["identical"] else 1)


if __name__ == "__main__":
    main()
