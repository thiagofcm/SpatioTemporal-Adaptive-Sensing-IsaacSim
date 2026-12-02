"""AdaptiveSensing/scripts/pareto_front.py: dominance, ties, evaluations without successes (Kit-free)."""
import importlib.util
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_spec = importlib.util.spec_from_file_location("pareto_front", os.path.join(ROOT, "AdaptiveSensing", "scripts", "pareto_front.py"))
PF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PF)


def P(name, s, f):
    return {"operating_point": name, "success_rate": s, "mean_frame_count": f}


def names(pts):
    return sorted(p["operating_point"] for p in pts)


def test_dominance_and_ties():
    pts = [P("a", 0.80, 33.0), P("b", 0.76, 32.0), P("c", 0.81, 45.0), P("d", 0.80, 39.0),   # d dominated by a
           P("e", 0.76, 37.0),                                                               # e dominated by a
           P("a_tie", 0.80, 33.0)]                                                           # identical to a: kept
    assert names(PF.front(pts)) == ["a", "a_tie", "b", "c"]


def test_no_success_excluded():
    pts = [P("z", 0.0, math.nan), P("a", 0.5, 20.0), P("b", 0.0, math.nan)]
    nd = PF.front(pts)
    assert names(nd) == ["a"]
    assert PF.front([P("z", 0.0, math.nan)]) == []


def test_equal_success_lower_fse_dominates_and_vice_versa():
    assert names(PF.front([P("a", 0.7, 30.0), P("b", 0.7, 31.0)])) == ["a"]
    assert names(PF.front([P("a", 0.7, 30.0), P("b", 0.71, 30.0)])) == ["b"]


def _protocol(tmp_path, runs):
    """Protocol folder with episodes.csv per run and a summary.csv (rows in summary order = mean_fps order)."""
    import csv
    proto = tmp_path / "EXP" / "ref"
    proto.mkdir(parents=True)
    summ = []
    for name, succ, frames, fps in runs:
        d = proto / name
        d.mkdir()
        with open(d / "episodes.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["episode", "policy_type", "frame_cost", "success", "episode_frame_count"])
            w.writeheader()
            for i, (ok, fr) in enumerate(zip(succ, frames)):
                w.writerow({"episode": i, "policy_type": "adaptive", "frame_cost": 0.1, "success": str(ok), "episode_frame_count": fr})
        s_fr = [fr for ok, fr in zip(succ, frames) if ok]
        summ.append({"run_name": name, "mean_fps": fps, "success_rate": sum(succ) / len(succ),
                     "mean_frame_count": (sum(s_fr) / len(s_fr)) if s_fr else float("nan"), "section_mean_fps": "(1.0, 2.0, 3.0)"})
    summ.sort(key=lambda r: r["mean_fps"])
    with open(proto / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    return proto


def test_front_uses_mean_frame_count_not_mean_fps_and_copies_summary_rows(tmp_path):
    # a: success 0.5, frames 20, fps 2.0 | b: success 0.5, frames 30, fps 1.0 (lower fps, more frames) -> b dominated
    # c: success 1.0, frames 40, fps 3.0 -> non-dominated | z: no success -> excluded
    proto = _protocol(tmp_path, [("a", [True, False], [20, 5], 2.0), ("b", [True, False], [30, 5], 1.0),
                                 ("c", [True, True], [40, 40], 3.0), ("z", [False, False], [3, 3], 0.5)])
    family, pts, nd, out = PF.analyse(str(proto), None, None)
    assert sorted(p["evaluation_dir"].split("/")[-1] for p in nd) == ["a", "c"]
    assert {p["evaluation_dir"].split("/")[-1]: p["status"] for p in pts}["z"] == "no_success"
    S = open(proto / "summary.csv").read().splitlines()
    O = open(out).read().splitlines()
    assert O[0] == S[0] and O[1:] == [line for line in S[1:] if line.split(",")[0] in ("a", "c")]
