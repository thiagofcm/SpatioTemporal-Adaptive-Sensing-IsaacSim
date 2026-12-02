"""DES02 prototype (scratchpad only): independent uniform pole placement + rejection sampling, constraints C1-C7.
Uses the repository's geometry / configuration-space code read-only."""
import argparse
import csv
import json
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = "/md127/home/UFAD/tcuevasmestanza/isaac_lab/spatiotemporal_sensing"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))
from Navigation.evaluation.sectioned_protocol import SEC3P_LAYOUT  # noqa: E402
from st_nav.scenes.sectioned import cspace as CS  # noqa: E402
from st_nav.scenes.sectioned.config import LayoutCfg  # noqa: E402
from st_nav.scenes.sectioned.geometry import build_geometry, enumerate_keys, load_jitter_bank  # noqa: E402
from st_nav.scenes.sectioned.templates import variants  # noqa: E402
from st_nav.scenes.sectioned.validate import _obstacles, straight_traversal  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=20000)
p.add_argument("--workers", type=int, default=120)
p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
args = p.parse_args()

CFG = LayoutCfg(**SEC3P_LAYOUT)
KEY = enumerate_keys(CFG)[0]
CX = 3.5
R, PR, FOOT = CFG.effective_radius, CFG.pole_radius, CFG.footprint_radius      # 0.227, 0.04, 0.177
RHO = R + PR
SX0, SX1 = 2.4, 4.6
EXT = (1.4, 5.6, -0.75, 0.75)
A_PT, B_PT = (1.5, 0.0), (5.5, 0.0)
BOUNDS = {"B1": 0.68, "B2": 0.41}      # |y| of the pole centre: fabrication bound (validator) / existing zigzag envelope
PSTART_MIN = 0.25
BOTTLENECK_MIN = 0.03
STATIONS = (2.7, 3.5, 4.3)


def sample(bound, i):
    rng = np.random.default_rng([20261203, int(bound * 100), i])
    return np.stack([rng.uniform(SX0 + PR, SX1 - PR, 4), rng.uniform(-bound, bound, 4)], 1)


def geometry(pts):
    return build_geometry(KEY, CFG, np.asarray(pts) - [CX, 0.0])


def route_word(path, poles):
    w = ""
    for px, py in poles[np.argsort(poles[:, 0])]:
        k = int(np.clip(np.searchsorted(path[:, 0], px), 1, len(path) - 1))
        a, b = path[k - 1], path[k]
        y = a[1] + (b[1] - a[1]) * (px - a[0]) / (b[0] - a[0]) if b[0] != a[0] else a[1]
        w += "L" if y > py else "R"
    return w


BAND = CFG.width / 2 - R                                         # 0.523: robot-centre lateral bound


def straight_exact(pts, x0, x1, dy=0.005):
    """Best straight robot-centre segment from x = x0 to x = x1 (entry / exit lateral positions on a dy grid over the
    band |y| <= BAND): margin = min over poles of (distance from the pole centre to the segment) - (R + pole radius).
    Exact for each segment (point-segment distance); walls need no test (the band is convex). >= 0: a straight path."""
    ys = np.arange(-BAND, BAND + 1e-9, dy)
    Ya, Yb = np.meshgrid(ys, ys, indexing="ij")
    ax, bx = x0, x1
    m = np.full(Ya.shape, np.inf)
    for px, py in np.asarray(pts):
        vx, vy = bx - ax, Yb - Ya
        t = np.clip(((px - ax) * vx + (py - Ya) * vy) / (vx * vx + vy * vy), 0.0, 1.0)
        d = np.hypot(ax + t * vx - px, Ya + t * vy - py)
        m = np.minimum(m, d - RHO)
    k = np.unravel_index(int(np.argmax(m)), m.shape)
    return float(m[k]), [float(ys[k[0]]), float(ys[k[1]])]


def evaluate(pts, full=False):
    pts = np.asarray(pts, float)
    out = {"pts": pts.round(4).tolist()}
    d = np.hypot(*(pts[:, None] - pts[None]).transpose(2, 0, 1))[np.triu_indices(4, 1)]
    out["pole_gap_min"] = float(d.min() - 2 * PR)
    out["wall_gap_min"] = float(0.75 - np.abs(pts[:, 1]).max() - PR)
    out["C1"] = bool(((pts[:, 0] - PR >= SX0 - 1e-9) & (pts[:, 0] + PR <= SX1 + 1e-9)).all())
    out["C2"] = bool(out["pole_gap_min"] > 0 and out["wall_gap_min"] >= CFG.fabrication_min_gap - 1e-9)
    if not out["C2"] and not full:
        return out
    g = geometry(pts)
    obs = _obstacles(g)
    # C6 first (cheapest selective test); a straight line through the whole section also crosses the pole-zone window,
    # so C6_zone implies C6_section
    zx0, zx1 = float(pts[:, 0].min() - RHO), float(pts[:, 0].max() + RHO)
    ms, bs = straight_exact(pts, SX0, SX1)
    out["straight_section_margin"], out["straight_section_best"] = ms, bs
    out["C6_section"] = bool(ms < 0)
    out["zone"] = [zx0, zx1]
    if out["C6_section"] or full:
        mz, bz = straight_exact(pts, zx0, zx1)
        out["straight_zone_margin"], out["straight_zone_best"] = mz, bz
        ya = np.arange(-BAND, BAND + 1e-9, 0.0025)
        out["axial_lane"] = bool((np.min([np.abs(ya - py) for _, py in pts], 0) >= RHO).any())
        out["C6_zone"] = bool(mz < 0)
        if full:
            stz = straight_traversal(obs, CFG, zx0, zx1)
            out["validator_straight_zone_margin"] = stz["straight_margin"]
    else:
        out["C6_zone"] = False
    if not out["C6_section"] and not full:
        return out
    grid = CS.CGrid(obs, R, EXT, CFG.grid_resolution)
    free = grid.free()
    lab, _ = ndimage.label(free, structure=np.ones((3, 3), bool))
    la, lb = lab[grid.cell(A_PT)], lab[grid.cell(B_PT)]
    out["connected"] = bool(la > 0 and la == lb)
    out["bottleneck"] = float(grid.bottleneck(SX0, SX1) - R) if out["connected"] else -1.0
    out["C3"] = bool(out["connected"] and out["bottleneck"] >= BOTTLENECK_MIN)
    xs, ys = np.arange(SX0 + 0.01, SX1, 0.02), np.arange(-0.45, 0.4501, 0.02)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel()], 1)
    ok = obs.clearance(P) - FOOT >= CFG.start_min_clearance
    comp = np.array([lab[grid.cell(q)] for q in P])
    conn = (comp == la) & (la > 0)
    out["pstart_frac"] = float((ok & conn).mean())
    out["pocket"] = bool((ok & ~conn).any())
    out["C4"] = bool(out["connected"] and out["pstart_frac"] >= PSTART_MIN and not out["pocket"])
    if full:
        out["free"], out["P"], out["ok"], out["conn"] = free, P, ok, conn
    base = out["C1"] and out["C2"] and out["C3"] and out["C4"]
    out["accept_zone"] = bool(base and out["C6_zone"])
    out["accept_section"] = bool(base and out["C6_section"])
    if (out["connected"] and (base or full)):
        path, length = grid.shortest_path(A_PT, B_PT, CFG.segment_step)
        q = CS.resample(path, 0.02)
        out["path"] = q.round(4).tolist()
        out["path_len"] = float(length)
        out["word"] = route_word(path, pts)
        out["station_y"] = [float(np.interp(s, q[:, 0], q[:, 1])) for s in STATIONS]
    return out


def task(t):
    kind, i = t
    if kind in BOUNDS:
        r = evaluate(sample(BOUNDS[kind], i))
    else:
        r = evaluate(BANKS[kind][i])
    r["kind"], r["i"] = kind, i
    return r


def bank_layouts():
    bank = load_jitter_bank(CFG)["disp"]
    nom = np.asarray(variants("zigzag")["base"])
    base = [nom + d + [CX, 0.0] for d in bank]
    mir = [q * [1, -1] + [0, 0] for q in base]
    return {"zigzag": [q.tolist() for q in base], "zigzag+mirror": [q.tolist() for q in base] + [q.tolist() for q in mir]}


BANKS = bank_layouts()


# --------------------------------------------------------------------------------------------- population --
def coverage(paths, layouts):
    L = np.asarray(layouts)                                    # (M, 4, 2)
    out = np.zeros((len(paths), len(L)), bool)
    for i, q in enumerate(paths):
        q = np.asarray(q)
        d = np.hypot(q[None, :, None, 0] - L[:, None, :, 0], q[None, :, None, 1] - L[:, None, :, 1]).min((1, 2))
        out[i] = d - PR >= R
    return out


def greedy_cover(C, targets=(0.5, 0.8, 0.9, 0.95)):
    covered = np.zeros(C.shape[1], bool)
    curve, res = [], {}
    while covered.mean() < max(targets):
        gain = (C & ~covered).sum(1)
        if gain.max() == 0:
            break
        covered |= C[int(np.argmax(gain))]
        curve.append(float(covered.mean()))
    for t in targets:
        k = next((j + 1 for j, c in enumerate(curve) if c >= t), None)
        res[f"{int(100 * t)}%"] = k
    return res, curve


def entropy(xs):
    _, c = np.unique(np.asarray(xs), return_counts=True, axis=0)
    pr = c / c.sum()
    return float(-(pr * np.log2(pr)).sum())


def memorized():
    out = {}
    for name, d in (("NAV18", "NAV18_model_1999"), ("NAV24", "NAV24_model_800")):
        base = os.path.join(ROOT, "Navigation/diagnostics/DIAG01_perception_reliance/results", d, "reference")
        rows = []
        for r in csv.DictReader(open(os.path.join(base, "episodes.csv"))):
            if r["group"] == "inter" and r["success"] == "True":
                t = np.genfromtxt(os.path.join(base, f"episode_{int(r['episode']):04d}", "trajectory.csv"), delimiter=",", names=True)
                q = CS.resample(np.stack([t["x"] + CX, t["y"]], 1), 0.02)
                rows.append(q[(q[:, 0] > SX0 - 0.3) & (q[:, 0] < SX1 + 0.3)])
        out[name] = rows
    return out


def kinematic_rollout(pts, tau_extra=0.02, dt=0.01, ctrl_dt=0.2, v_max=0.22, w_max=2.0, wheel_max=0.305, track=0.233):
    """Pure pursuit along the shortest path planned at R + tau_extra; unicycle with the env's action limits and wheel
    saturation (scale model), 5 Hz zero-order hold. Returns min clearance - footprint and time to reach B."""
    g = geometry(pts)
    obs = _obstacles(g)
    grid = CS.CGrid(obs, R + tau_extra, EXT, CFG.grid_resolution)
    path, _ = grid.shortest_path(A_PT, B_PT, CFG.segment_step)
    if path is None:
        return None
    q = CS.resample(path, 0.01)
    x, y, th = A_PT[0], A_PT[1], 0.0
    v = w = 0.0
    minc, t = 9.0, 0.0
    look = 0.25
    k0 = 0
    for step in range(int(120 / dt)):
        if step % int(round(ctrl_dt / dt)) == 0:
            dd = np.hypot(q[k0:, 0] - x, q[k0:, 1] - y)
            k0 = k0 + int(np.argmin(dd))
            j = min(len(q) - 1, k0 + int(look / 0.01))
            ang = math.atan2(q[j, 1] - y, q[j, 0] - x) - th
            ang = (ang + math.pi) % (2 * math.pi) - math.pi
            w = float(np.clip(2.0 * ang, -w_max, w_max))
            v = float(v_max * max(0.0, math.cos(ang)) ** 2)
            vl, vr = v - w * track / 2, v + w * track / 2
            s = max(abs(vl), abs(vr)) / wheel_max
            if s > 1:
                v, w = v / s, w / s
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th += w * dt
        t += dt
        minc = min(minc, float(obs.clearance(np.array([[x, y]]))[0]) - FOOT)
        if math.hypot(x - B_PT[0], y - B_PT[1]) < 0.2:
            return {"min_clearance_beyond_footprint": minc, "time_s": t, "reached": True}
    return {"min_clearance_beyond_footprint": minc, "time_s": t, "reached": False}


def observability(pts, path, columns=(15, 5, 4, 3, 2), hfov=28.0):
    """Horizontal-plane ray casting along a path (sensor at the robot centre, heading along the path): per pole, the
    path length before its closest approach at which it is first hit by a ray (nan: never)."""
    P = np.asarray(pts)
    q = np.asarray(path)
    hd = np.diff(q, axis=0)
    heading = np.arctan2(hd[:, 1], hd[:, 0])
    s = np.r_[0.0, np.cumsum(np.hypot(*hd.T))][:-1]
    q = q[:-1]
    res = {}
    for nc in columns:
        angs = np.radians(np.linspace(-hfov / 2, hfov / 2, nc))
        first = np.full(len(P), np.nan)
        closest = np.array([s[int(np.argmin(np.hypot(q[:, 0] - px, q[:, 1] - py)))] for px, py in P])
        hit_any = np.zeros((len(q), len(P)), bool)
        for a in angs:
            th = heading + a
            dx, dy = np.cos(th), np.sin(th)
            # ray-disc intersection distance per pole
            ox, oy = q[:, 0, None] - P[None, :, 0], q[:, 1, None] - P[None, :, 1]
            bb = ox * dx[:, None] + oy * dy[:, None]
            cc = ox ** 2 + oy ** 2 - PR ** 2
            disc = bb ** 2 - cc
            tt = np.where(disc >= 0, -bb - np.sqrt(np.clip(disc, 0, None)), np.inf)
            tt = np.where(tt > 0, tt, np.inf)
            # walls (|y| = 0.75)
            tw = np.where(np.abs(dy) > 1e-9, (np.sign(dy) * 0.75 - q[:, 1]) / np.where(np.abs(dy) > 1e-9, dy, 1), np.inf)
            tw = np.where(tw > 0, tw, np.inf)
            nearest = np.argmin(np.c_[tt, tw], 1)
            tmin = np.min(np.c_[tt, tw], 1)
            for j in range(len(P)):
                hit_any[:, j] |= (nearest == j) & np.isfinite(tmin) & (tmin <= 12.0)
        for j in range(len(P)):
            idx = np.nonzero(hit_any[:, j] & (s <= closest[j]))[0]
            first[j] = closest[j] - s[idx[0]] if len(idx) else np.nan
        res[nc] = {"lead_m": [None if np.isnan(v) else round(float(v), 3) for v in first],
                   "hit_fraction_of_steps_before_closest": [round(float(hit_any[s <= closest[j], j].mean()), 3) for j in range(len(P))]}
    return res


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(args.out, exist_ok=True)
    tasks = [(b, i) for b in BOUNDS for i in range(args.n)] + [(k, i) for k in BANKS for i in range(len(BANKS[k]))]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(task, tasks, chunksize=8))
    json.dump(res, open(os.path.join(args.out, "candidates.json"), "w"))
    mem = memorized()
    lanes = [np.stack([np.arange(SX0 - 0.3, SX1 + 0.3, 0.02), np.full(len(np.arange(SX0 - 0.3, SX1 + 0.3, 0.02)), yy)], 1)
             for yy in np.arange(-0.52, 0.5201, 0.02)]
    summary = {}
    for kind in list(BOUNDS) + list(BANKS):
        rs = [r for r in res if r["kind"] == kind]
        n = len(rs)
        f = lambda k: float(np.mean([bool(r.get(k)) for r in rs]))  # noqa: E731
        seq = {}
        alive = rs
        for k in ("C1", "C2", "C6_section", "C6_zone", "C3", "C4"):
            alive = [r for r in alive if r.get(k)]
            seq[f"after_{k}"] = len(alive)
        s = {"candidates": n, "sequential_survivors": seq,
             "pass_rate": {k: f(k) for k in ("C1", "C2", "C6_section", "C6_zone")},
             "among_C6_section": {k: float(np.mean([bool(r.get(k)) for r in rs if r.get("C6_section")])) if any(r.get("C6_section") for r in rs) else None
                                  for k in ("connected", "C3", "C4", "pocket")},
             "accept_zone": sum(r.get("accept_zone", False) for r in rs),
             "accept_section": sum(r.get("accept_section", False) for r in rs)}
        for rule in ("accept_zone", "accept_section"):
            A = [r for r in rs if r.get(rule)]
            if len(A) < 5:
                s[rule + "_population"] = None
                continue
            sub = A if len(A) <= 1500 else [A[k] for k in np.random.default_rng(0).choice(len(A), 1500, replace=False)]
            L = [r["pts"] for r in sub]
            lib_paths = [r["path"] for r in sub]
            C = coverage(lib_paths, L)
            cover, curve = greedy_cover(C)
            words = [r["word"] for r in sub]
            Yst = np.array([r["station_y"] for r in sub])
            bins = np.digitize(Yst, [-0.25, 0.0, 0.25])
            pop = {"layouts": len(sub), "route_words": len(set(words)), "word_entropy_bits": round(entropy(words), 2),
                   "top_words": __import__("collections").Counter(words).most_common(6),
                   "own_route_transfer_mean": round(float(C.mean()), 3),
                   "best_single_route_coverage": round(float(C.mean(1).max()), 3),
                   "routes_needed": cover, "cover_curve": [round(c, 3) for c in curve[:60]],
                   "straight_lane_max_coverage": round(float(coverage(lanes, L).mean(1).max()), 3),
                   "memorized_coverage_mean": {k: round(float(coverage(v, L).mean()), 3) for k, v in mem.items()},
                   "H_exit_bits": round(entropy(bins[:, 2]), 2),
                   "H_exit_given_entry_mid_bits": round(entropy(bins) - entropy(bins[:, :2]), 2),
                   "station_y_std": [round(float(v), 3) for v in Yst.std(0)],
                   "bottleneck_median": round(float(np.median([r["bottleneck"] for r in sub])), 3),
                   "pstart_frac_median": round(float(np.median([r["pstart_frac"] for r in sub])), 3),
                   "path_len_median": round(float(np.median([r["path_len"] for r in sub])), 3),
                   "axial_lane_share": round(float(np.mean([r["axial_lane"] for r in sub])), 3)}
            s[rule + "_population"] = pop
        summary[kind] = s
        print(kind, json.dumps({k: v for k, v in s.items() if not k.endswith("_population")}))
        for rule in ("accept_zone", "accept_section"):
            if s.get(rule + "_population"):
                print("   ", rule, json.dumps({k: v for k, v in s[rule + "_population"].items() if k != "cover_curve"}))
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
