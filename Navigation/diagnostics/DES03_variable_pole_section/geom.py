"""DES03 geometry (Kit-free, standalone study; not used by the environment): variable-length pole section centred in
the 7.0 m corridor, N poles placed independently and uniformly, constraints C1-C6, reference paths, kinematic rollout,
horizontal LiDAR observability. Uses st_nav.scenes.sectioned.cspace / geometry read-only.

Constants (verified against the code, 2026-12-02):
  footprint radius 0.177 m (st_nav.envs.corridor_scene.FOOTPRINT_RADIUS, TB4 front bumper), safety margin 0.05 m
  (safety violation when footprint clearance < 0.05: corridor_env._get_dones) -> robot-centre clearance R = 0.227 m;
  pole radius 0.04 m -> inflated pole radius RHO = 0.267 m; corridor 7.0 x 1.5 m, walls 0.15 m.
  Passage clearance (C3): bottleneck margin >= 0.03 m = the narrowest point of the widest route through the section
  admits robot-centre clearance R + 0.03 = 0.257 m (footprint clearance 0.08 m; pole-pole physical gap >= 0.514 m),
  as the existing jitter bank's floor (tools/zigzag_randomization_study.py TOL["bottleneck_floor"]); computed on a 1 cm
  configuration-space grid (cspace.CGrid.bottleneck: guaranteed lower bound, at most 1.3 cm below the exact value).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy import ndimage

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))
from Navigation.evaluation.sectioned_protocol import SEC3P_LAYOUT  # noqa: E402
from st_nav.scenes.sectioned import cspace as CS  # noqa: E402
from st_nav.scenes.sectioned.config import FOOTPRINT_RADIUS, SAFETY_MARGIN, LayoutCfg  # noqa: E402
from st_nav.scenes.sectioned.geometry import boundary_walls  # noqa: E402

CFG7 = LayoutCfg(**SEC3P_LAYOUT)
LENGTH, HW = CFG7.length, CFG7.width / 2                    # 7.0, 0.75
PR, FOOT = CFG7.pole_radius, FOOTPRINT_RADIUS               # 0.04, 0.177
R = FOOTPRINT_RADIUS + SAFETY_MARGIN                        # 0.227
RHO = R + PR                                                # 0.267
BAND = HW - R                                               # 0.523: robot-centre lateral bound
YB = 0.41                                                   # B2 lateral pole-centre bound
CENTER = LENGTH / 2
BOTTLENECK_EXTRA = 0.03
PSTART_CLEAR = CFG7.start_min_clearance                     # 0.07
PSTART_MIN = 0.25
PREGION_Y = 0.45
GRID_H = CFG7.grid_resolution                               # 0.01
BOXES = boundary_walls(CFG7)[0]
assert abs(R - CFG7.effective_radius) < 1e-12 and abs(PSTART_CLEAR - 0.07) < 1e-12


def section(L):
    x0 = CENTER - L / 2
    return x0, x0 + L


def n_poles(rho, L):
    return int(math.floor(rho * L + 0.5))                    # round half up


def sample(L, N, rng):
    x0, x1 = section(L)
    return np.stack([rng.uniform(x0 + PR, x1 - PR, N), rng.uniform(-YB, YB, N)], 1)


def obstacles(pts):
    d = np.concatenate([np.asarray(pts, float), np.full((len(pts), 1), PR)], 1)
    return CS.Obstacles(BOXES, d)


def pole_gap(pts):
    P = np.asarray(pts)
    d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    return float(d[np.triu_indices(len(P), 1)].min() - 2 * PR) if len(P) > 1 else math.inf


def straight_margin(pts, x0, x1, dy=0.005):
    """Best straight robot-centre segment from x0 to x1, entry / exit on a dy grid over |y| <= BAND: max over segments
    of min over poles of (distance from the pole centre to the segment - RHO). Exact per segment; the walls need no
    test (the band is convex). >= 0: a collision-free straight path exists."""
    ys = np.arange(-BAND, BAND + 1e-9, dy)
    Ya, Yb = np.meshgrid(ys, ys, indexing="ij")
    vx, vy = x1 - x0, Yb - Ya
    m = np.full(Ya.shape, np.inf)
    for px, py in np.asarray(pts):
        t = np.clip(((px - x0) * vx + (py - Ya) * vy) / (vx * vx + vy * vy), 0.0, 1.0)
        m = np.minimum(m, np.hypot(x0 + t * vx - px, Ya + t * vy - py) - RHO)
    k = np.unravel_index(int(np.argmax(m)), m.shape)
    return float(m[k]), (float(ys[k[0]]), float(ys[k[1]]))


def ab_points(L):
    x0, x1 = section(L)
    return (x0 - 0.3, 0.0), (x1 + 0.3, 0.0)


def make_grid(pts, L, tau=R):
    x0, x1 = section(L)
    return CS.CGrid(obstacles(pts), tau, (x0 - 0.6, x1 + 0.6, -HW, HW), GRID_H)


def evaluate(L, N, pts, full=False):
    """Constraint record. Order: C1 (by construction, checked), C2, C6 (section window, exact; fast reject), C3, C4."""
    pts = np.asarray(pts, float)
    x0, x1 = section(L)
    out = {"C1": bool(((pts[:, 0] - PR >= x0 - 1e-9) & (pts[:, 0] + PR <= x1 + 1e-9) & (np.abs(pts[:, 1]) <= YB + 1e-9)).all())}
    out["pole_gap"] = pole_gap(pts)
    out["C2"] = bool(out["pole_gap"] > 0)                    # walls: |y| <= 0.41 leaves >= 0.30 m (>= fabrication gap)
    if not (out["C1"] and out["C2"]) and not full:
        return out
    m, best = straight_margin(pts, x0, x1)
    out["straight_margin"], out["straight_best"] = m, best
    out["C6_0"] = m < 0
    if not out["C6_0"] and not full:
        return out
    zx0, zx1 = float(pts[:, 0].min() - RHO), float(pts[:, 0].max() + RHO)
    out["straight_margin_zone"] = straight_margin(pts, zx0, zx1)[0]
    grid = make_grid(pts, L)
    free = grid.free()
    lab, _ = ndimage.label(free, structure=np.ones((3, 3), bool))
    a, b = ab_points(L)
    la, lb = lab[grid.cell(a)], lab[grid.cell(b)]
    out["connected"] = bool(la > 0 and la == lb)
    out["bottleneck"] = float(grid.bottleneck(x0, x1) - R) if out["connected"] else -1.0
    out["C3"] = bool(out["connected"] and out["bottleneck"] >= BOTTLENECK_EXTRA)
    xs, ys = np.arange(x0 + 0.01, x1, 0.02), np.arange(-PREGION_Y, PREGION_Y + 1e-9, 0.02)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel()], 1)
    ok = grid.obs.clearance(P) - FOOT >= PSTART_CLEAR
    ij = np.stack([np.clip(np.round((P[:, 0] - grid.xs[0]) / GRID_H), 0, len(grid.xs) - 1),
                   np.clip(np.round((P[:, 1] - grid.ys[0]) / GRID_H), 0, len(grid.ys) - 1)], 1).astype(int)
    conn = (lab[ij[:, 0], ij[:, 1]] == la) & (la > 0)
    out["pstart_frac"] = float((ok & conn).mean())
    out["pstart_area_m2"] = float((ok & conn).sum() * 0.02 * 0.02)
    out["pocket"] = bool((ok & ~conn).any())
    out["C4"] = bool(out["connected"] and out["pstart_frac"] >= PSTART_MIN and not out["pocket"])
    out["accepted"] = bool(out["C1"] and out["C2"] and out["C6_0"] and out["C3"] and out["C4"])
    if full:
        out.update(grid=grid, free=free, P=P, ok=ok, conn=conn, zone=(zx0, zx1))
    return out


# ------------------------------------------------------------------------------------------- reference paths --
def route_word(path, pts):
    w = ""
    for px, py in np.asarray(pts)[np.argsort(np.asarray(pts)[:, 0])]:
        k = int(np.clip(np.searchsorted(path[:, 0], px), 1, len(path) - 1))
        a, b = path[k - 1], path[k]
        y = a[1] + (b[1] - a[1]) * (px - a[0]) / (b[0] - a[0]) if b[0] != a[0] else a[1]
        w += "L" if y > py else "R"
    return w


def reference_paths(L, pts, bottleneck):
    """Shortest safe path (clearance R) and maximum-clearance path (shortest path at the bottleneck clearance, i.e.
    through the widest route), A side -> B side, robot centre, 2 cm resampled."""
    a, b = ab_points(L)
    out = {}
    p, length = make_grid(pts, L).shortest_path(a, b, CFG7.segment_step)
    out["shortest"] = (CS.resample(p, 0.02), length)
    for slack in (0.004, 0.008, 0.015):
        q, lq = make_grid(pts, L, R + max(0.0, bottleneck) - slack + 0.0).shortest_path(a, b, CFG7.segment_step)
        if q is not None:
            out["max_clearance"] = (CS.resample(q, 0.02), lq)
            break
    return out


def path_clearance(path, pts):
    """Robot-centre distance to the nearest pole surface minus R along a path (walls excluded: band-limited paths)."""
    q, P = np.asarray(path), np.asarray(pts)
    return float((np.hypot(q[:, None, 0] - P[None, :, 0], q[:, None, 1] - P[None, :, 1]).min() - PR) - R)


def normalize(path, L):
    """Path in section-normalized coordinates u = (x - x0) / L (comparison across section lengths)."""
    q = np.asarray(path, float).copy()
    x0, _ = section(L)
    q[:, 0] = (q[:, 0] - x0) / L
    return q


def denormalize(qn, L):
    q = np.asarray(qn, float).copy()
    x0, _ = section(L)
    q[:, 0] = x0 + q[:, 0] * L
    return q


# ------------------------------------------------------------------------------------------ kinematic rollout --
def kinematic_rollout(L, pts, tau_extra=0.02, dt=0.01, ctrl_dt=0.2, v_max=0.22, w_max=2.0, wheel_max=0.305, track=0.233):
    """Pure pursuit along the shortest path planned at R + tau_extra; unicycle with the env's action limits
    (v in [-0.22, 0.22] m/s, w in [-2, 2] rad/s) and the drive model's wheel saturation (scale model, 0.305 m/s,
    track 0.233 m), 5 Hz zero-order hold, 100 Hz integration. Delay / lag of the calibrated drive model are omitted."""
    a, b = ab_points(L)
    obs = obstacles(pts)
    path, _ = make_grid(pts, L, R + tau_extra).shortest_path(a, b, CFG7.segment_step)
    if path is None:
        return None
    q = CS.resample(path, 0.01)
    x, y, th = a[0], a[1], 0.0
    v = w = 0.0
    minc, t, k0 = 9.0, 0.0, 0
    for step in range(int(180 / dt)):
        if step % int(round(ctrl_dt / dt)) == 0:
            dd = np.hypot(q[k0:, 0] - x, q[k0:, 1] - y)
            k0 = k0 + int(np.argmin(dd))
            j = min(len(q) - 1, k0 + 25)
            ang = (math.atan2(q[j, 1] - y, q[j, 0] - x) - th + math.pi) % (2 * math.pi) - math.pi
            w = float(np.clip(2.0 * ang, -w_max, w_max))
            v = float(v_max * max(0.0, math.cos(ang)) ** 2)
            s = max(abs(v - w * track / 2), abs(v + w * track / 2)) / wheel_max
            if s > 1:
                v, w = v / s, w / s
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th += w * dt
        t += dt
        if step % 5 == 0:
            minc = min(minc, float(obs.clearance(np.array([[x, y]]))[0]) - FOOT)
        if math.hypot(x - b[0], y - b[1]) < 0.2:
            return {"min_footprint_clearance": minc, "time_s": t, "reached": True}
    return {"min_footprint_clearance": minc, "time_s": t, "reached": False}


# -------------------------------------------------------------------------------------- LiDAR observability --
COLUMNS = (15, 5, 4, 3, 2)


def observability(pts, path, columns=COLUMNS, hfov=28.0, rmax=12.0):
    """Horizontal-plane ray casting along a reference path (sensor at the robot centre, heading = path tangent; the
    3D LiDAR's top row is within 0.25 deg of horizontal, so every column reaches a 0.6 m pole at any range): per pole,
    detected (hit by >= 1 ray of the column set at some step before the closest approach) and the range at the first
    hit. Occlusion by other poles and the walls included."""
    P = np.asarray(pts)
    q = np.asarray(path)
    hd = np.diff(q, axis=0)
    heading = np.arctan2(hd[:, 1], hd[:, 0])
    q = q[:-1]
    dist = np.hypot(q[:, None, 0] - P[None, :, 0], q[:, None, 1] - P[None, :, 1])      # (T, N)
    closest = dist.argmin(0)
    res = {}
    for nc in columns:
        hit = np.zeros(dist.shape, bool)
        for a in np.radians(np.linspace(-hfov / 2, hfov / 2, nc)):
            dx, dy = np.cos(heading + a), np.sin(heading + a)
            ox, oy = q[:, 0, None] - P[None, :, 0], q[:, 1, None] - P[None, :, 1]
            bb = ox * dx[:, None] + oy * dy[:, None]
            disc = bb ** 2 - (ox ** 2 + oy ** 2 - PR ** 2)
            tt = np.where(disc >= 0, -bb - np.sqrt(np.clip(disc, 0, None)), np.inf)
            tt = np.where(tt > 0, tt, np.inf)
            tw = np.where(np.abs(dy) > 1e-9, (np.sign(dy) * HW - q[:, 1]) / np.where(np.abs(dy) > 1e-9, dy, 1.0), np.inf)
            tw = np.where(tw > 0, tw, np.inf)
            allt = np.c_[tt, tw]
            k = allt.argmin(1)
            tmin = allt.min(1)
            for j in range(len(P)):
                hit[:, j] |= (k == j) & (tmin <= rmax)
        det, rng = [], []
        for j in range(len(P)):
            idx = np.nonzero(hit[:closest[j] + 1, j])[0]
            det.append(len(idx) > 0)
            rng.append(float(dist[idx[0], j] - PR) if len(idx) else math.nan)
        res[nc] = {"detected": det, "first_range_m": rng}
    return res
