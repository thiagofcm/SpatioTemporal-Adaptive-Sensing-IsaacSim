"""Geometric feasibility and complexity of a structural configuration (disc robot, radius R = footprint + margin).

Feasibility (rejection reasons):
  * pole_overlaps_pole / pole_overlaps_wall: physical overlap; pole_near_contact: pole surface closer than
    fabrication_min_gap to a wall;
  * pole_outside_section: a pole not entirely inside its intermediate section;
  * start_clearance / goal_clearance: some start / goal position has clearance < R + region_margin;
  * no_path: start and goal not connected in configuration space (conservative grid, cspace.py).
Warnings: physical gaps between the robot diameter (0.354 m) and 2R (0.454 m): passable by the real robot, forbidden by
the safety margin ("ambiguous" for physical replication).

Complexity (shortest paths start centre -> goal centre, with and without the poles):
  * straight traversal through the pole zone: best straight segment over the zone (any entry / exit lateral position),
    and axial lanes (constant y); margin >= 0 means it exists;
  * lateral bypass: the route survives when the convex hull of the poles (dilated by the pole radius) is an obstacle,
    i.e. the arrangement can be passed as a whole along a wall;
  * pole contribution: extra length, Hausdorff deviation from the walls-only path, poles that the walls-only path would
    hit, poles blocking the centre line;
  * bottleneck: clearance margin of the widest route through the pole section;
  * idealized sensing indicators: per pole, path length between its first in-FoV view at the guaranteed-detection
    distance of the dense / sparse column spacing and the closest approach (horizontal plane, sensor at the robot
    centre heading along the reference path, 2D occlusion).
Requirement check (class "complex"): no straight traversal, no lateral bypass, poles hit the walls-only path and
deviate it by >= min_pole_deviation. Geometric only: feasibility under the robot dynamics and sensing is evaluated in
simulation.
"""
from __future__ import annotations

import math

import numpy as np

from . import cspace as CS
from .geometry import Geometry

GAP_CLASSES = ("closed", "ambiguous", "open")      # < robot diameter | < 2R | >= 2R


def _obstacles(g: Geometry, poles: bool = True, hull: bool = False) -> CS.Obstacles:
    polys = [(CS.convex_hull(g.poles[:, :2]), float(g.poles[0, 2]))] if hull and len(g.poles) else []
    return CS.Obstacles(g.boxes, g.poles if poles else None, polys)


def _extent(cfg) -> tuple:
    return (0.0, cfg.length, -cfg.width / 2, cfg.width / 2)


def _region_points(region, h=0.01) -> np.ndarray:
    x0, x1, y0, y1 = region
    n = max(2, int(round((y1 - y0) / h)) + 1)
    m = max(1, int(round((x1 - x0) / h)) + 1)
    X, Y = np.meshgrid(np.linspace(x0, x1, m), np.linspace(y0, y1, n), indexing="ij")
    return np.stack([X.ravel(), Y.ravel()], 1)


def classify_gap(gap: float, cfg) -> str:
    if gap < 2 * cfg.footprint_radius:
        return "closed"
    return "ambiguous" if gap < 2 * cfg.effective_radius else "open"


def physical_gaps(g: Geometry) -> list:
    """(pole i, other, gap) surface-to-surface gaps between each pole and the other poles / side walls."""
    out = []
    P = g.poles
    side = [b for b, n in enumerate(g.box_names) if n in ("wall_left", "wall_right")]
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            out.append((i, f"pole{j}", float(np.hypot(*(P[i, :2] - P[j, :2])) - P[i, 2] - P[j, 2])))
        d = CS.dist_boxes(P[i:i + 1, :2], g.boxes)[0] - P[i, 2]
        for b in side:
            out.append((i, g.box_names[b], float(d[b])))
    return out


def feasibility(g: Geometry) -> tuple:
    cfg = g.cfg
    R = cfg.effective_radius
    reasons, warnings = [], []
    gaps = physical_gaps(g)
    for i, other, gap in gaps:
        if gap < 0:
            reasons.append("pole_overlaps_pole" if other.startswith("pole") else "pole_overlaps_wall")
        elif gap < cfg.fabrication_min_gap and not other.startswith("pole"):
            reasons.append("pole_near_contact")
    x0, x1 = cfg.section_bounds[g.key.pole_section]
    if len(g.poles) and ((g.poles[:, 0] - g.poles[:, 2] < x0) | (g.poles[:, 0] + g.poles[:, 2] > x1)).any():
        reasons.append("pole_outside_section")
    obs = _obstacles(g)
    for name, region in (("start", cfg.start_region), ("goal", cfg.goal_region)):
        if obs.clearance(_region_points(region)).min() < R + cfg.region_margin:
            reasons.append(f"{name}_clearance")
    grid = CS.CGrid(obs, R, _extent(cfg), cfg.grid_resolution)
    if not grid.connected(cfg.start_center, cfg.goal_center):
        reasons.append("no_path")
    amb = sorted({f"pole{i}-{o}" for i, o, gap in gaps if classify_gap(gap, cfg) == "ambiguous"})
    if amb:
        warnings.append("ambiguous_gap:" + ",".join(amb))
    return sorted(set(reasons)), warnings, gaps


def straight_traversal(obs: CS.Obstacles, cfg, x0: float, x1: float, dy: float = 0.01) -> dict:
    R = cfg.effective_radius
    ys = np.arange(-cfg.width / 2 + R, cfg.width / 2 - R + 1e-9, dy)
    Yi, Yo = np.meshgrid(ys, ys, indexing="ij")
    a = np.stack([np.full(Yi.size, x0), Yi.ravel()], 1)
    b = np.stack([np.full(Yo.size, x1), Yo.ravel()], 1)
    m = CS.segment_margin(obs, a, b, R, cfg.segment_step)
    k = int(np.argmax(m))
    ya = np.arange(-cfg.width / 2 + R, cfg.width / 2 - R + 1e-9, dy / 2)
    ma = CS.segment_margin(obs, np.stack([np.full(len(ya), x0), ya], 1), np.stack([np.full(len(ya), x1), ya], 1), R,
                           cfg.segment_step)
    return {"straight_margin": float(m[k]), "straight_exists": bool(m[k] >= 0),
            "straight_best": [float(a[k, 1]), float(b[k, 1])],
            "axial_margin": float(ma.max()), "axial_exists": bool(ma.max() >= 0),
            "axial_lane_width": float((ma >= 0).sum() * dy / 2), "axial_best_y": float(ya[int(np.argmax(ma))])}


def sensing_indicators(g: Geometry, path: np.ndarray) -> dict:
    cfg = g.cfg
    if not len(g.poles) or path is None:
        return {}
    q = CS.resample(path, 0.01)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    hd = np.diff(q, axis=0)
    heading = np.arctan2(*np.concatenate([hd, hd[-1:]], 0)[:, ::-1].T)
    half = math.radians(cfg.lidar_hfov_deg) / 2
    d_dense = cfg.guaranteed_detection_distance(cfg.dense_columns)
    d_sparse = cfg.guaranteed_detection_distance(cfg.sparse_columns)
    out = []
    for j, (px, py, r) in enumerate(g.poles):
        v = np.array([px, py]) - q
        d = np.hypot(*v.T)
        bearing = np.angle(np.exp(1j * (np.arctan2(v[:, 1], v[:, 0]) - heading)))
        others = np.delete(g.poles, j, 0)
        occl = np.zeros(len(q), bool)
        if len(others):
            pts = CS.segment_points(q, np.repeat(np.array([[px, py]]), len(q), 0), 0.02)[:, :-3]
            occl = (CS.dist_discs(pts.reshape(-1, 2), others).min(1).reshape(len(q), -1) <= 0).any(1)
        vis = (np.abs(bearing) <= half) & ~occl & (d - r <= cfg.lidar_range)
        kc = int(np.argmin(d))

        def lead(thr):
            idx = np.nonzero(vis[:kc + 1] & (d[:kc + 1] <= thr))[0]
            return float(s[kc] - s[idx[0]]) if len(idx) else float("nan")
        out.append({"pole": j, "closest_m": float(d[kc] - r), "lead_dense_m": lead(d_dense), "lead_sparse_m": lead(d_sparse)})
    dense = np.array([p["lead_dense_m"] for p in out])
    sparse = np.array([p["lead_sparse_m"] for p in out])
    return {"per_pole": out, "dense_guaranteed_m": d_dense, "sparse_guaranteed_m": d_sparse,
            "n_dense_never": int(np.isnan(dense).sum()), "n_sparse_never": int(np.isnan(sparse).sum())}


def complexity(g: Geometry) -> dict:
    cfg = g.cfg
    R, rho = cfg.effective_radius, cfg.pole_inflated_radius
    a, b = cfg.start_center, cfg.goal_center
    dist = math.hypot(b[0] - a[0], b[1] - a[1])
    sx0, sx1 = cfg.section_bounds[g.key.pole_section]

    def route(obs):
        grid = CS.CGrid(obs, R, _extent(cfg), cfg.grid_resolution)
        path, length = grid.shortest_path(a, b, cfg.segment_step)
        return {"path": path, "length": length, "tortuosity": length / dist,
                "bottleneck_margin": grid.bottleneck(sx0, sx1) - R}
    out = {"with_poles": route(_obstacles(g)), "walls_only": route(_obstacles(g, poles=False))}
    zx0, zx1 = float(g.poles[:, 0].min() - rho), float(g.poles[:, 0].max() + rho)
    out["pole_zone"] = (float(g.poles[:, 0].min() - g.poles[0, 2]), float(g.poles[:, 0].max() + g.poles[0, 2]))
    out["arrangement_window"] = (zx0, zx1)
    out.update(straight_traversal(_obstacles(g), cfg, zx0, zx1))
    hull_grid = CS.CGrid(_obstacles(g, hull=True), R, _extent(cfg), cfg.grid_resolution)
    bn = hull_grid.bottleneck(sx0, sx1)
    out["bypass_margin"] = bn - R if np.isfinite(bn) else -math.inf
    out["bypass_exists"] = bool(np.isfinite(bn) and bn >= R)
    wp, pp = out["walls_only"]["path"], out["with_poles"]["path"]
    out["interfering_poles"] = int((CS.polyline_distance(wp, g.poles[:, :2]) < rho).sum())
    out["centerline_blocking_poles"] = int((np.abs(g.poles[:, 1]) < rho).sum())
    out["pole_extra_length"] = out["with_poles"]["length"] - out["walls_only"]["length"]
    out["pole_deviation"] = CS.hausdorff(wp, pp)
    out["sensing"] = sensing_indicators(g, pp)
    out["criteria"] = {"no_straight_traversal": not out["straight_exists"], "no_lateral_bypass": not out["bypass_exists"],
                       "poles_require_deviation": out["interfering_poles"] >= 1
                       and out["pole_deviation"] >= cfg.min_pole_deviation}
    out["meets_requirements"] = all(out["criteria"].values())
    return out


def validate(g: Geometry) -> dict:
    """Record of one geometry: validity, reasons, warnings, gaps, scalar metrics; '_complexity' holds the paths."""
    reasons, warnings, gaps = feasibility(g)
    rec = {"id": g.key.id, "family": g.key.family, "variant": g.key.variant, "order": g.key.order,
           "n_poles": int(len(g.poles)), "poles": [[round(float(v), 4) for v in p] for p in g.poles],
           "valid": not reasons, "reasons": reasons, "warnings": warnings,
           "min_gap_m": {c: (round(min([x[2] for x in gaps if classify_gap(x[2], g.cfg) == c]), 4)
                             if any(classify_gap(x[2], g.cfg) == c for x in gaps) else None) for c in GAP_CLASSES}}
    if not reasons:
        cx = complexity(g)
        r = lambda v: None if v is None or not math.isfinite(v) else round(float(v), 4)  # noqa: E731
        rec["metrics"] = {
            "path_length": r(cx["with_poles"]["length"]), "tortuosity": r(cx["with_poles"]["tortuosity"]),
            "walls_only_path_length": r(cx["walls_only"]["length"]), "bottleneck_margin": r(cx["with_poles"]["bottleneck_margin"]),
            "straight_margin": r(cx["straight_margin"]),
            "straight_angle_deg": r(math.degrees(math.atan2(cx["straight_best"][1] - cx["straight_best"][0],
                                                            cx["arrangement_window"][1] - cx["arrangement_window"][0]))),
            "axial_lane_width": r(cx["axial_lane_width"]),
            "bypass_margin": r(cx["bypass_margin"]), "interfering_poles": cx["interfering_poles"],
            "centerline_blocking_poles": cx["centerline_blocking_poles"], "pole_extra_length": r(cx["pole_extra_length"]),
            "pole_deviation": r(cx["pole_deviation"]), "pole_zone": [r(v) for v in cx["pole_zone"]],
            "n_dense_never": cx["sensing"]["n_dense_never"], "n_sparse_never": cx["sensing"]["n_sparse_never"],
            "criteria": cx["criteria"], "meets_requirements": cx["meets_requirements"]}
        rec["_complexity"] = cx
    return rec
