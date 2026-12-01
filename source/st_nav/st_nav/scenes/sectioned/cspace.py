"""Configuration-space tools for a disc robot of effective radius R (footprint + safety margin) in a planar layout.

The robot is a disc that can turn in place, so a robot pose is collision-free iff its centre has clearance >= R to
every obstacle surface; the configuration space is the plane minus the obstacles inflated by R, and geometric
feasibility is connectivity of that set. (Feasibility under the actual differential-drive dynamics, speed and sensing
is a separate question, left to the simulation milestone.)

Exact pieces: clearance() (point to axis-aligned box / disc / disc-dilated convex polygon) and segment_margin()
(straight segments, sampled at `step`; a sampled minimum c guarantees >= c - step / 2 on the whole segment, since the
clearance is 1-Lipschitz).

Grid pieces (resolution h): connectivity labels 8-neighbour cells whose exact clearance is >= R + h * sqrt(2) / 2, so
every grid edge between free cells is a collision-free segment (conservative: a passage may be declared blocked when its
clearance exceeds R by less than h/2 + h*sqrt(2)/2 = 1.2 cm at h = 1 cm, i.e. a gap less than ~2.4 cm wider than 2R;
never the opposite). Shortest paths use a 16-neighbour graph (cells >= R + h * sqrt(5) / 2;
falls back to the 8-neighbour graph if that misses a passage) followed by exact string pulling (the returned polyline is
verified with segment_margin()).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

_N8 = [(1, 0), (0, 1), (1, 1), (1, -1)]                                           # half of the 8-neighbourhood
_N16 = _N8 + [(2, 1), (1, 2), (2, -1), (1, -2)]                                   # half of the 16-neighbourhood


# ------------------------------------------------------------------------------------------------ exact distances --
def dist_boxes(p: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """(P, B) distance from points (P, 2) to axis-aligned boxes [cx, cy, hx, hy] (0 inside)."""
    if len(boxes) == 0:
        return np.full((len(p), 0), np.inf)
    dx = np.maximum(np.abs(p[:, None, 0] - boxes[None, :, 0]) - boxes[None, :, 2], 0.0)
    dy = np.maximum(np.abs(p[:, None, 1] - boxes[None, :, 1]) - boxes[None, :, 3], 0.0)
    return np.hypot(dx, dy)


def dist_discs(p: np.ndarray, discs: np.ndarray) -> np.ndarray:
    """(P, C) distance from points to disc surfaces [x, y, r] (negative inside)."""
    if len(discs) == 0:
        return np.full((len(p), 0), np.inf)
    return np.hypot(p[:, None, 0] - discs[None, :, 0], p[:, None, 1] - discs[None, :, 1]) - discs[None, :, 2]


def convex_hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull (CCW, monotone chain); collinear inputs give the two end points."""
    pts = np.unique(np.round(pts, 12), axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 1e-12:
            lower.pop()
        lower.append(q)
    for q in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 1e-12:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def dist_polygon(p: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """(P,) distance from points to a filled convex polygon (CCW vertices; 1 or 2 vertices = point / segment)."""
    n = len(poly)
    if n == 1:
        return np.hypot(*(p - poly[0]).T)
    edges = [(poly[i], poly[(i + 1) % n]) for i in range(n if n > 2 else 1)]
    d = np.full(len(p), np.inf)
    inside = np.ones(len(p), bool) if n > 2 else np.zeros(len(p), bool)
    for a, b in edges:
        ab = b - a
        t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-18), 0.0, 1.0)
        d = np.minimum(d, np.hypot(*(p - (a + t[:, None] * ab)).T))
        if n > 2:
            inside &= (ab[0] * (p[:, 1] - a[1]) - ab[1] * (p[:, 0] - a[0])) >= 0
    return np.where(inside, 0.0, d)


class Obstacles:
    """Physical obstacles: boxes (B, 4), discs (C, 3) and disc-dilated convex polygons [(vertices, radius), ...]."""

    def __init__(self, boxes=None, discs=None, polygons=()):
        self.boxes = np.zeros((0, 4)) if boxes is None else np.asarray(boxes, float).reshape(-1, 4)
        self.discs = np.zeros((0, 3)) if discs is None else np.asarray(discs, float).reshape(-1, 3)
        self.polygons = list(polygons)

    def clearance(self, p: np.ndarray, chunk: int = 200_000) -> np.ndarray:
        """(P,) distance from points (P, 2) to the nearest obstacle surface (<= 0 inside an obstacle)."""
        p = np.asarray(p, float).reshape(-1, 2)
        out = np.empty(len(p))
        for i in range(0, len(p), chunk):
            q = p[i:i + chunk]
            c = np.full(len(q), np.inf)
            if len(self.boxes):
                c = np.minimum(c, dist_boxes(q, self.boxes).min(1))
            if len(self.discs):
                c = np.minimum(c, dist_discs(q, self.discs).min(1))
            for poly, r in self.polygons:
                c = np.minimum(c, dist_polygon(q, poly) - r)
            out[i:i + chunk] = c
        return out


def segment_points(a: np.ndarray, b: np.ndarray, step: float) -> np.ndarray:
    """Samples (S, K, 2) along S segments a[s] -> b[s] (K = enough for the longest segment at `step`)."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    k = max(2, int(math.ceil(float(np.hypot(*(b - a).T).max()) / step)) + 1)
    t = np.linspace(0.0, 1.0, k)
    return a[:, None, :] + t[None, :, None] * (b - a)[:, None, :]


def segment_margin(obs: Obstacles, a, b, R: float, step: float) -> np.ndarray:
    """(S,) guaranteed min over each segment of clearance - R (>= 0: the segment is collision-free)."""
    pts = segment_points(np.asarray(a, float), np.asarray(b, float), step)
    s, k, _ = pts.shape
    seg_len = np.hypot(*(np.atleast_2d(b) - np.atleast_2d(a)).T)
    c = obs.clearance(pts.reshape(-1, 2)).reshape(s, k).min(1)
    return c - R - seg_len / (k - 1) / 2


# ------------------------------------------------------------------------------------------------------ the grid --
class CGrid:
    """Clearance on a grid of cell centres over x in [x0, x1], y in [y0, y1]."""

    def __init__(self, obs: Obstacles, R: float, extent: tuple, h: float):
        x0, x1, y0, y1 = extent
        self.obs, self.R, self.h = obs, R, h
        self.xs = x0 + h / 2 + h * np.arange(int(round((x1 - x0) / h)))
        self.ys = y0 + h / 2 + h * np.arange(int(round((y1 - y0) / h)))
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        self.clear = obs.clearance(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
        self.edge_margin = h * math.sqrt(2) / 2          # 8-neighbour edges (labelling, bottleneck)
        self.edge_margin16 = h * math.sqrt(5) / 2        # 16-neighbour edges (shortest path graph)

    def cell(self, pt) -> tuple:
        i = int(np.clip(np.round((pt[0] - self.xs[0]) / self.h), 0, len(self.xs) - 1))
        j = int(np.clip(np.round((pt[1] - self.ys[0]) / self.h), 0, len(self.ys) - 1))
        return i, j

    def free(self, tau: float | None = None, margin: float | None = None) -> np.ndarray:
        """Free cells for a robot of radius tau (default R), with the grid-edge margin (default: 8-neighbour)."""
        return self.clear >= (self.R if tau is None else tau) + (self.edge_margin if margin is None else margin)

    def connected(self, a, b, tau: float | None = None) -> bool:
        f = self.free(tau)
        ia, ib = self.cell(a), self.cell(b)
        if not (f[ia] and f[ib]):
            return False
        lab, _ = ndimage.label(f, structure=np.ones((3, 3), bool))
        return lab[ia] == lab[ib]

    def n_components(self) -> int:
        return int(ndimage.label(self.free(), structure=np.ones((3, 3), bool))[1])

    def columns_connected(self, xa: float, xb: float, tau: float | None = None) -> bool:
        """Some free cell of the grid column at x = xa is connected to some free cell of the column at x = xb."""
        f = self.free(tau)
        ia, ib = self.cell((xa, 0.0))[0], self.cell((xb, 0.0))[0]
        if not (f[ia].any() and f[ib].any()):
            return False
        lab, _ = ndimage.label(f, structure=np.ones((3, 3), bool))
        return bool(np.intersect1d(lab[ia][f[ia]], lab[ib][f[ib]]).size)

    def bottleneck(self, xa: float, xb: float, tol: float = 1e-3) -> float:
        """Largest robot radius tau such that the cross-sections x = xa and x = xb are connected: the clearance of the
        narrowest passage on the widest route between them (-inf if not connected even for tau = 0). A guaranteed
        lower bound, below the exact value by at most h/2 + h*sqrt(2)/2 + tol (1.3 cm at h = 1 cm)."""
        lo, hi = 0.0, float(self.clear.max()) - self.edge_margin
        if hi < 0 or not self.columns_connected(xa, xb, lo):
            return -math.inf
        while hi - lo > tol:
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.columns_connected(xa, xb, mid) else (lo, mid)
        return lo

    def shortest_path(self, a, b, step: float):
        """Shortest collision-free path a -> b (exact end points): 16-neighbour Dijkstra on the free cells (8-neighbour
        fallback), then string pulling with exact segment checks. Returns (polyline (V, 2), length) or (None, inf)."""
        for nbrs, margin in ((_N16, self.edge_margin16), (_N8, self.edge_margin)):
            out = self._shortest_path(a, b, step, nbrs, margin)
            if out[0] is not None:
                return out
        return None, math.inf

    def _shortest_path(self, a, b, step, nbrs, margin):
        f = self.free(margin=margin)
        nx, ny = f.shape
        idx = -np.ones(f.shape, np.int64)
        idx[f] = np.arange(int(f.sum()))
        rows, cols, w = [], [], []
        for di, dj in nbrs:
            i0, i1 = max(0, -di), nx - max(0, di)
            j0, j1 = max(0, -dj), ny - max(0, dj)
            u = idx[i0:i1, j0:j1]
            v = idx[i0 + di:i1 + di, j0 + dj:j1 + dj]
            m = (u >= 0) & (v >= 0)
            rows.append(u[m])
            cols.append(v[m])
            w.append(np.full(int(m.sum()), self.h * math.hypot(di, dj)))
        n = int(f.sum())
        g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
        sa, sb = idx[self.cell(a)], idx[self.cell(b)]
        if sa < 0 or sb < 0:
            return None, math.inf
        dist, pred = dijkstra(g, directed=False, indices=int(sa), return_predecessors=True)
        if not np.isfinite(dist[sb]):
            return None, math.inf
        cells = []
        k = int(sb)
        while k >= 0:
            cells.append(k)
            k = int(pred[k])
        cells = cells[::-1]
        ii, jj = np.nonzero(f)
        pts = np.stack([self.xs[ii[cells]], self.ys[jj[cells]]], 1)
        pts = np.concatenate([np.asarray(a, float)[None], pts[1:-1], np.asarray(b, float)[None]], 0)
        poly = string_pull(self.obs, pts, self.R, step)
        return poly, float(np.hypot(*np.diff(poly, axis=0).T).sum())


def string_pull(obs: Obstacles, pts: np.ndarray, R: float, step: float, stride: int = 2) -> np.ndarray:
    """Greedy farthest-visible shortcutting of a collision-free polyline (every kept segment verified exactly)."""
    out = [pts[0]]
    i, n = 0, len(pts)
    while i < n - 1:
        cand = np.unique(np.r_[np.arange(i + 1, n, stride), n - 1])
        ok = segment_margin(obs, np.repeat(pts[i][None], len(cand), 0), pts[cand], R, step) >= 0
        j = int(cand[np.nonzero(ok)[0].max()]) if ok.any() else i + 1
        out.append(pts[j])
        i = j
    return np.asarray(out)


def resample(poly: np.ndarray, ds: float) -> np.ndarray:
    seg = np.hypot(*np.diff(poly, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    t = np.linspace(0.0, s[-1], max(2, int(math.ceil(s[-1] / ds)) + 1))
    return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], 1)


def hausdorff(a: np.ndarray, b: np.ndarray, ds: float = 0.01) -> float:
    pa, pb = resample(a, ds), resample(b, ds)
    d = np.hypot(pa[:, None, 0] - pb[None, :, 0], pa[:, None, 1] - pb[None, :, 1])
    return float(max(d.min(1).max(), d.min(0).max()))


def polyline_distance(poly: np.ndarray, p: np.ndarray, ds: float = 0.005) -> np.ndarray:
    """(P,) distance from points to a polyline."""
    q = resample(poly, ds)
    return np.hypot(p[:, None, 0] - q[None, :, 0], p[:, None, 1] - q[None, :, 1]).min(1)
