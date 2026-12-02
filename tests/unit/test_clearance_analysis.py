"""AdaptiveSensing/scripts/clearance_analysis.py: clearance geometry on configurations with known distances, episode
statistics and the episode-averaged cumulative distribution (Kit-free)."""
import importlib.util
import math
import os

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_spec = importlib.util.spec_from_file_location("clearance_analysis",
                                               os.path.join(ROOT, "AdaptiveSensing", "scripts", "clearance_analysis.py"))
CA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CA)

BOX = {"name": "B", "cx": 0.0, "cy": 0.0, "length": 2.0, "thickness": 0.2, "yaw": 0.0}   # x in [-1, 1], y in [-0.1, 0.1]


def test_box_face_corner_inside():
    p = np.array([[0.0, 0.6], [1.3, 0.5], [0.5, 0.0], [-1.5, 0.0]])
    d = CA.wall_distances(p, [BOX])[:, 0]
    np.testing.assert_allclose(d, [0.5, math.hypot(0.3, 0.4), 0.0, 0.5], atol=1e-12)


def test_rotated_box():
    box = dict(BOX, yaw=math.pi / 2)                                  # now x in [-0.1, 0.1], y in [-1, 1]
    p = np.array([[0.6, 0.0], [0.0, 1.25], [0.4, 1.4]])
    d = CA.wall_distances(p, [box])[:, 0]
    np.testing.assert_allclose(d, [0.5, 0.25, 0.5], atol=1e-12)


def test_nearest_of_several_walls():
    far = dict(BOX, name="F", cy=3.0)
    d = CA.wall_distances(np.array([[0.0, 2.0]]), [BOX, far])
    np.testing.assert_allclose(d, [[1.9, 0.9]], atol=1e-12)
    assert d.min(1)[0] == pytest.approx(0.9)


def test_circles_tangent_overlap_inactive():
    p = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    centres = np.array([[[0.5, 0.0], [3.0, 0.0]],                    # 0.5 - 0.17 = 0.33
                        [[0.347, 0.0], [3.0, 0.0]],                  # tangent to a 0.177 m footprint: 0.177
                        [[0.1, 0.0], [3.0, 0.0]]])                   # inside: -0.07
    d = CA.obstacle_distances(p, centres, [0.17, 0.17], [True, True])
    np.testing.assert_allclose(d[:, 0], [0.33, 0.177, -0.07], atol=1e-12)
    np.testing.assert_allclose(d[:, 0] - 0.177, [0.153, 0.0, -0.247], atol=1e-12)
    d_inactive = CA.obstacle_distances(p, centres, [0.17, 0.17], [False, True])
    assert np.all(np.isinf(d_inactive[:, 0]))
    np.testing.assert_allclose(d_inactive.min(1), 3.0 - 0.17, atol=1e-12)


def test_matches_environment_geometry():
    """Same values as the environment's analytic clearance functions on random points and geometry."""
    torch = pytest.importorskip("torch")
    import sys
    sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))
    from st_nav.geometry import analytic2d as A
    rng = np.random.default_rng(0)
    walls = [{"cx": float(rng.uniform(-2, 2)), "cy": float(rng.uniform(-2, 2)), "length": float(rng.uniform(0.5, 3)),
              "thickness": 0.15, "yaw": float(rng.uniform(-math.pi, math.pi))} for _ in range(6)]
    p = rng.uniform(-3, 3, size=(500, 2))
    centres = rng.uniform(-3, 3, size=(500, 2, 2))
    ref_w = A.wall_clearance(torch.tensor(p), A.walls_from_specs([(w["cx"], w["cy"], w["length"], w["yaw"], w["thickness"])
                                                                   for w in walls], device="cpu").double()).numpy()
    circ = torch.cat([torch.tensor(centres), torch.full((500, 2, 1), 0.17, dtype=torch.float64)], -1)
    ref_c = A.circle_clearance(torch.tensor(p), circ).numpy()
    np.testing.assert_allclose(CA.wall_distances(p, walls).min(1), ref_w, atol=1e-6)
    np.testing.assert_allclose(CA.obstacle_distances(p, centres, [0.17, 0.17], [True, True]).min(1), ref_c, atol=1e-9)


def test_episode_stats():
    d = np.arange(21, dtype=float) / 10.0                               # 0.0 .. 2.0
    s = CA.episode_stats(d)
    assert s["min"] == 0.0 and s["mean"] == pytest.approx(1.0) and s["p05"] == pytest.approx(0.1)
    s = CA.episode_stats([np.inf, np.nan])
    assert all(math.isnan(v) for v in s.values())


def test_mean_ecdf_equal_weight_per_episode():
    short = [0.1, 0.3]                                                  # 2 rows
    long = [0.2] * 8 + [0.4] * 2                                        # 10 rows
    grid = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    F = CA.mean_ecdf([short, long], grid)
    np.testing.assert_allclose(F, [0.0, 0.25, 0.65, 0.9, 1.0])          # (F_short + F_long) / 2, not pooled rows
