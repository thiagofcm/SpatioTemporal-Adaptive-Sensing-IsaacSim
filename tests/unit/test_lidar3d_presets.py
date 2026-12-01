"""Named 3D LiDAR presets (st_nav.sensors.ray_tables.LIDAR3D_PRESETS): ray counts, angular grids (endpoints included),
identical elevations for dense / sparse, shared parameters, equivalence of the high-resolution preset with the NAV05
sensor, and the YAML selection snippets (Navigation/configs_3d/sensors/)."""
import math
import os
import sys

import numpy as np
import pytest
import yaml

sys.dont_write_bytecode = True
from st_nav.sensors.ray_tables import LIDAR3D_PRESETS, grid_pattern, lidar3d_preset_grid  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SHARED = ("h_fov_deg", "v_fov_deg", "ray_order", "mount_pos", "mount_rpy_deg", "range_max", "range_min", "noise_type",
          "noise_sigma", "period_s", "include_floor")


@pytest.mark.parametrize("name,cols,rows,dh,dv", [("r4_dense_15x10", 15, 10, 2.0, 14 / 9), ("r4_sparse_5x10", 5, 10, 7.0, 14 / 9)])
def test_new_grids(name, cols, rows, dh, dv):
    az, el, gr, gc = lidar3d_preset_grid(name)
    assert len(az) == len(el) == rows * cols
    A = np.array(az).reshape(rows, cols)
    E = np.array(el).reshape(rows, cols)
    assert np.allclose(A, A[0]) and np.allclose(E.T, E[:, 0])                  # rectangular grid, row-major top-left
    assert np.allclose(A[0], np.linspace(14.0, -14.0, cols))                    # endpoints included, left = +azimuth
    assert np.allclose(E[:, 0], np.linspace(7.0, -7.0, rows))
    assert np.allclose(-np.diff(A[0]), dh) and np.allclose(-np.diff(E[:, 0]), dv)
    assert gr == [r for r in range(rows) for _ in range(cols)] and gc == list(range(cols)) * rows


def test_dense_and_sparse_differ_only_horizontally():
    d, s = LIDAR3D_PRESETS["r4_dense_15x10"], LIDAR3D_PRESETS["r4_sparse_5x10"]
    assert {k for k in d if d[k] != s[k]} == {"cols"}
    _, el_d, _, _ = lidar3d_preset_grid("r4_dense_15x10")
    _, el_s, _, _ = lidar3d_preset_grid("r4_sparse_5x10")
    assert sorted(set(el_d)) == sorted(set(el_s))                               # identical elevations (exact)


def test_shared_parameters_equal_the_existing_sensor():
    hr = LIDAR3D_PRESETS["r4_139x34"]
    for name in ("r4_dense_15x10", "r4_sparse_5x10"):
        assert all(LIDAR3D_PRESETS[name][k] == hr[k] for k in SHARED), name
    assert hr["mount_pos"] == (0.0, 0.0, 0.40) and hr["mount_rpy_deg"] == (0.0, 6.75, 0.0)
    assert hr["range_max"] == 12.0 and hr["noise_sigma"] == 0.01 and hr["period_s"] == 0.25


def test_high_resolution_preset_is_the_nav05_sensor():
    """r4_139x34 = the NAV05 config's lidar3d block = the default grid of the existing sensor (cell centres)."""
    exp = yaml.safe_load(open(os.path.join(ROOT, "Navigation/configs_3d/NAV05_chase-ob1ob2_lidar3d-r4_cnn-from-nav04.yaml")))
    nav05 = {k.split(".", 1)[1]: v for k, v in exp["env"].items() if k.startswith("lidar3d.")}
    hr = LIDAR3D_PRESETS["r4_139x34"]
    for k, v in nav05.items():
        assert (tuple(v) if isinstance(v, list) else v) == hr[k], k
    assert lidar3d_preset_grid("r4_139x34") == grid_pattern()                    # historical defaults


@pytest.mark.parametrize("name", sorted(LIDAR3D_PRESETS))
def test_yaml_snippets_match_presets(name):
    snip = yaml.safe_load(open(os.path.join(ROOT, f"Navigation/configs_3d/sensors/lidar3d_{name}.yaml")))["env"]
    assert snip["sensor"] == "lidar3d" and snip["obs_layout"] == "image"
    vals = {k.split(".", 1)[1]: v for k, v in snip.items() if k.startswith("lidar3d.")}
    p = LIDAR3D_PRESETS[name]
    assert set(vals) == set(p)
    for k, v in vals.items():
        assert (tuple(v) if isinstance(v, list) else v) == p[k], k


def test_guaranteed_pole_detection_distances():
    """8 cm pole: cannot fit between adjacent columns below r / tan(dtheta / 2): dense 2.29 m, sparse 0.65 m."""
    for name, d in (("r4_dense_15x10", 2.29), ("r4_sparse_5x10", 0.65)):
        az, _, _, _ = lidar3d_preset_grid(name)
        step = math.radians(abs(az[0] - az[1]))
        assert math.isclose(0.04 / math.tan(step / 2), d, abs_tol=0.01)
