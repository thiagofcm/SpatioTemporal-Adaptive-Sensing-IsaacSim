"""Configuration of the simplified sectioned corridor (Kit-free).

Corridor: straight, fixed walls, four sections: start | intermediate | intermediate | goal. One intermediate section
holds a predefined pole arrangement, the other is empty; their order is drawn per episode.

Frame ("corridor frame"): x along the corridor from the inner face of the start end-wall (x = 0) to the inner face of
the goal end-wall (x = length); y lateral, +y = left when travelling towards the goal; free interior
y in [-width / 2, width / 2]. The Isaac Lab scene will place the corridor centred in its env cell
(env-local x = x - length / 2).

Robot constants: FOOTPRINT_RADIUS / SAFETY_MARGIN are the values of st_nav.envs.corridor_scene (a Kit module that cannot
be imported here); tests/unit/test_sectioned_layout.py cross-checks them against that file.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

from st_nav import config as _C
from st_nav.scenes._common import WALL_THICKNESS

FOOTPRINT_RADIUS = 0.177       # m, TB4 bumper (st_nav.envs.corridor_scene.FOOTPRINT_RADIUS)
SAFETY_MARGIN = 0.05           # m, collision threshold margin (st_nav.envs.corridor_scene.SAFETY_MARGIN)
ORDERS = ("poles_first", "poles_second")     # start | poles | empty | goal, and start | empty | poles | goal


@dataclass(frozen=True)
class LayoutCfg:
    # ---- corridor ----
    section_lengths: tuple = (0.8, 2.2, 2.2, 0.8)    # m: start, intermediate, intermediate, goal (6.0 m)
    width: float = 1.50                              # m, free interior
    wall_thickness: float = WALL_THICKNESS           # m, as the existing scenes (0.15)
    wall_height: float = _C.WALL_HEIGHT              # m, as the existing scenes (0.6)
    # ---- robot ----
    footprint_radius: float = FOOTPRINT_RADIUS
    safety_margin: float = SAFETY_MARGIN
    # ---- poles ----
    pole_radius: float = 0.04                        # m (8 cm diameter)
    pole_height: float = 0.60                        # m, as the walls
    # family -> probability (explicit; variants of a family are equally likely). See templates.FAMILIES.
    family_probs: tuple = (("zigzag", 1 / 3), ("diagonal", 1 / 3), ("triangle", 1 / 3), ("row", 0.0))
    p_poles_first: float = 0.5
    # per-episode pole displacements: path of a validated displacement bank (tools/zigzag_randomization_study.py bank;
    # repo-relative or absolute) for the bank's family, drawn uniformly per episode; "" = nominal templates
    pole_jitter_bank: str = ""
    # ---- start / goal (lateral randomization; x fixed) ----
    start_x: float = 0.40                            # m from the start end-wall
    start_y: tuple = (-0.30, 0.30)
    start_yaw_noise_deg: float = 10.0                # yaw = 0 (towards the goal) +- this, as the existing start-pose DR
    goal_x_from_end: float = 0.40                    # m from the goal end-wall
    goal_y: tuple = (-0.30, 0.30)
    goal_tolerance: float = 0.20                     # m, env goal tolerance (CorridorNavEnvCfg.goal_tolerance)
    region_margin: float = 0.05                      # m, start / goal sets need clearance >= R + this
    # ---- validation ----
    grid_resolution: float = 0.01                    # m, configuration-space grid
    segment_step: float = 0.005                      # m, sampling of exact segment checks
    fabrication_min_gap: float = 0.03                # m, a pole surface closer than this to a wall is rejected
    min_pole_deviation: float = 0.10                 # m, Hausdorff path deviation for "poles require a trajectory change"
    # ---- sensing indicators (idealized, horizontal plane; current FoV / range, planned column counts) ----
    lidar_hfov_deg: float = 28.0
    lidar_range: float = 12.0
    dense_columns: int = 15
    sparse_columns: int = 5

    def __post_init__(self):
        if len(self.section_lengths) != 4 or any(s <= 0 for s in self.section_lengths):
            raise ValueError("section_lengths: four positive lengths (start, intermediate, intermediate, goal)")
        p = [q for _, q in self.family_probs]
        if any(q < 0 for q in p) or not math.isclose(sum(p), 1.0, abs_tol=1e-6):
            raise ValueError("family_probs must be non-negative and sum to 1")

    # ------------------------------------------------------------------ derived
    @property
    def length(self) -> float:
        return float(sum(self.section_lengths))

    @property
    def section_bounds(self) -> tuple:
        b, x = [], 0.0
        for s in self.section_lengths:
            b.append((x, x + s))
            x += s
        return tuple(b)

    @property
    def effective_radius(self) -> float:
        """R: configuration-space inflation (footprint + safety margin) = 0.227 m."""
        return self.footprint_radius + self.safety_margin

    @property
    def pole_inflated_radius(self) -> float:
        return self.pole_radius + self.effective_radius

    @property
    def start_region(self) -> tuple:
        """(x0, x1, y0, y1) of the start positions (a lateral segment)."""
        return (self.start_x, self.start_x, *self.start_y)

    @property
    def goal_region(self) -> tuple:
        gx = self.length - self.goal_x_from_end
        return (gx, gx, *self.goal_y)

    @property
    def start_center(self) -> tuple:
        return (self.start_x, sum(self.start_y) / 2)

    @property
    def goal_center(self) -> tuple:
        return (self.length - self.goal_x_from_end, sum(self.goal_y) / 2)

    def guaranteed_detection_distance(self, columns: int) -> float:
        """Distance below which a pole cannot fit between two adjacent columns (uniform columns incl. both FoV ends)."""
        dtheta = math.radians(self.lidar_hfov_deg) / (columns - 1)
        return self.pole_radius / math.tan(dtheta / 2)

    def to_dict(self) -> dict:
        def conv(v):
            return [conv(x) for x in v] if isinstance(v, tuple) else v
        d = {k: conv(v) for k, v in asdict(self).items()}
        if not d["pole_jitter_bank"]:                  # unused: omitted, so digests of nominal layouts are unchanged
            del d["pole_jitter_bank"]
        return d

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]

    @staticmethod
    def from_dict(d: dict) -> "LayoutCfg":
        def conv(v):
            return tuple(conv(x) for x in v) if isinstance(v, list) else v
        return LayoutCfg(**{k: conv(v) for k, v in d.items()})
