"""Configuration of the simplified sectioned corridor (Kit-free).

Corridor: straight, fixed walls, sections along x (section_lengths):
  * three sections: empty A | poles | empty B. The pole arrangement is always in the middle section (order
    "poles_middle"); this is the environment default (SectionedLayoutEnvCfg: 2.4 | 2.2 | 2.4 m, 7.0 m);
  * four sections (LayoutCfg default, the validated design of sectioned_v2): start | intermediate | intermediate | goal;
    one intermediate section holds the poles, the other is empty; their order is drawn per episode (p_poles_first).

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
ORDERS = ("poles_first", "poles_second")     # 4 sections: start | poles | empty | goal, and start | empty | poles | goal
ORDER_MIDDLE = "poles_middle"                 # 3 sections: empty A | poles | empty B
POLE_SECTION = {"poles_first": 1, "poles_second": 2, ORDER_MIDDLE: 1}     # order -> index of the pole section
ENV_SECTION_LENGTHS = (2.4, 2.2, 2.4)        # m, the environment's default corridor: empty A | poles | empty B (7.0 m)
# layout sampling of the 3-section (7.0 m) corridor: the zigzag base variant only (variability from the pole
# displacement bank); the 4-section corridor keeps the LayoutCfg defaults (3 families, all variants)
ENV3_FAMILY_PROBS = (("zigzag", 1.0), ("diagonal", 0.0), ("triangle", 0.0), ("row", 0.0))
ENV3_FAMILY_VARIANTS = (("zigzag", ("base",)),)
# episode sampling of the 3-section corridor (docs/sectioned_corridor_7m.md): start / goal regions (name, x0, x1, y0, y1)
# in the corridor frame, categories (start region, goal region, probability), same-region minimum distance
ENV3_START_REGIONS = (("A", 0.4, 2.0, -0.45, 0.45), ("B", 5.0, 6.6, -0.45, 0.45))
ENV3_EPISODE_CATEGORIES = (("A", "A", 0.25), ("B", "B", 0.25), ("A", "B", 0.25), ("B", "A", 0.25))
ENV3_MIN_GOAL_DISTANCE = 1.0


def env_layout_defaults(section_lengths) -> dict:
    """Corridor-dependent layout sampling defaults of the environment (family_probs, family_variants)."""
    if len(section_lengths) == 3:
        return {"family_probs": ENV3_FAMILY_PROBS, "family_variants": ENV3_FAMILY_VARIANTS,
                "start_regions": ENV3_START_REGIONS, "episode_categories": ENV3_EPISODE_CATEGORIES,
                "min_goal_distance_same_region": ENV3_MIN_GOAL_DISTANCE}
    return {"family_probs": LayoutCfg.family_probs, "family_variants": (), "start_regions": (), "episode_categories": (),
            "min_goal_distance_same_region": LayoutCfg.min_goal_distance_same_region}


@dataclass(frozen=True)
class LayoutCfg:
    # ---- corridor ----
    section_lengths: tuple = (0.8, 2.2, 2.2, 0.8)    # m: start, intermediate, intermediate, goal (6.0 m); or 3 sections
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
    # ---- pole layout mode ----
    # "template" (default): families / variants / jitter bank above (every experiment up to NAV24).
    # "varsec_bank": per episode, one layout of a precomputed variable-section bank (tools/build_varsec_layout_banks.py):
    # configuration (section length, pole count) uniform, then a layout uniform within it; the pole section
    # [x0, x1] and the start / goal regions follow the layout: A = [A.x0, x0 - bank_region_gap],
    # B = [x1 + bank_region_gap, B.x1], P = [x0, x1] (lateral bounds and outer ends from start_regions); up to
    # pole_pool_size poles, unused ones parked. The template fields above are then unused.
    pole_layout_mode: str = "template"
    pole_bank: str = ""                   # bank directory (manifest.json + <split>.npz)
    pole_bank_split: str = "train"        # train | val | test
    pole_pool_size: int = 12              # pole bodies in varsec_bank mode (template mode: MAX_POLES)
    bank_region_gap: float = 0.4          # m between the pole section and the A / B regions
    # optional restriction of the variants of a family: ((family, (variant, ...)), ...); unlisted families keep all
    # their distinct variants (equally likely); () = no restriction
    family_variants: tuple = ()
    # ---- episode categories (region-based start / goal; overrides start_* / goal_* below when set) ----
    # start_regions: ((name, x0, x1, y0, y1), ...) corridor frame, robot-centre bounds; episode_categories: ((start
    # region, goal region, probability), ...). Per episode: category ~ probabilities; start uniform in its region (for
    # same-region categories, uniform over the positions that admit a goal >= min_goal_distance_same_region away);
    # goal uniform over the goal region minus the disc of that radius (same region) or the whole region; heading =
    # direction to the goal + U(+-start_yaw_noise_deg). () = the start / goal rule below.
    start_regions: tuple = ()
    episode_categories: tuple = ()
    # minimum start-goal distance: same-region categories, and any category whose goal region comes closer to the start
    # than this (e.g. starts inside the pole section); cross-region A <-> B episodes (>= 3 m apart) are unaffected
    min_goal_distance_same_region: float = 1.0
    # start positions need this footprint clearance (m) to the episode's (displaced) poles and the walls; 0 = no check
    # (regions clear of the poles). Required > 0 for start regions overlapping a pole section.
    start_min_clearance: float = 0.0
    # categories may carry a 4th element: their heading noise (deg) instead of start_yaw_noise_deg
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
        if len(self.section_lengths) not in (3, 4) or any(s <= 0 for s in self.section_lengths):
            raise ValueError("section_lengths: three (empty A, poles, empty B) or four (start, intermediate, "
                             "intermediate, goal) positive lengths")
        p = [q for _, q in self.family_probs]
        if any(q < 0 for q in p) or not math.isclose(sum(p), 1.0, abs_tol=1e-6):
            raise ValueError("family_probs must be non-negative and sum to 1")
        self._check_regions()
        from .templates import variants
        for f, vs in self.family_variants:
            if not vs or any(v not in variants(f) for v in vs):
                raise ValueError(f"family_variants: {f}: {vs} must be a non-empty subset of {list(variants(f))}")
        if self.pole_layout_mode not in ("template", "varsec_bank"):
            raise ValueError(f"pole_layout_mode: template | varsec_bank, got {self.pole_layout_mode!r}")
        if self.pole_layout_mode == "varsec_bank":
            if not self.pole_bank or self.pole_bank_split not in ("train", "val", "test"):
                raise ValueError("varsec_bank: pole_bank (directory) and pole_bank_split (train | val | test) needed")
            if len(self.section_lengths) != 3 or {"A", "B", "P"} - {r[0] for r in self.start_regions}:
                raise ValueError("varsec_bank: 3-section corridor with start regions A, B and P")
            if self.start_min_clearance <= 0:
                raise ValueError("varsec_bank: start_min_clearance > 0 (pole-section starts)")

    # ------------------------------------------------------------------ derived
    @property
    def length(self) -> float:
        return float(sum(self.section_lengths))

    def _check_regions(self):
        names = [r[0] for r in self.start_regions]
        if len(set(names)) != len(names):
            raise ValueError("start_regions: duplicate names")
        for n, x0, x1, y0, y1 in self.start_regions:
            if not (0 <= x0 < x1 <= self.length and -self.width / 2 <= y0 < y1 <= self.width / 2):
                raise ValueError(f"start_regions: {n} {(x0, x1, y0, y1)} outside the corridor")
        if bool(self.start_regions) != bool(self.episode_categories):
            raise ValueError("start_regions and episode_categories must be set together")
        if self.episode_categories:
            if any(len(c) not in (3, 4) for c in self.episode_categories):
                raise ValueError("episode_categories: (start region, goal region, probability[, heading noise deg])")
            p = [c[2] for c in self.episode_categories]
            if any(q < 0 for q in p) or not math.isclose(sum(p), 1.0, abs_tol=1e-6):
                raise ValueError("episode_categories: probabilities must be non-negative and sum to 1")
            reg = {r[0]: r for r in self.start_regions}
            for a, b, q, *_ in self.episode_categories:
                if a not in reg or b not in reg:
                    raise ValueError(f"episode_categories: unknown region in {(a, b)}")
                _, x0, x1, y0, y1 = reg[a]
                if a == b and q > 0 and math.hypot(x1 - x0, y1 - y0) <= self.min_goal_distance_same_region:
                    raise ValueError(f"region {a}: no start admits a goal >= {self.min_goal_distance_same_region} m away")
            starts = {c[0] for c in self.episode_categories if c[2] > 0}
            poles = [self.section_bounds[i] for i in sorted({POLE_SECTION[o] for o in self.orders})]
            for n in starts:
                _, x0, x1, _, _ = reg[n]
                if any(x0 < p1 and x1 > p0 for p0, p1 in poles) and self.start_min_clearance <= 0:
                    raise ValueError(f"start region {n} overlaps the pole section: set start_min_clearance > 0")

    @property
    def category_names(self) -> tuple:
        return tuple(f"{c[0]}->{c[1]}" for c in self.episode_categories)

    @property
    def goal_region_names(self) -> set:
        return {c[1] for c in self.episode_categories}

    def category_heading_noise_deg(self, c) -> float:
        return float(c[3]) if len(c) > 3 else float(self.start_yaw_noise_deg)

    @property
    def orders(self) -> tuple:
        """Section orders (where the poles are) of this corridor."""
        return (ORDER_MIDDLE,) if len(self.section_lengths) == 3 else ORDERS

    def order_probability(self, order: str) -> float:
        if len(self.section_lengths) == 3:
            return 1.0 if order == ORDER_MIDDLE else 0.0
        return self.p_poles_first if order == "poles_first" else 1.0 - self.p_poles_first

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
        for k in ("pole_jitter_bank", "family_variants", "start_regions", "episode_categories"):
            if not d[k]:                               # unused: omitted, so digests of earlier layouts are unchanged
                del d[k]
        if not self.start_regions:
            del d["min_goal_distance_same_region"]
        if not self.start_min_clearance:
            del d["start_min_clearance"]
        if self.pole_layout_mode == "template":        # default mode: omitted, so digests of earlier layouts are unchanged
            for k in ("pole_layout_mode", "pole_bank", "pole_bank_split", "pole_pool_size", "bank_region_gap"):
                del d[k]
        return d

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]

    @staticmethod
    def from_dict(d: dict) -> "LayoutCfg":
        def conv(v):
            return tuple(conv(x) for x in v) if isinstance(v, list) else v
        return LayoutCfg(**{k: conv(v) for k, v in d.items()})
