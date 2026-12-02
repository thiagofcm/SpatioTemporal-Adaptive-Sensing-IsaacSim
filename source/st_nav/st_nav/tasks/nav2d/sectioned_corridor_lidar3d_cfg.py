"""Navigation env config for the sectioned corridor (st_nav.scenes.sectioned_corridor) with the fixed 3D LiDAR.

Same environment class, robot, dynamics, rewards, terminations, sensor (R4 mount, 139 x 34, 12 m, 4 Hz, noise) and
observation layout as CorridorNavLidar3DEnvCfg (NAV04 / NAV05); differs only in the scene and in what the corridor
requires:
  * scene_name "sectioned_corridor", layout below (st_nav.scenes.sectioned.config.LayoutCfg fields). Default corridor
    (since the empty A | poles | empty B redesign): 2.4 | 2.2 | 2.4 m = 7.0 m x 1.5 m inside (7.3 m x 1.8 m with the
    walls), zigzag base variant only, always in the middle section, its poles displaced per episode
    (pole_jitter_bank). NAV06-NAV13 used the 4-section 6.0 m corridor (their configs set it explicitly);
  * env_spacing 8.0 m;
  * goal_distance_norm 7.0 (max start-goal distance 6.23 m; NAV06-NAV13, 6.0 m corridor: 6.0);
  * episode_length_s 60 (shortest path ~6.25 m = 28 s at 0.22 m/s; NAV06-NAV13: 50 s for ~5.25 m).
Start / goal come from the layout sampler (start_pose_dr and goals do not apply to this scene): 7.0 m corridor:
episode categories over the start / goal regions A and B (layout.start_regions / episode_categories); 6.0 m corridor:
start x 0.4 m, goal 0.4 m from the far end, lateral positions uniform.
The sensor is the default 139 x 34 grid; any 3D preset (st_nav.sensors.ray_tables.LIDAR3D_PRESETS, e.g. the dense
15 x 10 and sparse 5 x 10 grids) or the 2D LiDAR (sensor lidar2d, obs_layout flat) can be selected through the
`lidar3d.*` / `sensor` overrides (Navigation/configs_3d/sensors/).
"""
from __future__ import annotations

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from st_nav.scenes.sectioned.config import ENV_SECTION_LENGTHS, LayoutCfg, env_layout_defaults

from .corridor_env_lidar3d_cfg import CorridorNavLidar3DEnvCfg


@configclass
class SectionedLayoutEnvCfg:
    """Env-level layout settings (subset of LayoutCfg; the rest keeps the validated defaults)."""
    section_lengths: tuple = ENV_SECTION_LENGTHS      # empty A | poles | empty B (4 values: the NAV06-NAV13 corridor)
    # layout sampling; None = the corridor's default (st_nav.scenes.sectioned.config.env_layout_defaults): 3 sections
    # (7.0 m): zigzag base variant only (probability 1; variability from pole_jitter_bank); 4 sections (6.0 m,
    # NAV06-NAV13): zigzag / diagonal / triangle 1/3 each, every variant
    family_probs: tuple | None = None
    family_variants: tuple | None = None               # ((family, (variant, ...)), ...); () = all variants
    # episode categories (docs/sectioned_corridor_7m.md); None = the corridor's default: 3 sections: regions A x 0.4-2.0,
    # B x 5.0-6.6 (y +-0.45), A->A / B->B / A->B / B->A 0.25 each, same-region goals >= 1.0 m from the start, heading
    # to the goal +- start_yaw_noise_deg; 4 sections: none (start_* / goal_* below). Override e.g.
    # layout.episode_categories: [[A, A, 0.5], [A, B, 0.5]]
    start_regions: tuple | None = None                 # ((name, x0, x1, y0, y1), ...), corridor frame
    episode_categories: tuple | None = None            # ((start region, goal region, probability), ...)
    min_goal_distance_same_region: float | None = None
    start_min_clearance: float = 0.0                   # start footprint clearance to poles / walls (needed for starts in the
    #                                                    pole section, e.g. region P); categories may add a 4th element:
    #                                                    their heading noise in deg (default start_yaw_noise_deg)
    p_poles_first: float = 0.5                         # 4-section corridor only
    # per-episode pole displacements from a validated bank (LayoutCfg.pole_jitter_bank); default: zigzag poles
    # displaced by U(+-10 cm) along / U(+-2 cm) across the corridor, constraint-checked (tools/zigzag_randomization_study.py
    # bank); "" = nominal templates (as NAV06-NAV13). Training draws only: the evaluation protocols (episodes below)
    # keep the nominal templates.
    pole_jitter_bank: str = "Navigation/layouts/zigzag_jitter/zigzag_dx10_dy2.json"
    # pole layout mode (LayoutCfg): "template" (default, every experiment up to NAV24) or "varsec_bank" (one layout of a
    # precomputed variable-section bank per episode; regions A / B / P follow its pole section; up to pole_pool_size poles)
    pole_layout_mode: str = "template"
    pole_bank: str = ""
    pole_bank_split: str = "train"
    pole_pool_size: int = 12
    bank_region_gap: float = 0.4
    start_x: float = 0.40
    start_y: tuple = (-0.30, 0.30)
    start_yaw_noise_deg: float = 10.0
    goal_x_from_end: float = 0.40
    goal_y: tuple = (-0.30, 0.30)
    # evaluation only: per-env fixed episodes (layout_id, start_x, start_y, start_yaw, goal_x, goal_y), corridor frame
    # (Navigation/evaluation/sectioned_protocol.py); None = layouts / starts / goals drawn per episode (training)
    episodes: tuple | None = None

    def to_layout_cfg(self) -> LayoutCfg:
        dflt = env_layout_defaults(self.section_lengths)
        fp = dflt["family_probs"] if self.family_probs is None else self.family_probs
        fv = dflt["family_variants"] if self.family_variants is None else self.family_variants
        sr = dflt["start_regions"] if self.start_regions is None else self.start_regions
        ec = dflt["episode_categories"] if self.episode_categories is None else self.episode_categories
        md = dflt["min_goal_distance_same_region"] if self.min_goal_distance_same_region is None \
            else self.min_goal_distance_same_region
        return LayoutCfg(section_lengths=tuple(self.section_lengths),
                         start_regions=tuple((str(r[0]), *(float(v) for v in r[1:])) for r in sr),
                         episode_categories=tuple((str(c[0]), str(c[1]), *(float(v) for v in c[2:])) for c in ec),
                         start_min_clearance=float(self.start_min_clearance),
                         min_goal_distance_same_region=float(md),
                         family_probs=tuple((str(f), float(p)) for f, p in fp),
                         family_variants=tuple((str(f), tuple(str(v) for v in vs)) for f, vs in fv),
                         p_poles_first=float(self.p_poles_first), pole_jitter_bank=str(self.pole_jitter_bank or ""),
                         start_x=float(self.start_x),
                         start_y=tuple(self.start_y), start_yaw_noise_deg=float(self.start_yaw_noise_deg),
                         goal_x_from_end=float(self.goal_x_from_end), goal_y=tuple(self.goal_y),
                         pole_layout_mode=str(self.pole_layout_mode), pole_bank=str(self.pole_bank or ""),
                         pole_bank_split=str(self.pole_bank_split), pole_pool_size=int(self.pole_pool_size),
                         bank_region_gap=float(self.bank_region_gap))


@configclass
class SectionedCorridorLidar3DEnvCfg(CorridorNavLidar3DEnvCfg):
    scene_name: str = "sectioned_corridor"
    layout: SectionedLayoutEnvCfg = SectionedLayoutEnvCfg()
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=8.0, replicate_physics=False)
    goal_distance_norm: float = 7.0
    episode_length_s: float = 60.0
