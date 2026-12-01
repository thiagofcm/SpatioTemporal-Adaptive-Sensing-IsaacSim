"""Navigation env config for the sectioned corridor (st_nav.scenes.sectioned_corridor) with the fixed 3D LiDAR.

Same environment class, robot, dynamics, rewards, terminations, sensor (R4 mount, 139 x 34, 12 m, 4 Hz, noise) and
observation layout as CorridorNavLidar3DEnvCfg (NAV04 / NAV05); differs only in the scene and in what the shorter
corridor requires:
  * scene_name "sectioned_corridor", layout below (st_nav.scenes.sectioned.config.LayoutCfg fields);
  * env_spacing 8.0 m (the corridor with walls is 6.3 m x 1.8 m);
  * goal_distance_norm 6.0 (max start-goal distance 5.23 m; the S-corridor value 7.0 would compress the feature);
  * episode_length_s 50 (shortest path ~5.2 m = 24 s at 0.22 m/s; S-corridor: 70 s for ~6.9 m).
Start / goal come from the layout sampler (start_pose_dr and goals do not apply to this scene).
The sensor is the default 139 x 34 grid; any 3D preset (st_nav.sensors.ray_tables.LIDAR3D_PRESETS, e.g. the dense
15 x 10 and sparse 5 x 10 grids) or the 2D LiDAR (sensor lidar2d, obs_layout flat) can be selected through the
`lidar3d.*` / `sensor` overrides (Navigation/configs_3d/sensors/).
"""
from __future__ import annotations

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from st_nav.scenes.sectioned.config import LayoutCfg

from .corridor_env_lidar3d_cfg import CorridorNavLidar3DEnvCfg


@configclass
class SectionedLayoutEnvCfg:
    """Env-level layout settings (subset of LayoutCfg; the rest keeps the validated defaults)."""
    section_lengths: tuple = (0.8, 2.2, 2.2, 0.8)
    family_probs: tuple = (("zigzag", 1 / 3), ("diagonal", 1 / 3), ("triangle", 1 / 3), ("row", 0.0))
    p_poles_first: float = 0.5
    # per-episode pole displacements from a validated bank (LayoutCfg.pole_jitter_bank); default: zigzag poles
    # displaced by U(+-10 cm) along / U(+-2 cm) across the corridor, constraint-checked (tools/zigzag_randomization_study.py
    # bank); "" = nominal templates (as NAV06-NAV13). Training draws only: the evaluation protocols (episodes below)
    # keep the nominal templates.
    pole_jitter_bank: str = "Navigation/layouts/zigzag_jitter/zigzag_dx10_dy2.json"
    start_x: float = 0.40
    start_y: tuple = (-0.30, 0.30)
    start_yaw_noise_deg: float = 10.0
    goal_x_from_end: float = 0.40
    goal_y: tuple = (-0.30, 0.30)
    # evaluation only: per-env fixed episodes (layout_id, start_x, start_y, start_yaw, goal_x, goal_y), corridor frame
    # (Navigation/evaluation/sectioned_protocol.py); None = layouts / starts / goals drawn per episode (training)
    episodes: tuple | None = None

    def to_layout_cfg(self) -> LayoutCfg:
        return LayoutCfg(section_lengths=tuple(self.section_lengths),
                         family_probs=tuple((str(f), float(p)) for f, p in self.family_probs),
                         p_poles_first=float(self.p_poles_first), pole_jitter_bank=str(self.pole_jitter_bank or ""),
                         start_x=float(self.start_x),
                         start_y=tuple(self.start_y), start_yaw_noise_deg=float(self.start_yaw_noise_deg),
                         goal_x_from_end=float(self.goal_x_from_end), goal_y=tuple(self.goal_y))


@configclass
class SectionedCorridorLidar3DEnvCfg(CorridorNavLidar3DEnvCfg):
    scene_name: str = "sectioned_corridor"
    layout: SectionedLayoutEnvCfg = SectionedLayoutEnvCfg()
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=8.0, replicate_physics=False)
    goal_distance_norm: float = 6.0
    episode_length_s: float = 50.0
