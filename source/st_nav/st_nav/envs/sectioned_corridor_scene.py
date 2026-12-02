"""Scene runtime of `sectioned_corridor` (st_nav.scenes.sectioned_corridor): CorridorScene with fixed walls derived
from the layout (3 sections: empty A | poles | empty B; or 4), a fixed pool of kinematic pole bodies, and per-episode layout / start / goal draws.

Everything not listed here is the validated CorridorScene path (robot, command model, contact sensor, LiDAR, floor,
episode seeds, resets, stepping).
  * build_scene_cfg: + MAX_POLES kinematic cylinders P1..P4 (pole radius / height of the layout; varsec_bank mode:
    layout.pole_pool_size cylinders), tracked ray-caster
    targets (their poses are re-read at every cast);
  * _reset_start_goal: layout draw = st_nav.scenes.sectioned.geometry.sample_episodes(layout, episode_seed): a pure
    function of the episode seed (crng, stream LAYOUT_STREAM), so a (seed, env, episode) always gives the same family,
    variant, section order, poles, start and goal. Active poles are posed at (x, y, h/2); unused ones are parked at
    the env origin, z = -2h (below the floor: no collision, never hit by the rays, which hit the floor first);
    CorridorSceneCfg.start_poses (evaluation) still overrides the start;
  * footprint_clearance: walls + active poles (+ moving obstacles if a subclass had any).
Must be imported after the app is launched.
"""
from __future__ import annotations

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import MultiMeshRayCasterCfg

from st_nav.envs.corridor_scene import CorridorScene
from st_nav.geometry.analytic2d import circle_clearance, wall_clearance
from st_nav.scenes import sectioned_corridor as SC
from st_nav.scenes.sectioned.geometry import MAX_POLES, build_geometry, enumerate_keys, sample_episodes

POLE_COLOR = (0.15, 0.15, 0.17)


class SectionedCorridorScene(CorridorScene):

    def _init_bank(self, cfg, device):
        super()._init_bank(cfg, device)
        self.layout = cfg.layout if cfg.layout is not None else SC.LAYOUT
        self.wall_specs = tuple(SC.walls_env_local(self.layout))
        self.x_offset = -self.layout.length / 2                       # corridor frame -> env-local
        # template mode: MAX_POLES bodies (unchanged scene); varsec_bank mode: the configured pool (unused poles parked)
        self.varsec = self.layout.pole_layout_mode == "varsec_bank"
        self.n_poles = int(self.layout.pole_pool_size) if self.varsec else MAX_POLES

    def build_scene_cfg(self, scene_cfg: InteractiveSceneCfg | None = None) -> InteractiveSceneCfg:
        sc = super().build_scene_cfg(scene_cfg)
        L = self.layout
        for i in range(self.n_poles):
            setattr(sc, f"p{i + 1}", RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/P{i + 1}",
                spawn=sim_utils.CylinderCfg(
                    radius=L.pole_radius, height=L.pole_height, axis="Z",
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                    mass_props=sim_utils.MassPropertiesCfg(mass=5.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=POLE_COLOR)),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -2.0 * L.pole_height))))
        self.lidar_cfg.targets = list(self.lidar_cfg.targets) + [
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr=f"{{ENV_REGEX_NS}}/P{i + 1}", track_mesh_transforms=True)
            for i in range(self.n_poles)]
        sc.lidar = self.lidar_cfg.raycaster_cfg()
        return sc

    def attach(self, scene, sim):
        n, dev = self.n, self.device
        self.poles = torch.zeros(n, self.n_poles, 3, device=dev)       # env-local [x, y, r]; r = 0: parked
        self.layout_family = torch.zeros(n, dtype=torch.long, device=dev)
        self.layout_variant = torch.zeros(n, dtype=torch.long, device=dev)
        self.layout_poles_first = torch.zeros(n, dtype=torch.bool, device=dev)
        self.episode_category = torch.full((n,), -1, dtype=torch.long, device=dev)   # index into layout.category_names
        if self.varsec:                                                # varsec_bank: the episode's bank layout
            self.bank_uid = torch.full((n,), -1, dtype=torch.long, device=dev)
            self.section = torch.zeros(n, 2, device=dev)                # pole section [x0, x1], corridor frame
            self.n_active_poles = torch.zeros(n, dtype=torch.long, device=dev)
            self.start_fallbacks = 0                                    # pole-section starts placed at the safe fallback
            self.start_unresolved = 0                                   # must stay 0 (no valid start and no fallback)
        super().attach(scene, sim)
        self.pole_bodies = [self.scene[f"p{i + 1}"] for i in range(self.n_poles)]
        draw = sample_episodes(self.layout, torch.zeros(1, dtype=torch.int64, device=dev))
        self.layout_families, self.layout_variants = draw["families"], draw["variants"]
        self.layout_orders = draw["orders"]                            # ("poles_middle",) or (poles_first, poles_second)
        self._forced = self._forced_episodes(self.cfg.layout_episodes) if self.cfg.layout_episodes else None

    def _forced_episodes(self, episodes):
        """Evaluation protocols: per-env fixed (layout_id, start x, y, yaw, goal x, y[, pole positions ((x, y), ...)]) in
        the corridor frame -> tensors in the draw's format (env-local poles / start / goal). Pole positions (sec3p_c180:
        displaced poles) replace the template's; their number must match the layout's."""
        if len(episodes) != self.n:
            raise ValueError(f"layout_episodes: {len(episodes)} entries for {self.n} envs")
        if self.varsec:
            return self._forced_bank_episodes(episodes)
        fam, var, first, poles, start, goal = [], [], [], [], [], []
        for lid, sx, sy, syaw, gx, gy, *rest in episodes:
            key = next((k for k in enumerate_keys(self.layout) if k.id == lid), None)
            if key is None:
                raise ValueError(f"layout_episodes: {lid!r} is not an active structural configuration")
            fi = self.layout_families.index(key.family)
            fam.append(fi)
            var.append(self.layout_variants[fi].index(key.variant))
            first.append(key.order != "poles_second")
            g = build_geometry(key, self.layout).poles
            if rest and rest[0]:                                         # explicit (displaced) pole positions
                pp = np.asarray(rest[0], dtype=float)
                if pp.shape != (len(g), 2):
                    raise ValueError(f"layout_episodes: {len(pp)} pole positions for {lid} ({len(g)} poles)")
                g = g.copy()
                g[:, :2] = pp
            p = torch.zeros(self.n_poles, 3)
            p[:len(g)] = torch.tensor(g, dtype=torch.float32)
            p[:len(g), 0] += self.x_offset
            poles.append(p)
            start.append((sx + self.x_offset, sy, syaw))
            goal.append((gx + self.x_offset, gy))
        dev = self.device
        return {"family_index": torch.tensor(fam, device=dev), "variant_index": torch.tensor(var, device=dev),
                "poles_first": torch.tensor(first, device=dev), "poles": torch.stack(poles).to(dev),
                "start": torch.tensor(start, dtype=torch.float32, device=dev),
                "goal": torch.tensor(goal, dtype=torch.float32, device=dev)}

    def _forced_bank_episodes(self, episodes):
        """varsec_bank evaluation protocols: per env (layout_id, start x, y, yaw, goal x, y, pole positions ((x, y), ...),
        (x0, x1), bank uid), corridor frame; any number of poles up to the pool size."""
        poles, start, goal, sec, uid, npl = [], [], [], [], [], []
        for lid, sx, sy, syaw, gx, gy, pp, (x0, x1), u in episodes:
            pp = np.asarray(pp, dtype=float).reshape(-1, 2)
            if len(pp) > self.n_poles:
                raise ValueError(f"layout_episodes: {len(pp)} poles for a pool of {self.n_poles}")
            p = torch.zeros(self.n_poles, 3)
            p[:len(pp), :2] = torch.tensor(pp, dtype=torch.float32)
            p[:len(pp), 0] += self.x_offset
            p[:len(pp), 2] = self.layout.pole_radius
            poles.append(p)
            start.append((sx + self.x_offset, sy, syaw))
            goal.append((gx + self.x_offset, gy))
            sec.append((x0, x1))
            uid.append(int(u))
            npl.append(len(pp))
        dev, n = self.device, len(episodes)
        return {"family_index": torch.zeros(n, dtype=torch.long, device=dev),
                "variant_index": torch.zeros(n, dtype=torch.long, device=dev),
                "poles_first": torch.ones(n, dtype=torch.bool, device=dev), "poles": torch.stack(poles).to(dev),
                "start": torch.tensor(start, dtype=torch.float32, device=dev),
                "goal": torch.tensor(goal, dtype=torch.float32, device=dev),
                "section": torch.tensor(sec, dtype=torch.float32, device=dev),
                "bank_uid": torch.tensor(uid, dtype=torch.long, device=dev),
                "n_poles": torch.tensor(npl, dtype=torch.long, device=dev)}

    def _reset_start_goal(self, env_ids: torch.Tensor):
        L, k, dev = self.layout, len(env_ids), self.device
        if self._forced is not None:                                   # evaluation protocol: fixed episode per env
            draw = {key: v[env_ids].clone() for key, v in self._forced.items()}
            draw["start"][:, 0] -= self.x_offset                       # back to the corridor frame (shifted below)
            draw["goal"][:, 0] -= self.x_offset
            draw["poles"][..., 0] = torch.where(draw["poles"][..., 2] > 0, draw["poles"][..., 0] - self.x_offset,
                                                draw["poles"][..., 0])
        else:
            draw = sample_episodes(L, self.episode_seed[env_ids])
        poles = draw["poles"]
        act = poles[..., 2] > 0
        poles[..., 0] = torch.where(act, poles[..., 0] + self.x_offset, torch.zeros_like(poles[..., 0]))
        poles[..., 1] = torch.where(act, poles[..., 1], torch.zeros_like(poles[..., 1]))
        self.poles[env_ids] = poles
        self.layout_family[env_ids] = draw["family_index"]
        self.layout_variant[env_ids] = draw["variant_index"]
        self.layout_poles_first[env_ids] = draw["poles_first"]
        self.episode_category[env_ids] = draw["category_index"] if "category_index" in draw else -1
        if self.varsec:
            self.bank_uid[env_ids] = draw["bank_uid"]
            self.section[env_ids] = draw["section"].to(self.section.dtype)
            self.n_active_poles[env_ids] = draw["n_poles"]
            if "start_fallback" in draw:
                self.start_fallbacks += int(draw["start_fallback"].sum())
                self.start_unresolved += int(draw["start_unresolved"].sum())
        start = draw["start"].clone()
        start[:, 0] += self.x_offset
        if self.cfg.start_poses is not None:                           # evaluation override (as CorridorScene)
            start = torch.tensor(self.cfg.start_poses, dtype=torch.float32, device=dev)[env_ids]
        self.start[env_ids] = start
        goal = draw["goal"].clone()
        goal[:, 0] += self.x_offset
        self.goal[env_ids] = goal
        org = self.origins[env_ids]
        h = L.pole_height
        quat = torch.zeros(k, 4, device=dev)
        quat[:, 0] = 1.0
        for i, body in enumerate(self.pole_bodies):
            z = torch.where(act[:, i], torch.full((k,), h / 2, device=dev), torch.full((k,), -2.0 * h, device=dev))
            pose = torch.cat([org[:, :2] + poles[:, i, :2], z[:, None], quat], 1)
            body.write_root_pose_to_sim(pose, env_ids=env_ids)

    def pole_circles(self) -> torch.Tensor:
        """(N, MAX_POLES, 3) env-local [cx, cy, r] of the current episode's poles (r = 0: parked)."""
        return self.poles

    def episode_categories(self, env_ids=None) -> list:
        """Episode category per env ('A->B', ...); '' for the 6.0 m corridor and for forced (evaluation) episodes."""
        ids = range(self.n) if env_ids is None else [int(i) for i in env_ids]
        names, c = self.layout.category_names, self.episode_category.tolist()
        return [names[c[i]] if c[i] >= 0 else "" for i in ids]

    def layout_ids(self, env_ids=None) -> list:
        """Structural configuration id per env (e.g. 'zigzag-mirror_poles_middle', 'zigzag-mirror_poles_first')."""
        ids = range(self.n) if env_ids is None else [int(i) for i in env_ids]
        if self.varsec:
            u = self.bank_uid.tolist()
            return [f"varsec-{u[i]}" for i in ids]
        f, v, o = self.layout_family.tolist(), self.layout_variant.tolist(), self.layout_poles_first.tolist()
        return [f"{self.layout_families[f[i]]}-{self.layout_variants[f[i]][v[i]]}_{self.layout_orders[0] if o[i] else self.layout_orders[-1]}"
                for i in ids]

    def footprint_clearance(self) -> torch.Tensor:
        p, _ = self.robot_pose2d()
        c = torch.minimum(wall_clearance(p, self.walls), circle_clearance(p, self.poles))
        circ = self.obstacle_circles()
        if circ is not None:
            c = torch.minimum(c, circle_clearance(p, circ))
        return c - self.cfg.footprint_radius
