"""Sensor-level validation of a 3D LiDAR preset in the sectioned corridor (one process per preset; identical seeds give
identical layouts and robot poses, so tools/compare_lidar_resolutions.py can compare the presets ray by ray).

    isaacrun -g <gpu> -- python tests/sim/lidar3d_resolution_validation.py --headless --preset r4_dense_15x10
    (presets: st_nav.sensors.ray_tables.LIDAR3D_PRESETS: r4_139x34 | r4_dense_15x10 | r4_sparse_5x10)

R1 structure: rays per acquisition, grid shape, observation {"policy": 7, "lidar": (1, rows, cols)}
R2 directions: sensor-frame azimuth / elevation = the preset grid (endpoints included); the ray caster casts exactly
   these directions rotated by the mount (no 4726-ray scan underneath); mount / offset = R4
R3 shared parameters: range, noise model, period, floor target; acquisition steps over 40 control steps (4 Hz,
   control-quantized) -> compared across presets
R4 pose sweep (noise off): per env layout, robot poses on a grid (x every 0.2 m, y in {-0.3, 0, 0.3}, yaw in
   {-20, 0, 20} deg; poses with footprint clearance <= 1 cm marked invalid); per pose: clean ranges vs the analytic
   oracle (walls, pole cylinders, floor), the pole each ray hits, sensor origin and base orientation (points are
   origin + R(quat) dirs_b * range)
R5 noise on (same poses, keyed noise of the env): observed ranges
Writes <out>/<preset>.npz and <out>/<preset>.json.
"""
import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
p = argparse.ArgumentParser()
p.add_argument("--preset", required=True)
p.add_argument("--num_envs", type=int, default=24)
p.add_argument("--seed", type=int, default=7)
p.add_argument("--out", default=os.path.join(ROOT, "tests", "sim", "results", "lidar3d_resolutions"))
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import st_nav.tasks.nav2d  # noqa: E402,F401
from isaaclab.utils.math import quat_apply  # noqa: E402
from st_nav.geometry.analytic3d import raycast_3d  # noqa: E402
from st_nav.sensors.lidar import apply_lidar3d_preset  # noqa: E402
from st_nav.sensors.ray_tables import LIDAR3D_PRESETS, lidar3d_preset_grid, rpy_to_quat_wxyz  # noqa: E402
from st_nav.tasks.nav2d.sectioned_corridor_lidar3d_cfg import SectionedCorridorLidar3DEnvCfg  # noqa: E402

os.makedirs(args.out, exist_ok=True)
PR = LIDAR3D_PRESETS[args.preset]
cfg = SectionedCorridorLidar3DEnvCfg()
apply_lidar3d_preset(cfg.lidar3d, args.preset)
cfg.scene.num_envs, cfg.sim.device, cfg.seed = args.num_envs, args.device, args.seed
cfg.lidar_noise = False                                         # R1-R4 noise-free; R5 switches the noise on
genv = gym.make("STNav-TB4-SectionedCorridor-Lidar3D-v0", cfg=cfg)
_IM = torch.inference_mode()
_IM.__enter__()
u = genv.unwrapped
corr, N, dev = u.corr, u.num_envs, u.device
lid, rc, L = corr.lidar, corr.scene["lidar"], corr.layout
checks, res = {}, {"preset": args.preset, "num_envs": N, "seed": args.seed}


def ok(name, cond, detail=None):
    checks[name] = {"pass": bool(cond), "detail": detail}
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {json.dumps(detail, default=str) if detail is not None else ''}", flush=True)


def settle():
    u.scene.write_data_to_sim()
    u.sim.step(render=False)
    u.scene.update(u.physics_dt)


obs, _ = genv.reset()
rows, cols = PR["rows"], PR["cols"]
R = rows * cols
# ------------------------------------------------------------------------------------------------ R1 structure
ok("R1_rays_and_observation", lid.num_rays == R and tuple(lid.cfg.grid_shape) == (rows, cols)
   and tuple(obs["lidar"].shape) == (N, 1, rows, cols) and tuple(obs["policy"].shape) == (N, 7)
   and rc.ray_directions.shape[1] == R,
   {"num_rays": lid.num_rays, "grid_shape": list(lid.cfg.grid_shape), "lidar_obs": list(obs["lidar"].shape),
    "raycaster_rays": int(rc.ray_directions.shape[1])})
# ------------------------------------------------------------------------------------------------ R2 directions
az, el, gr, gc = lidar3d_preset_grid(args.preset)
ds = lid.dirs_s
az_s = torch.rad2deg(torch.atan2(ds[:, 1], ds[:, 0])).cpu().numpy()
el_s = torch.rad2deg(torch.asin(ds[:, 2].clamp(-1, 1))).cpu().numpy()
ang_err = max(float(np.abs(az_s - np.array(az)).max()), float(np.abs(el_s - np.array(el)).max()))
rc_err = float((rc.ray_directions[0] - lid.dirs_b).abs().max())
q = rpy_to_quat_wxyz(PR["mount_rpy_deg"])
off_err = max(float(np.abs(np.array(rc.cfg.offset.pos) - np.array(PR["mount_pos"])).max()),
              float(np.abs(np.array(rc.cfg.offset.rot) - np.array(q)).max()))
ok("R2_angular_coordinates", ang_err < 1e-4 and rc_err < 1e-6 and off_err < 1e-9,
   {"max_angle_err_deg": ang_err, "raycaster_vs_rotated_grid": rc_err, "mount_offset_err": off_err,
    "azimuths_deg": sorted(set(round(a, 4) for a in az), reverse=True), "elevations_deg": sorted(set(round(e, 4) for e in el), reverse=True),
    "endpoints": [max(az), min(az), max(el), min(el)]})
# ------------------------------------------------------------------------------------------- R3 shared parameters
nz = lid.cfg.noise
shared = {"range_max": lid.cfg.range_max, "range_min": lid.cfg.range_min, "noise_model": type(nz).__name__,
          "noise_sigma": getattr(nz, "sigma", None), "period_s": u.scan_period, "include_floor": lid.cfg.include_floor,
          "mount_pos": list(lid.cfg.mount_pos), "mount_rpy_deg": list(lid.cfg.mount_rpy_deg),
          "h_fov_deg": list(PR["h_fov_deg"]), "v_fov_deg": list(PR["v_fov_deg"])}
ok("R3_shared_parameters", shared["range_max"] == 12.0 and shared["noise_sigma"] == 0.01 and shared["period_s"] == 0.25
   and shared["include_floor"] and tuple(shared["mount_pos"]) == (0.0, 0.0, 0.40), shared)
acq = []
genv.reset()
for k in range(40):
    genv.step(torch.zeros(N, 2, device=dev))
    acq.append(bool(((u.scan_t - u.ep_time).abs() < 1e-6)[0]))
res["shared"] = shared
res["acquisition_steps"] = [i + 1 for i, a in enumerate(acq) if a]
# expected: due times every 0.25 s, each acquired at the first 0.2 s control instant at or after it (4 per 5 steps)
exp_steps = sorted({math.ceil(round(j * 0.25 / u.step_dt, 6)) for j in range(1, 40) if math.ceil(round(j * 0.25 / u.step_dt, 6)) <= 40})
ok("R3_acquisition_timing_4hz", res["acquisition_steps"] == exp_steps,
   {"steps": res["acquisition_steps"], "scans_per_s": len(res["acquisition_steps"]) / (40 * u.step_dt)})


# --------------------------------------------------------------------------------------------- R4 pose sweep
def place(x, y, yaw):
    """Teleport every robot to env-local (x[i], y[i], yaw[i]) (tensors (N,)), zero velocities, one physics step."""
    pose = torch.zeros(N, 7, device=dev)
    pose[:, 0], pose[:, 1] = corr.origins[:, 0] + x, corr.origins[:, 1] + y
    pose[:, 3], pose[:, 6] = torch.cos(yaw / 2), torch.sin(yaw / 2)
    corr.robot.write_root_pose_to_sim(pose)
    corr.robot.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))
    corr.robot.write_joint_state_to_sim(torch.zeros(N, 2, device=dev), torch.zeros(N, 2, device=dev),
                                        joint_ids=corr.wheel_joint_ids)
    settle()


genv.reset()
settle()
xs = np.round(np.arange(L.start_x, L.length - L.goal_x_from_end + 1e-6, 0.2), 4) + corr.x_offset
POSES = [(float(x), y, math.radians(a)) for x in xs for y in (-0.3, 0.0, 0.3) for a in (-20.0, 0.0, 20.0)]
P = len(POSES)
H_WALL, H_POLE = corr.cfg.wall_height, L.pole_height
out = {k: [] for k in ("pose", "valid", "clean", "noisy", "kind", "pole_id", "origin", "quat")}
oracle_err = []
n_unexpl = n_mis = 0
n_unexpl_invalid = 0
lid.noise.cfg.enabled = True                                    # noise drawn below only for R5 (clean kept for R4)
for k, (x, y, a) in enumerate(POSES):
    place(torch.full((N,), x, device=dev), torch.full((N,), y, device=dev), torch.full((N,), a, device=dev))
    pp, yaw = corr.robot_pose2d()
    clear = corr.footprint_clearance()
    o = lid.origin_w
    tick = torch.full((N,), 100_000 + k, dtype=torch.int64, device=dev)
    s = lid.read(0.0, noise_keys=(corr.lidar_seed, tick))
    hits = rc.data.ray_hits_w - corr.origins[:, None]
    dirs_w = quat_apply(rc.data.quat_w[:, None].expand(-1, R, -1).reshape(-1, 4), lid.dirs_b.repeat(N, 1)).view(N, R, 3)
    boxes = torch.cat([corr.walls, torch.full_like(corr.walls[..., :1], H_WALL)], -1)
    cyl = torch.cat([corr.poles, torch.full_like(corr.poles[..., :1], H_POLE)], -1)
    o_rel = o - corr.origins
    t_or, kind = raycast_3d(o_rel, dirs_w, boxes, cyl, floor=True, max_range=12.0, return_kind=True)
    t_or = torch.clamp(t_or, max=12.0)
    # pole hit by each ray: hit point on a pole's lateral surface (32-facet mesh: <= 0.8 mm) or top
    dxy = torch.linalg.norm(hits[:, :, None, :2] - corr.poles[:, None, :, :2], dim=-1) - corr.poles[:, None, :, 2]
    on = (corr.poles[:, None, :, 2] > 0) & (dxy.abs() < 5e-3) & (hits[:, :, None, 2] > -1e-3) & (hits[:, :, None, 2] < H_POLE + 1e-3)
    on &= s.hit[:, :, None]
    pid = torch.where(on.any(-1), on.float().argmax(-1), torch.full_like(on[..., 0], -1, dtype=torch.long))
    e = (s.ranges_clean - t_or).abs()
    bad = e > 0.01
    if bad.any():                                               # edge-grazing explanation as in lidar3d_validation
        def grown(eb, ec):
            b = boxes.clone(); b[..., 2:4] += eb; b[..., 5] += eb
            c = cyl.clone(); c[..., 2] = torch.where(c[..., 2] > 0, c[..., 2] + ec, c[..., 2]); c[..., 3] += ec
            return b, c
        bg, cg = grown(1e-3, 2e-3)
        bs, cs_ = grown(-1e-3, -2e-3)
        tg = torch.clamp(raycast_3d(o_rel, dirs_w, bg, cg, floor=True, max_range=12.0), max=12.0)
        ts = torch.clamp(raycast_3d(o_rel, dirs_w, bs, cs_, floor=True, max_range=12.0), max=12.0)
        lo, hi = torch.minimum(tg, ts) - 1e-3, torch.maximum(tg, ts) + 1e-3
        unexpl = bad & ~((s.ranges_clean >= lo) & (s.ranges_clean <= hi))
        vmask = (clear > 0.01)[:, None]
        n_mis += int((bad & vmask).sum())
        n_unexpl += int((unexpl & vmask).sum())                 # valid poses only
        n_unexpl_invalid += int((unexpl & ~vmask).sum())        # robot overlapping a pole: depenetrated during the step
    vm = (clear > 0.01)[:, None].expand(-1, R)
    kp, kb = (kind == 3) & vm, ((kind == 1) | (kind == 2)) & vm
    oracle_err.append(torch.stack([e[kp].max() if kp.any() else torch.zeros((), device=dev),
                                   torch.quantile(e[kp], 0.99) if kp.sum() > 10 else torch.zeros((), device=dev),
                                   e[kb].quantile(0.999) if kb.any() else torch.zeros((), device=dev)]).cpu())
    out["pose"].append(torch.cat([pp, yaw[:, None]], 1).cpu().numpy())
    out["valid"].append((clear > 0.01).cpu().numpy())
    out["clean"].append(s.ranges_clean.cpu().numpy().astype(np.float32))
    out["noisy"].append(s.ranges.cpu().numpy().astype(np.float32))
    out["kind"].append(kind.cpu().numpy().astype(np.int8))
    out["quat"].append(rc.data.quat_w.cpu().numpy())
    out["pole_id"].append(pid.cpu().numpy().astype(np.int8))
    out["origin"].append(o_rel.cpu().numpy())
oe = torch.stack(oracle_err)
res["oracle"] = {"pole_max_err_mm_over_poses": 1e3 * float(oe[:, 0].max()), "pole_p99_err_mm_max": 1e3 * float(oe[:, 1].max()),
                 "box_floor_p999_err_mm_max": 1e3 * float(oe[:, 2].max()), "mismatches_gt_1cm": n_mis, "unexplained": n_unexpl,
                 "unexplained_at_invalid_poses": n_unexpl_invalid, "note": "valid poses (footprint clearance > 1 cm) only"}
ok("R4_raycast_matches_oracle", n_unexpl == 0 and res["oracle"]["box_floor_p999_err_mm_max"] < 1.0, res["oracle"])
pid_all = np.stack(out["pole_id"])
kind_all = np.stack(out["kind"])
vall = np.broadcast_to(np.stack(out["valid"])[..., None], pid_all.shape)
agree = float(((pid_all >= 0) == (kind_all == 3))[vall].mean())
ok("R4_pole_hit_classification_agrees_with_oracle", agree > 0.999, {"agreement": agree})
noisy, clean = np.stack(out["noisy"]), np.stack(out["clean"])
hitm = clean < 12.0 - 1e-4
z = (noisy - clean)[hitm] / 0.01
res["noise"] = {"mean_sigma_units": float(z.mean()), "std_sigma_units": float(z.std()), "n": int(z.size),
                "no_return_unchanged": bool(np.array_equal(noisy[~hitm], clean[~hitm]))}
ok("R5_noise_model", abs(res["noise"]["mean_sigma_units"]) < 0.05 and abs(res["noise"]["std_sigma_units"] - 1) < 0.05
   and res["noise"]["no_return_unchanged"], res["noise"])
np.savez_compressed(os.path.join(args.out, f"{args.preset}.npz"), **{k: np.stack(v) for k, v in out.items()},
                    poles=corr.poles.cpu().numpy(), walls=corr.walls.cpu().numpy(), layout_ids=np.array(corr.layout_ids()),
                    azimuths_deg=np.array(az), elevations_deg=np.array(el), grid_row=np.array(gr), grid_col=np.array(gc),
                    dirs_b=lid.dirs_b.cpu().numpy(), rows=rows, cols=cols, pole_height=H_POLE, wall_height=H_WALL,
                    x_offset=corr.x_offset, footprint_radius=corr.cfg.footprint_radius)
res["checks"] = checks
res["all_pass"] = all(c["pass"] for c in checks.values())
json.dump(res, open(os.path.join(args.out, f"{args.preset}.json"), "w"), indent=1, default=str)
print("ALL PASS" if res["all_pass"] else "SOME CHECKS FAILED", flush=True)
os._exit(0)
