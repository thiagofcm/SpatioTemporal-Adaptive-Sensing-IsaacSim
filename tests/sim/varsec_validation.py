"""Simulator validation of the varsec_bank layout mode (NAV25 / NAV26 environment) before training.

Builds the env of a varsec config (default NAV25, training split), forces every env to reset R times (episode timeout
on the next step) and checks after each reset, on the reset state:
  * placement: every active pole body at the bank coordinates (corridor frame -> world), z = h/2; parked bodies at
    z = -2h; number of active poles = the layout's pole count; section bounds = the layout's; poles inside the section;
  * LiDAR: every ray hit (MultiMeshRayCaster world hits) on the floor, a wall or an active pole (surface within 1 cm,
    height within the pole); none near a parked pole; share of rays on active poles;
  * starts / goals: start footprint clearance >= 7 cm (walls and poles), start in its region, goal in its region,
    pole-section-start goals >= 1.0 m, start-goal connected at R = 0.227 m (configuration-space grid) for a sample;
    fallback starts counted; unresolved starts = 0;
  * sampling: category shares (0.35 / 0.35 / 0.15 / 0.15), configuration shares (1/24 each), reproducibility (the
    scene's layouts and starts = sample_episodes on the same episode seeds, CPU = GPU).

    bin/isaacrun -g <gpu> -- python tests/sim/varsec_validation.py --headless [--config <yaml>] [--num_envs 1024] [--rounds 20]
"""
import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools import experiments as X  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", default="Navigation/configs_3d/NAV25_varsec-pstart_lidar3d-dense15x10_cnn-ft-nav18.yaml")
p.add_argument("--num_envs", type=int, default=1024)
p.add_argument("--rounds", type=int, default=20)
p.add_argument("--connect_sample", type=int, default=400)
p.add_argument("--out", default=None)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import st_nav.tasks.nav2d  # noqa: E402,F401
from st_nav.scenes.sectioned.geometry import load_varsec_bank, sample_episodes  # noqa: E402

exp = X.load_config(args.config)
cfg, _ = X.task_cfgs(exp["task"])
X.apply_overrides(cfg, exp["env"], "env")
cfg.scene.num_envs = args.num_envs
cfg.sim.device = args.device
cfg.seed = 42
env = gym.make(exp["task"], cfg=cfg)
env.reset()
u = env.unwrapped
c = u.corr
dev = u.device
L = c.layout
assert c.varsec and c.n_poles == L.pole_pool_size, (c.varsec, c.n_poles)
bank = load_varsec_bank(L)
row_of_uid = {int(v): i for i, v in enumerate(bank["uid"])}
h, r_pole = L.pole_height, L.pole_radius
off = L.length / 2
names = L.category_names
regs = {r[0]: r[1:] for r in L.start_regions}
R_ = L.effective_radius
lidar = c.scene["lidar"]
zero = torch.zeros(u.num_envs, 2, device=dev)

stats = {"episodes": 0, "pole_xy_err_max_m": 0.0, "pole_z_err_max_m": 0.0, "parked_z_err_max_m": 0.0,
         "n_active_mismatch": 0, "section_mismatch": 0, "poles_outside_section": 0, "bank_coord_err_max_m": 0.0,
         "start_clear_min_m": 9.0, "start_outside_region": 0, "goal_outside_region": 0, "pstart_goal_dist_min_m": 9.0,
         "lidar_rays": 0, "lidar_unexplained": 0, "lidar_parked_hits": 0, "lidar_active_pole_hits": 0,
         "lidar_envs_seeing_poles": 0, "repro_mismatch": 0}
cats, cfgs, conn_tasks = [], [], []
for rnd in range(args.rounds):
    u.episode_length_buf[:] = u.max_episode_length                   # every env times out on the next step -> reset
    env.step(zero)
    seeds = c.episode_seed.clone()
    env.step(zero)                                                   # poses / rays after the reset (zero action)
    n = u.num_envs
    stats["episodes"] += n
    poles = c.poles.clone()                                          # env-local [x, y, r]
    act = poles[..., 2] > 0
    org = c.origins[:, :2]
    # --- placement (bodies) ---
    for i, body in enumerate(c.pole_bodies):
        pw = body.data.root_pos_w
        a = act[:, i]
        exy = (pw[:, :2] - (org + poles[:, i, :2])).norm(dim=1)
        if a.any():
            stats["pole_xy_err_max_m"] = max(stats["pole_xy_err_max_m"], float(exy[a].max()))
            stats["pole_z_err_max_m"] = max(stats["pole_z_err_max_m"], float((pw[a, 2] - h / 2).abs().max()))
        if (~a).any():
            stats["parked_z_err_max_m"] = max(stats["parked_z_err_max_m"], float((pw[~a, 2] + 2 * h).abs().max()))
    # --- layout vs bank ---
    uid = c.bank_uid.cpu().numpy()
    rows = np.array([row_of_uid[int(v)] for v in uid])
    npl = act.sum(1).cpu().numpy()
    stats["n_active_mismatch"] += int((npl != bank["n_poles"][rows]).sum())
    sec = c.section.cpu().numpy()
    stats["section_mismatch"] += int((np.abs(sec - np.stack([bank["x0"][rows], bank["x1"][rows]], 1)) > 1e-5).any(1).sum())
    P = poles.cpu().numpy()
    for e in range(n):
        k = npl[e]
        pc = P[e, :k, :2] + [off, 0.0]                               # corridor frame
        stats["bank_coord_err_max_m"] = max(stats["bank_coord_err_max_m"], float(np.abs(pc - bank["poles"][rows[e], :k]).max()))
        x0, x1 = sec[e]
        stats["poles_outside_section"] += int(((pc[:, 0] - r_pole < x0 - 1e-5) | (pc[:, 0] + r_pole > x1 + 1e-5)).any())
    cfgs += list(bank["config"][rows])
    # --- starts / goals ---
    cat = c.episode_category.cpu().numpy()
    cats += list(cat)
    clear = c.footprint_clearance().cpu().numpy()
    stats["start_clear_min_m"] = min(stats["start_clear_min_m"], float(clear.min()))
    st = c.start[:, :2].cpu().numpy() + [off, 0.0]                  # scene start / goal: env-local -> corridor frame
    gl = c.goal[:, :2].cpu().numpy() + [off, 0.0]
    rp, _ = c.robot_pose2d()                                         # actual robot pose after the teleport
    stats["robot_vs_start_max_m"] = max(stats.get("robot_vs_start_max_m", 0.0), float((rp - c.start[:, :2]).norm(dim=1).max()))
    for e in range(n):
        a_, b_ = L.episode_categories[cat[e]][:2]
        x0, x1 = sec[e]
        reg = {"A": (regs["A"][0], x0 - L.bank_region_gap, *regs["A"][2:]), "B": (x1 + L.bank_region_gap, regs["B"][1], *regs["B"][2:]),
               "P": (x0, x1, *regs["P"][2:])}
        inside = lambda q, rr: rr[0] - 1e-4 <= q[0] <= rr[1] + 1e-4 and rr[2] - 1e-4 <= q[1] <= rr[3] + 1e-4  # noqa: E731
        stats["start_outside_region"] += int(not inside(st[e], reg[a_]))
        stats["goal_outside_region"] += int(not inside(gl[e], reg[b_]))
        if a_ == "P":
            stats["pstart_goal_dist_min_m"] = min(stats["pstart_goal_dist_min_m"], float(np.hypot(*(gl[e] - st[e]))))
        if len(conn_tasks) < args.connect_sample and (a_ == "P" or rnd == 0):
            conn_tasks.append((P[e, :npl[e], :2] + [off, 0.0], st[e].copy(), gl[e].copy(), float(sec[e][1] - sec[e][0])))
    # --- reproducibility: the scene's draw = sample_episodes on the same seeds (GPU and CPU) ---
    d_gpu = sample_episodes(L, seeds)
    d_cpu = sample_episodes(L, seeds.cpu())
    same = (d_gpu["bank_uid"] == c.bank_uid) & ((d_gpu["start"][:, :2] - (c.start[:, :2] + torch.tensor([off, 0.0], device=dev))).norm(dim=1) < 1e-4)
    # CPU vs GPU: discrete draws (layout, category, poles) bit-identical; start / goal coordinates within 1e-5 m (float32
    # transcendental functions differ by ~1 ulp between devices, as in the template mode)
    same &= (d_cpu["bank_uid"].to(dev) == d_gpu["bank_uid"]) & (d_cpu["category_index"].to(dev) == d_gpu["category_index"])
    same &= (d_cpu["poles"].to(dev) == d_gpu["poles"]).all(-1).all(-1)
    same &= ((d_cpu["start"].to(dev) - d_gpu["start"]).abs().max(1).values < 1e-5) & ((d_cpu["goal"].to(dev) - d_gpu["goal"]).abs().max(1).values < 1e-5)
    stats["repro_mismatch"] += int((~same).sum())
    # --- LiDAR hits ---
    hits = lidar.data.ray_hits_w                                     # (N, R, 3)
    fin = torch.isfinite(hits).all(-1)
    loc = hits - torch.cat([org, torch.zeros_like(org[:, :1])], 1)[:, None]
    x, y, z = loc[..., 0], loc[..., 1], loc[..., 2]
    on_floor = z.abs() < 0.01
    on_wall = ((y.abs() - L.width / 2).abs() < 0.01) | ((x.abs() - off).abs() < 0.01)
    dpa = torch.hypot(x[..., None] - poles[:, None, :, 0], y[..., None] - poles[:, None, :, 1]) - poles[:, None, :, 2]
    on_pole = ((dpa.abs() < 0.01) & act[:, None, :]).any(-1) & (z > -0.01) & (z < h + 0.01)
    parked = (z < -0.05)
    stats["lidar_rays"] += int(fin.sum())
    stats["lidar_unexplained"] += int((fin & ~(on_floor | on_wall | on_pole)).sum())
    stats["lidar_parked_hits"] += int((fin & parked).sum())
    stats["lidar_active_pole_hits"] += int((fin & on_pole).sum())
    stats["lidar_envs_seeing_poles"] += int((fin & on_pole).any(1).sum())
    print(f"round {rnd + 1}/{args.rounds}: fallbacks {c.start_fallbacks}, unresolved {c.start_unresolved}", flush=True)

# --- connectivity (configuration-space grid, R = 0.227 m) for a sample of episodes ---
sys.path.insert(0, os.path.join(ROOT, "Navigation", "diagnostics", "DES03_variable_pole_section"))
import geom as Gm  # noqa: E402
from scipy import ndimage  # noqa: E402
bad_conn = 0
for pts, s_, g_, Ls in conn_tasks:
    grid = Gm.make_grid(pts, Ls)                                     # section centred in the corridor (bank layouts are)
    big = Gm.CS.CGrid(Gm.obstacles(pts), Gm.R, (0.2, 6.8, -0.75, 0.75), 0.01)
    lab, _ = ndimage.label(big.free(), structure=np.ones((3, 3), bool))
    bad_conn += int(lab[big.cell(s_)] == 0 or lab[big.cell(s_)] != lab[big.cell(g_)])
cats, cfgs = np.array(cats), np.array(cfgs)
stats.update(start_fallbacks=int(c.start_fallbacks), start_unresolved=int(c.start_unresolved),
             connectivity_checked=len(conn_tasks), connectivity_failures=bad_conn,
             category_share={names[k]: round(float((cats == k).mean()), 4) for k in range(len(names))},
             config_share_min_max=[round(float(np.bincount(cfgs).min() / len(cfgs)), 4), round(float(np.bincount(cfgs).max() / len(cfgs)), 4)],
             configs_seen=int(len(np.unique(cfgs))), lidar_unexplained_share=stats["lidar_unexplained"] / max(1, stats["lidar_rays"]),
             lidar_active_pole_share=stats["lidar_active_pole_hits"] / max(1, stats["lidar_rays"]))
ok = (stats["pole_xy_err_max_m"] < 1e-3 and stats["pole_z_err_max_m"] < 1e-3 and stats["parked_z_err_max_m"] < 1e-3
      and stats["n_active_mismatch"] == 0 and stats["section_mismatch"] == 0 and stats["poles_outside_section"] == 0
      and stats["bank_coord_err_max_m"] < 1e-4 and stats["start_clear_min_m"] >= L.start_min_clearance - 2e-3
      and stats["start_outside_region"] == 0 and stats["goal_outside_region"] == 0
      and stats["pstart_goal_dist_min_m"] >= L.min_goal_distance_same_region - 1e-3 and stats["lidar_parked_hits"] == 0
      and stats["lidar_unexplained"] == 0 and stats["start_unresolved"] == 0 and stats["connectivity_failures"] == 0
      and stats["repro_mismatch"] == 0 and stats["robot_vs_start_max_m"] < 0.01)
stats["PASS"] = bool(ok)
print("[VARSEC-VALIDATION]", json.dumps(stats, indent=1), flush=True)
if args.out:
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(stats, open(args.out, "w"), indent=1)
os._exit(0)
