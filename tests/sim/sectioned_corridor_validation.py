"""Isaac Lab integration of the sectioned corridor (STNav-TB4-SectionedCorridor-Lidar3D-v0): geometry, pole
repositioning, reproducible resets, ray casting, clearance / collision, scripted traversal and recording.

    isaacrun -g <gpu> -- python tests/sim/sectioned_corridor_validation.py --headless [--num_envs 64] [--rounds 8]
    isaacrun -g <gpu> -- python tests/sim/sectioned_corridor_validation.py --headless --bench --num_envs 1024 \
        [--task STNav-TB4-Corridor-Lidar3D-v0 --scene corridor_dynamic_chase_random]      (throughput only)

S1 structure: scene / runtime, walls = layout walls (env-local), pole bodies are tracked ray-cast targets, env cells do
   not overlap, observation shapes (policy 7, lidar (1, rows, cols) of the configured sensor)
S2 layout and pole bodies after every reset round: the per-env layout (family, variant, order, poles, start, goal) equals
   the CPU recomputation from (seed, env, episode number) (bitwise), the env pole table equals the standalone geometry,
   PhysX pole bodies at (x, y, h/2) (active) / parked at z = -2h, robot placed at the start; structural frequencies
S3 ray casting (robots driving): GPU mesh ray caster vs the analytic 3D oracle (wall boxes, finite pole cylinders,
   floor); parked poles never hit
S4 clearance: env footprint clearance = independent numpy clearance (st_nav.scenes.sectioned.cspace) - footprint
S5 physics: robots driven into a pole (termination bypassed) stop at clearance ~ 0 with contact force; no contact while
   clearance > 1 cm
S6 scripted traversal (pure pursuit on a C-space path with 3.5 cm extra margin), recorded with the evaluation
   recorder (episode_NNNN/ layout) -> tools/make_video.py, plot_episode.py, replay_episode_isaac.py
Writes <out>/sectioned_corridor_validation.json and <out>/recording/.
"""
import argparse
import json
import math
import os
import sys
import time

from isaaclab.app import AppLauncher

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
p = argparse.ArgumentParser()
p.add_argument("--num_envs", type=int, default=64)
p.add_argument("--rounds", type=int, default=8, help="S2 reset rounds")
p.add_argument("--steps", type=int, default=120, help="S3/S4 control steps (scripted driving)")
p.add_argument("--seed", type=int, default=7)
p.add_argument("--out", default=None, help="default tests/sim/results/sectioned_corridor[_<preset>]")
p.add_argument("--bench", action="store_true")
p.add_argument("--task", default="STNav-TB4-SectionedCorridor-Lidar3D-v0")
p.add_argument("--scene", default=None)
p.add_argument("--lidar3d_preset", default=None, help="st_nav.sensors.ray_tables.LIDAR3D_PRESETS (default: the task's sensor)")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import st_nav.tasks.nav2d  # noqa: E402,F401
from isaaclab.utils.math import quat_apply  # noqa: E402
from st_nav.geometry.analytic3d import raycast_3d  # noqa: E402
from st_nav.scenes import sectioned_corridor as SCOR  # noqa: E402
from st_nav.scenes.sectioned import cspace as CS  # noqa: E402
from st_nav.sensors.lidar import apply_lidar3d_preset  # noqa: E402
from st_nav.scenes.sectioned.geometry import (build_geometry, enumerate_keys, episode_geometry, episode_key,  # noqa: E402
                                              key_probabilities, sample_episodes)
from st_nav.tasks.nav2d.corridor_env import OUTCOME_NAMES  # noqa: E402
from st_nav.tasks.nav2d.corridor_env_lidar3d_cfg import CorridorNavLidar3DEnvCfg  # noqa: E402
from st_nav.tasks.nav2d.sectioned_corridor_lidar3d_cfg import SectionedCorridorLidar3DEnvCfg  # noqa: E402
from Navigation.evaluation.recorder import EpisodeRecorder  # noqa: E402
from tools import episode_data as ED  # noqa: E402

if args.out is None:
    args.out = os.path.join(ROOT, "tests", "sim", "results",
                            "sectioned_corridor" + (f"_{args.lidar3d_preset}" if args.lidar3d_preset else ""))
os.makedirs(args.out, exist_ok=True)
sectioned = args.task == "STNav-TB4-SectionedCorridor-Lidar3D-v0"
cfg = SectionedCorridorLidar3DEnvCfg() if sectioned else CorridorNavLidar3DEnvCfg()
if args.scene:
    cfg.scene_name = args.scene
if args.lidar3d_preset:
    apply_lidar3d_preset(cfg.lidar3d, args.lidar3d_preset)
cfg.scene.num_envs, cfg.sim.device, cfg.seed = args.num_envs, args.device, args.seed
genv = gym.make(args.task, cfg=cfg)
_IM = torch.inference_mode()
_IM.__enter__()
u = genv.unwrapped
corr, N, dev = u.corr, u.num_envs, u.device

if args.bench:                                                    # throughput: random actions, steps / s
    gen = torch.Generator(device=dev).manual_seed(0)
    genv.reset()
    for _ in range(20):
        genv.step(torch.rand(N, 2, device=dev, generator=gen) * 2 - 1)
    torch.cuda.synchronize()
    t = time.time()
    K = 100
    for _ in range(K):
        genv.step(torch.rand(N, 2, device=dev, generator=gen) * 2 - 1)
    torch.cuda.synchronize()
    dt_ = time.time() - t
    r = {"task": args.task, "scene": cfg.scene_name, "num_envs": N, "control_steps": K, "seconds": dt_,
         "env_steps_per_s": N * K / dt_}
    print("[BENCH]", json.dumps(r), flush=True)
    json.dump(r, open(os.path.join(args.out, f"bench_{cfg.scene_name}_{N}.json"), "w"), indent=1)
    os._exit(0)

L = corr.layout
R_eff = L.effective_radius
checks, res = {}, {"num_envs": N, "seed": args.seed, "layout_digest": L.digest()}


def ok(name, cond, detail=None):
    checks[name] = {"pass": bool(cond), "detail": detail}
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {json.dumps(detail, default=str) if detail is not None else ''}", flush=True)


# ------------------------------------------------------------------------------------------------- S1 structure
rc = corr.scene["lidar"]
tgt = [t.prim_expr for t in rc.cfg.mesh_prim_paths] if hasattr(rc.cfg, "mesh_prim_paths") else \
    [t.prim_expr for t in corr.lidar_cfg.targets]
walls_ref = torch.tensor([[w[0], w[1], w[2] / 2, L.wall_thickness / 2, w[3]] for w in SCOR.walls_env_local(L)], device=dev)
org = corr.origins[:, :2]
dd = torch.cdist(org, org) + torch.eye(N, device=dev) * 1e9
ex = SCOR.extent_env_local(L)
min_dx = float(dd.min())
obs, _ = genv.reset()
ok("S1_scene_and_runtime", corr.cfg.scene_name == "sectioned_corridor" and type(corr).__name__ == "SectionedCorridorScene",
   {"scene": corr.cfg.scene_name, "runtime": type(corr).__name__})
ok("S1_walls_from_layout", corr.walls.shape[1] == 4 and float((corr.walls - walls_ref).abs().max()) < 1e-6,
   {"walls": walls_ref.cpu().tolist()})
ok("S1_poles_are_tracked_raycast_targets", all(any(t.endswith(f"/P{i + 1}") for t in tgt) for i in range(4))
   and all(t.track_mesh_transforms for t in corr.lidar_cfg.targets if t.prim_expr.endswith(("P1", "P2", "P3", "P4"))),
   {"targets": tgt})
ok("S1_observation_shapes", tuple(obs["policy"].shape) == (N, 7)
   and tuple(obs["lidar"].shape) == (N, 1, int(cfg.lidar3d.rows), int(cfg.lidar3d.cols)),
   {"policy": list(obs["policy"].shape), "lidar": list(obs["lidar"].shape), "goal_distance_norm": cfg.goal_distance_norm,
    "episode_length_s": cfg.episode_length_s})
dxm = (org[:, None, 0] - org[None, :, 0]).abs()                  # two corridors overlap iff |dx| < length and |dy| < width
dym = (org[:, None, 1] - org[None, :, 1]).abs()
ovl = ((dxm < ex[1] - ex[0]) & (dym < ex[3] - ex[2]) & ~torch.eye(N, dtype=torch.bool, device=dev)).any()
ok("S1_env_cells_do_not_overlap", not bool(ovl),
   {"env_spacing": cfg.scene.env_spacing, "min_origin_distance_m": min_dx, "corridor_outer_m": [ex[1] - ex[0], ex[3] - ex[2]]})


# --------------------------------------------------------------------------------------- S2 layout + pole bodies
def cpu_layout(env_ids):
    seeds = corr.episode_seed[env_ids].cpu()
    return sample_episodes(L, seeds)


def check_layout(tag):
    """Layout of every env vs the CPU recomputation and the standalone geometry; pole bodies and robot in PhysX."""
    ids = torch.arange(N, device=dev)
    from st_nav import crng
    exp_seed = crng.key(int(corr.cfg.seed), corr.env_index.cpu(), corr.episode_count.cpu())
    seed_ok = torch.equal(exp_seed, corr.episode_seed.cpu())
    d = cpu_layout(ids)
    same = (torch.equal(d["family_index"], corr.layout_family.cpu()) and torch.equal(d["variant_index"], corr.layout_variant.cpu())
            and torch.equal(d["poles_first"], corr.layout_poles_first.cpu()))
    st, gl = d["start"].clone(), d["goal"].clone()
    st[:, 0] += corr.x_offset
    gl[:, 0] += corr.x_offset
    sg_err = max(float((st - corr.start.cpu()).abs().max()), float((gl - corr.goal.cpu()).abs().max()))
    geo_err, pose_err, park_ok, n_act = 0.0, 0.0, True, 0
    pos = torch.stack([b.data.root_pos_w for b in corr.pole_bodies], 1) - corr.origins[:, None]        # (N, 4, 3)
    for e in range(N):
        g = episode_geometry(L, d, e)                                     # incl. pole displacement (bank)
        P = corr.poles[e].cpu()
        act = P[:, 2] > 0
        n_act += int(act.sum())
        exp = torch.tensor(g.poles, dtype=torch.float32)
        exp[:, 0] += corr.x_offset
        geo_err = max(geo_err, float((P[act] - exp).abs().max()) if int(act.sum()) == len(exp) else float("inf"))
        pe = pos[e].cpu()
        pose_err = max(pose_err, float((pe[act, :2] - P[act, :2]).abs().max()),
                       float((pe[act, 2] - L.pole_height / 2).abs().max()))
        park_ok &= bool(((pe[~act, 2] - (-2.0 * L.pole_height)).abs() < 1e-4).all())
    rp, _ = corr.robot_pose2d()
    robot_err = float((rp - corr.start[:, :2]).abs().max())
    return {"tag": tag, "episode_seed_ok": seed_ok, "layout_equal_cpu": same, "start_goal_err_m": sg_err,
            "pole_table_vs_geometry_err_m": geo_err, "pole_body_pose_err_m": pose_err, "parked_below_floor": park_ok,
            "active_poles": n_act, "robot_start_err_m": robot_err, "ids": corr.layout_ids()}


def settle():                                   # one physics step + scene update so PhysX / Isaac Lab buffers are current
    u.scene.write_data_to_sim()
    u.sim.step(render=False)
    u.scene.update(u.physics_dt)


settle()
rounds = [check_layout("initial")]
for r in range(args.rounds):
    u._reset_idx(torch.arange(N, device=dev))
    settle()
    rounds.append(check_layout(f"round{r + 1}"))
worst = {k: (all(x[k] for x in rounds) if isinstance(rounds[0][k], bool) else max(x[k] for x in rounds))
         for k in ("episode_seed_ok", "layout_equal_cpu", "start_goal_err_m", "pole_table_vs_geometry_err_m",
                   "pole_body_pose_err_m", "parked_below_floor", "robot_start_err_m")}
ok("S2_layout_reproducible_from_keys", worst["episode_seed_ok"] and worst["layout_equal_cpu"] and worst["start_goal_err_m"] < 1e-6,
   worst)
ok("S2_pole_table_equals_standalone_geometry", worst["pole_table_vs_geometry_err_m"] < 1e-5, worst)
ok("S2_pole_bodies_posed_and_parked", worst["pole_body_pose_err_m"] < 1e-4 and worst["parked_below_floor"], worst)
ok("S2_robot_at_start", worst["robot_start_err_m"] < 1e-3, worst)
allids = [i for x in rounds for i in x["ids"]]
freq = {k.id: allids.count(k.id) / len(allids) for k in enumerate_keys(L)}
PROB = key_probabilities(L)
ok("S2_structural_frequencies", set(allids) <= set(freq) and max(abs(v - PROB[k]) for k, v in freq.items()) < 0.05,
   {"draws": len(allids), "freq": {k: round(v, 3) for k, v in freq.items()}})
res["reset_rounds"] = [{k: v for k, v in x.items() if k != "ids"} for x in rounds]


# --------------------------------------------------------------------------------------------- scripted driver
def build_paths(max_margin=0.10, ds=0.01):
    """Per structural configuration: a C-space path start-centre -> goal-centre keeping as much extra clearance as the
    layout allows (bottleneck margin - 1 cm, at most max_margin), env-local.
    Planned on the nominal templates: with pole displacements (layout.pole_jitter_bank) the path keeps less than its
    extra margin near displaced poles; S6 then also checks that the jittered layouts stay traversable with it."""
    out = {}
    for k in enumerate_keys(L):
        g = build_geometry(k, L)
        ob = CS.Obstacles(g.boxes, g.poles)
        ext = (0, L.length, -L.width / 2, L.width / 2)
        bn = CS.CGrid(ob, R_eff, ext, 0.01).bottleneck(*L.section_bounds[k.pole_section]) - R_eff
        margin = float(min(max_margin, bn - 0.01))
        grid = CS.CGrid(ob, R_eff + margin, ext, 0.01)
        path, _ = grid.shortest_path(L.start_center, L.goal_center, L.segment_step)
        MARGINS[k.id] = margin
        q = CS.resample(path, ds)
        q[:, 0] += corr.x_offset
        out[k.id] = q
    return out


MARGINS = {}
PATHS = build_paths()
res["scripted_path_margins_m"] = MARGINS
PMAX = max(len(v) for v in PATHS.values())
PID = {k: i for i, k in enumerate(PATHS)}
PT = torch.stack([torch.tensor(np.pad(v, ((0, PMAX - len(v)), (0, 0)), mode="edge"), dtype=torch.float32) for v in PATHS.values()]).to(dev)
PLEN = torch.tensor([len(v) for v in PATHS.values()], device=dev)
prog = torch.zeros(N, dtype=torch.long, device=dev)


EPISODE_PATHS = bool(L.start_regions)          # 7.0 m corridor: per-episode start / goal (categories) -> per-env paths


def replan(max_margin=0.10, ds=0.01):
    """Episode categories: one C-space path per env from its start to its goal on its own (displaced) poles, extra
    margin = min(max_margin, bottleneck - 1 cm, start / goal clearance - R - 5 mm); replaces PT / PLEN / PMAX."""
    global PT, PLEN, PMAX
    if not EPISODE_PATHS:
        return
    d = sample_episodes(L, corr.episode_seed.cpu())
    ext = (0, L.length, -L.width / 2, L.width / 2)
    paths = []
    for i in range(N):
        g = episode_geometry(L, d, i)
        ob = CS.Obstacles(g.boxes, g.poles)
        s, e = d["start"][i, :2].numpy().astype(float), d["goal"][i].numpy().astype(float)
        end_cl = float(ob.clearance(np.stack([s, e])).min()) - R_eff - 0.005
        margin = min(max_margin, end_cl)
        if d["category_index"][i] >= 0 and L.category_names[int(d["category_index"][i])].split("->")[0] != \
                L.category_names[int(d["category_index"][i])].split("->")[1]:
            bn = CS.CGrid(ob, R_eff, ext, 0.01).bottleneck(*L.section_bounds[g.key.pole_section]) - R_eff
            margin = min(margin, bn - 0.01)
        path, _ = CS.CGrid(ob, R_eff + max(margin, 0.0), ext, 0.01).shortest_path(tuple(s), tuple(e), L.segment_step)
        q = CS.resample(path if path is not None else np.stack([s, e]), ds)
        q[:, 0] += corr.x_offset
        paths.append(q)
    PMAX = max(len(v) for v in paths)
    PT = torch.stack([torch.tensor(np.pad(v, ((0, PMAX - len(v)), (0, 0)), mode="edge"), dtype=torch.float32)
                      for v in paths]).to(dev)
    PLEN = torch.tensor([len(v) for v in paths], device=dev)


def pure_pursuit(look=0.22, v_ref=0.20):
    pid = torch.arange(N, device=dev) if EPISODE_PATHS else torch.tensor([PID[i] for i in corr.layout_ids()], device=dev)
    path = PT[pid]                                                     # (N, P, 2)
    p, yaw = corr.robot_pose2d()
    d = torch.linalg.norm(path - p[:, None], dim=-1)
    win = (torch.arange(PMAX, device=dev)[None] >= prog[:, None]) & (torch.arange(PMAX, device=dev)[None] < prog[:, None] + 80)
    near = torch.where(win, d, torch.full_like(d, 1e9)).argmin(1)
    prog.copy_(torch.maximum(prog, near))
    tgt_i = torch.minimum(prog + int(look / 0.01), PLEN[pid] - 1)
    tgt = path[torch.arange(N, device=dev), tgt_i]
    near_end = (PLEN[pid] - 1 - prog) * 0.01 < 0.6                    # last 0.6 m: steer to the episode's own goal
    tgt = torch.where(near_end[:, None], corr.goal, tgt)
    err = torch.atan2(tgt[:, 1] - p[:, 1], tgt[:, 0] - p[:, 0]) - yaw
    err = torch.remainder(err + math.pi, 2 * math.pi) - math.pi
    v = v_ref * torch.clamp(torch.cos(err), 0.0, 1.0) ** 4
    w = torch.clamp(3.0 * err, -1.8, 1.8)
    return torch.stack([v / cfg.v_max, w / cfg.w_max], 1)


# ------------------------------------------------------------------------------- S3 ray casting + S4 clearance
genv.reset()
prog.zero_()
settle()
replan()
lid = corr.lidar
H_WALL = corr.cfg.wall_height
TOL_BOX, TOL_CYL = 1e-3, 2e-3
errs = {k: [] for k in ("floor", "wall", "pole", "none")}
n_mis = n_unexpl = 0
parked_hits, n_rays, clr_err = 0, 0, 0.0
pole_hit_envs = set()


def grown(boxes, cyl, eb, ec):
    b = boxes.clone(); b[..., 2:4] += eb; b[..., 5] += eb
    c = cyl.clone(); c[..., 2] = torch.where(c[..., 2] > 0, c[..., 2] + ec, c[..., 2]); c[..., 3] += ec
    return b, c


for k in range(args.steps):
    _, _, term, trunc, _ = genv.step(pure_pursuit())
    prog[(term | trunc)] = 0
    data = rc.data
    o = lid.origin_w
    d = torch.linalg.norm(data.ray_hits_w - o[:, None], dim=-1)
    d = torch.where(torch.isfinite(d) & (d <= 12.0), d, torch.full_like(d, 12.0))
    dirs_w = quat_apply(data.quat_w[:, None].expand(-1, lid.num_rays, -1).reshape(-1, 4), lid.dirs_b.repeat(N, 1)).view(N, -1, 3)
    boxes = torch.cat([corr.walls, torch.full_like(corr.walls[..., :1], H_WALL)], -1)
    cyl = torch.cat([corr.poles, torch.full_like(corr.poles[..., :1], L.pole_height)], -1)
    o_rel = o - corr.origins
    t_or, kind = raycast_3d(o_rel, dirs_w, boxes, cyl, floor=True, max_range=12.0, return_kind=True)
    e = d - t_or
    cls = torch.where(kind == 1, 0, torch.where(kind == 2, 1, torch.where(kind == 3, 2, 3)))
    for ci, name in enumerate(("floor", "wall", "pole", "none")):
        errs[name].append(e[cls == ci].abs().cpu())
    pole_hit_envs |= set(torch.nonzero((cls == 2).any(1)).squeeze(1).cpu().tolist())
    parked_hits += int((data.ray_hits_w[..., 2] < -0.05).sum())             # a parked pole spans z in [-1.5h, -0.5h]
    bad = e.abs() > 0.01
    if bad.any():
        bg, cg = grown(boxes, cyl, TOL_BOX, TOL_CYL)
        bs, cs = grown(boxes, cyl, -TOL_BOX, -TOL_CYL)
        t_g = raycast_3d(o_rel, dirs_w, bg, cg, floor=True, max_range=12.0)
        t_s = raycast_3d(o_rel, dirs_w, bs, cs, floor=True, max_range=12.0)
        lo, hi = torch.minimum(t_g, t_s) - 1e-3, torch.maximum(t_g, t_s) + 1e-3
        n_mis += int(bad.sum()); n_unexpl += int((bad & ~((d >= lo) & (d <= hi))).sum())
    n_rays += d.numel()
    # S4: env clearance vs independent numpy clearance (corridor frame)
    pp, _ = corr.robot_pose2d()
    c_env = corr.footprint_clearance().cpu().numpy()
    ppn = pp.cpu().numpy().astype(np.float64)
    c_ref = np.empty(N)
    for i in range(N):
        g = episode_geometry(L, sample_episodes(L, corr.episode_seed[i:i + 1].cpu()), 0)
        c_ref[i] = CS.Obstacles(g.boxes, g.poles).clearance(np.array([[ppn[i, 0] - corr.x_offset, ppn[i, 1]]]))[0]
    clr_err = max(clr_err, float(np.abs(c_env - (c_ref - corr.cfg.footprint_radius)).max()))
acc = {}
for name, v in errs.items():
    v = torch.cat(v).double() if v else torch.zeros(0)
    if v.numel():
        acc[name] = {"n": int(v.numel()), "p99_mm": 1e3 * float(torch.quantile(v[:16_000_000], 0.99)),
                     "p999_mm": 1e3 * float(torch.quantile(v[:16_000_000], 0.999)), "max_mm": 1e3 * float(v.max()),
                     "frac_gt_1cm": float((v > 0.01).double().mean())}
res["raycast_accuracy"] = acc
ok("S3_wall_and_floor_match_oracle", all(acc[n]["p999_mm"] < 1.0 and acc[n]["frac_gt_1cm"] < 1e-4 for n in ("wall", "floor")),
   {n: acc[n] for n in ("wall", "floor")})
ok("S3_poles_match_oracle", "pole" in acc and acc["pole"]["p99_mm"] < 5.0 and acc["pole"]["frac_gt_1cm"] < 0.01,
   {"pole": acc.get("pole"), "envs_with_pole_hits": len(pole_hit_envs)})
ok("S3_mismatches_are_edge_grazing", n_unexpl == 0, {"n_gt_1cm": n_mis, "unexplained": n_unexpl, "rays": n_rays})
ok("S3_parked_poles_never_hit", parked_hits == 0, {"hits_below_floor": parked_hits})
ok("S4_clearance_equals_independent", clr_err < 1e-5, {"max_abs_err_m": clr_err})

# ------------------------------------------------------------------------------------------------ S5 physics
genv.reset()
settle()
pc = corr.poles
act = pc[..., 2] > 0
score = torch.where(act, pc[..., 0], torch.full_like(pc[..., 0], 1e9))       # first pole along the corridor
j = score.argmin(1)
tp = pc[torch.arange(N, device=dev), j]
pose = torch.zeros(N, 7, device=dev)
pose[:, 0] = corr.origins[:, 0] + tp[:, 0] - 0.45
pose[:, 1] = corr.origins[:, 1] + tp[:, 1]
pose[:, 3] = 1.0
corr.robot.write_root_pose_to_sim(pose)
corr.robot.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))
corr.cm.reset(torch.arange(N, device=dev))
settle()
min_c = torch.full((N,), 1e9, device=dev)
contact_far = 0
first_contact_c = torch.full((N,), float("nan"), device=dev)
for k in range(30):                                              # bypasses the env (no termination): corr.step directly
    corr.step(torch.full((N,), 0.15, device=dev), torch.zeros(N, device=dev))
    c = corr.footprint_clearance()
    f = corr.contact_force_xy()
    min_c = torch.minimum(min_c, c)
    hit = f > corr.cfg.contact_force_threshold
    contact_far += int((hit & (c > 0.01)).sum())
    first_contact_c = torch.where(torch.isnan(first_contact_c) & hit, c, first_contact_c)
fc = first_contact_c[torch.isfinite(first_contact_c)]
ok("S5_robot_stops_at_the_pole", float(min_c.min()) > -0.02 and float(min_c.max()) < 0.02,
   {"min_clearance_m": [float(min_c.min()), float(min_c.max())]})
ok("S5_contact_only_at_zero_clearance", contact_far == 0 and fc.numel() == N,
   {"contacts_with_clearance_gt_1cm": contact_far, "envs_with_contact": int(fc.numel()),
    "clearance_at_first_contact_m": [float(fc.min()), float(fc.max())] if fc.numel() else None})

# ---------------------------------------------------------------------------- S6 scripted traversal + recording
obs, _ = genv.reset()
prog.zero_()
replan()
rec = EpisodeRecorder(u)
rec.record_reset(obs)
done_once = torch.zeros(N, dtype=torch.bool, device=dev)
res_ep = {k: torch.zeros(N, device=dev) for k in ("outcome", "steps", "min_clear")}
minc = torch.full((N,), float("inf"), device=dev)
start0 = corr.start.clone()
goal0 = corr.goal.clone()
ids0 = corr.layout_ids()
cats0 = corr.episode_categories()
seeds0 = corr.episode_seed.clone()
for k in range(int(u.max_episode_length) + 2):
    a = pure_pursuit()
    obs, rew, term, trunc, ext = genv.step(a)
    dn = term | trunc
    rec.record_step(a, rew, dn, ext, obs)
    st = rec.end_state
    alive = ~done_once
    minc = torch.where(alive, torch.minimum(minc, st["clear"]), minc)
    new = dn & alive
    if new.any():
        res_ep["outcome"][new] = ext["outcome"][new].float()
        res_ep["steps"][new] = float(k + 1)
        res_ep["min_clear"][new] = minc[new]
        done_once |= new
    prog[dn] = 0
    if bool(done_once.all()):
        break
Rr = {k: v.cpu().numpy() for k, v in res_ep.items()}
rows = []
for i in range(N):
    oc = OUTCOME_NAMES.get(int(Rr["outcome"][i]), "running")
    rows.append({"episode": i, "layout_id": ids0[i], "category": cats0[i], "start_x": float(start0[i, 0]), "start_y": float(start0[i, 1]),
                 "start_theta": float(start0[i, 2]), "goal_x": float(goal0[i, 0]), "goal_y": float(goal0[i, 1]),
                 "success": oc == "goal", "outcome": oc, "n_steps": int(Rr["steps"][i]),
                 "duration_s": round(float(Rr["steps"][i]) * u.step_dt, 2), "min_clearance_m": round(float(Rr["min_clear"][i]), 4)})
rec_dir = os.path.join(args.out, "recording")


def episode_meta(e, row):
    return {"episode_index": e, "exp_id": "sectioned_corridor_validation", "protocol": "scripted_pure_pursuit",
            "policy": "scripted pure pursuit on a C-space path (max feasible margin)",
            "seeds": {"env_seed": args.seed, "episode_seed": int(seeds0[e])}, "layout_id": row["layout_id"],
            "start": {"x": row["start_x"], "y": row["start_y"], "yaw": row["start_theta"]},
            "goal": {"x": row["goal_x"], "y": row["goal_y"]},
            **{k: row[k] for k in ("outcome", "success", "n_steps", "duration_s", "min_clearance_m")}}


rec.export(rec_dir, Rr["steps"], rows, rec.static_metadata(cfg), episode_meta)
ED.write_json(os.path.join(rec_dir, "world_geometry.json"), rec.fixed_geometry())
import csv  # noqa: E402
with open(os.path.join(rec_dir, "episodes.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
by = {}
for r in rows:
    fam = r["layout_id"].split("-")[0]
    by.setdefault(fam, {}).setdefault(r["outcome"], 0)
    by[fam][r["outcome"]] += 1
by_cat = {}
for r in rows:
    by_cat.setdefault(r["category"] or "-", {}).setdefault(r["outcome"], 0)
    by_cat[r["category"] or "-"][r["outcome"]] += 1
res["scripted_traversal"] = {"by_family": by, "by_category": by_cat, "success_rate": float(np.mean([r["success"] for r in rows])),
                             "min_clearance_m": float(np.min([r["min_clearance_m"] for r in rows]))}
ok("S6_scripted_traversal", res["scripted_traversal"]["success_rate"] >= 0.9, res["scripted_traversal"])
geo = json.load(open(os.path.join(rec_dir, ED.episode_dir_name(0), "world_geometry.json")))
ok("S6_recording_has_poles_and_layout", len(geo.get("static_cylinders", [])) in (3, 4) and geo.get("layout_id") == ids0[0]
   and "extent_m" in geo, {"episode_0000": {"layout_id": geo.get("layout_id"), "poles": len(geo.get("static_cylinders", []))}})
res["checks"] = checks
res["all_pass"] = all(c["pass"] for c in checks.values())
json.dump(res, open(os.path.join(args.out, "sectioned_corridor_validation.json"), "w"), indent=1, default=str)
print("ALL PASS" if res["all_pass"] else "SOME CHECKS FAILED", flush=True)
os._exit(0)
