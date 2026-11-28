"""STS02 simulator validation of the spatiotemporal sensing wrapper (AdaptiveSensing/training/spatiotemporal/spatiotemporal_sensing.py)
in the real Isaac Lab env with the frozen NAV05 policy, on the TMP01 / STS01 protocol (ref_chase_c10: 100 envs, same
start poses, goal, seeds, 70 s).

  --uniform <hz>  the same constant action in all three sections, every reset rate <hz>: every first episode must equal
                  the TMP01 fixed-rate recording at <hz> (outcome, steps, return, accepted / native scans, observation
                  age) -> the three-section training wrapper reproduces temporal sensing
  --random        uniformly random, independent actions per section over several episodes per env: every tick and
                  section checked against a literal transcription of the real-robot rule (accept, re-anchor, discard),
                  the nine ratios, masks, FSE and reward decomposition, budget accounting, the composite image (each
                  section's columns = the native scan of its last acquisition), terminal ticks, reset attribution

    bin/isaacrun -g 6 -- python tests/sim/sts02_validation.py --headless --uniform 1
    bin/isaacrun -g 6 -- python tests/sim/sts02_validation.py --headless --random
Results: AdaptiveSensing/eval/spatiotemporal/STS02_chase-ob1ob2_adaptive-nav05/validation/sts02_validation_<mode>.json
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

NAV05 = ("Navigation/runs_3d/NAV05_chase-ob1ob2_lidar3d-r4_cnn-from-nav04/2026-11-23_20-21-14_ppo_cnn_n4096_s42/"
         "model_1499.pt")
TMP01 = "AdaptiveSensing/eval/temporal/TMP01_chase-ob1ob2_fixed-rate-nav05/ref_chase_c10"
FPS = [0.2, 0.5, 1.0, 2.0, 4.0]
P = [500, 200, 100, 50, 25]
HIST = 32
p = argparse.ArgumentParser()
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--uniform", type=float)
g.add_argument("--random", action="store_true")
p.add_argument("--ticks", type=int, default=1200, help="--random: control ticks (several episodes per env)")
p.add_argument("--frame_cost", type=float, default=0.3)
p.add_argument("--budget", type=int, default=40, help="--random: small, so that the budget penalty is exercised")
p.add_argument("--fast_path", default="none")
p.add_argument("--out_dir", default="AdaptiveSensing/eval/spatiotemporal/STS02_chase-ob1ob2_adaptive-nav05/validation")
p.add_argument("--tag", default=None)
p.add_argument("--compare_dir", default=None, help="--uniform: TMP01 run folder (default: the stored <hz> recording)")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import st_nav.tasks.nav2d  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from st_nav.scenes import corridor_static_random as S  # noqa: E402
from st_nav.tasks.nav2d.corridor_env import OUTCOME_NAMES  # noqa: E402
from AdaptiveSensing.evaluation.spatiotemporal.sections import SectionLayout  # noqa: E402
from AdaptiveSensing.common.nav_policy import load_nav_policy, nav_run_cfgs  # noqa: E402
from AdaptiveSensing.training.spatiotemporal.spatiotemporal_sensing import SpatiotemporalSensing  # noqa: E402

dev = args.device
ck = os.path.join(ROOT, NAV05)
nav_agent_cfg, run_exp, cfg = nav_run_cfgs(ck, dev)


def reference_start_pose(seed):                    # = evaluate_3d.py / evaluate_fixed_rate.py
    rng = np.random.default_rng(seed)
    i = int(rng.integers(len(S.START_POSE_LIST)))
    dyaw = float(rng.uniform(-S.START_YAW_NOISE, S.START_YAW_NOISE))
    return i, (*S.START_POSE_LIST[i], (S.START_YAW_CENTER + dyaw + math.pi) % (2 * math.pi) - math.pi)


n = 100
cfg.scene.num_envs, cfg.sim.device, cfg.seed, cfg.episode_length_s = n, dev, 42, 70.0
cfg.start_poses = tuple(reference_start_pose(4000 + i)[1] for i in range(n))
cfg.goals = ((-2.0, -2.0),)
cfg.fast_path = () if args.fast_path == "none" else tuple(x.strip() for x in args.fast_path.split(","))
genv = gym.make("STNav-TB4-Corridor-Lidar3D-v0", cfg=cfg)
env = RslRlVecEnvWrapper(genv, clip_actions=nav_agent_cfg.clip_actions)
nav = load_nav_policy(env, nav_agent_cfg, ck, dev)
u = genv.unwrapped
layout = SectionLayout.from_grid(u.corr.lidar.cfg.grid_col, u.img_shape[2], (46, 47, 46))
NS, RAYS, TOT = 3, list(layout.rays), layout.total_rays
nav_before = {k: v.clone() for k, v in nav.state_dict().items()}
out = {"mode": "uniform" if args.uniform else "random", "sections": layout.to_dict(), "checks": {}}
C = out["checks"]

if args.uniform:
    hz = args.uniform
    ss = SpatiotemporalSensing(env, nav, layout, FPS, 0.0, 500, 15.0, reset_hz=hz)
    a = torch.full((n, NS), FPS.index(hz), device=dev)
    ss.reset()
    keys = ("outcome", "length", "nav_return", "fse", "native_scans", "age_ticks_sum", "age_ticks_max", "causal")
    res = {k: torch.zeros(n, NS, device=dev) if k.startswith("age") else torch.zeros(n, device=dev) for k in keys}
    seen = torch.zeros(n, dtype=torch.bool, device=dev)
    sync = 0
    for k in range(400):
        _, r, d, info = ss.step(a)
        sync += int((info["mask"].min(1).values != info["mask"].max(1).values).sum())    # sections must agree
        new_end = d & ~seen
        for key in res:
            v = info["episode"][key].float()
            res[key] = torch.where(new_end.view(-1, *([1] * (v.dim() - 1))), v, res[key])
        seen |= d
        if bool(seen.all()):
            break
    R = {k: v.cpu().numpy() for k, v in res.items()}
    tdir = args.compare_dir or next(os.path.join(ROOT, TMP01, x) for x in sorted(os.listdir(os.path.join(ROOT, TMP01)))
                                    if x.endswith(f"_fixed{hz:g}Hz"))
    mism = {k: 0 for k in ("outcome", "n_steps", "episode_return", "accepted_scans", "native_scans", "mean_obs_age_s",
                           "max_obs_age_s", "sections_not_synchronized")}
    mism["sections_not_synchronized"] = sync
    for i in range(n):
        m = json.load(open(os.path.join(tdir, f"episode_{i:04d}", "metadata.json")))
        L = R["length"][i]
        mism["outcome"] += OUTCOME_NAMES.get(int(R["outcome"][i]), "running") != m["outcome"]
        mism["n_steps"] += int(L) != int(m["n_steps"])
        mism["episode_return"] += abs(round(float(R["nav_return"][i]), 3) - float(m["episode_return"])) > 2e-3
        mism["accepted_scans"] += float(R["fse"][i]) != float(m["scan_gate"]["accepted_scans"])  # FSE = frames
        mism["native_scans"] += int(R["native_scans"][i]) != int(m["scan_gate"]["native_scans"])
        for s in range(NS):
            mism["mean_obs_age_s"] += abs(round(R["age_ticks_sum"][i, s] * u.physics_dt / L, 4)
                                          - float(m["scan_gate"]["mean_obs_age_s"])) > 1e-4
            mism["max_obs_age_s"] += abs(round(R["age_ticks_max"][i, s] * u.physics_dt, 4)
                                         - float(m["scan_gate"]["max_obs_age_s"])) > 1e-4
    succ = float(np.mean([OUTCOME_NAMES.get(int(o), "") == "goal" for o in R["outcome"]]))
    C.update(hz=hz, tmp01_dir=os.path.relpath(tdir, ROOT), episodes=n, mismatches_vs_tmp01=mism, success=succ,
             fse_total=float(R["fse"].sum()))
    ok = all(v == 0 for v in mism.values())
else:
    gen = torch.Generator(device=dev).manual_seed(0)
    fc, B = args.frame_cost, args.budget
    ss = SpatiotemporalSensing(env, nav, layout, FPS, fc, B, 15.0)
    gate = ss.gate
    img, aux = ss.reset()
    cols = [list(range(c0, c1)) for c0, c1 in layout.col_bounds]
    # native-scan history (per env, keyed by tick) for the composite check
    hist_img = torch.zeros((HIST,) + tuple(ss.obs["lidar"].shape), device=dev)
    hist_t = torch.full((HIST, n), -1, dtype=torch.int64, device=dev)
    hist_ptr = torch.zeros(n, dtype=torch.int64, device=dev)

    def hist_push(mask, lidar, ticks_):
        idx = torch.nonzero(mask).squeeze(1)
        if idx.numel():
            hist_img[hist_ptr[idx], idx] = lidar[idx]
            hist_t[hist_ptr[idx], idx] = ticks_[idx]
            hist_ptr[idx] = (hist_ptr[idx] + 1) % HIST

    hist_push(torch.ones(n, dtype=torch.bool, device=dev), ss.obs["lidar"], gate.ticks(u.scan_t))
    log = {k: [] for k in ("now", "native", "a", "mask", "period", "r", "r_env", "d", "aux", "ep_fse", "ep_acq",
                           "ep_len", "ep_return", "ep_budget", "ep_cost")}
    comp = {"image_section_mismatch": 0, "image_scan_not_in_history": 0}
    for k in range(args.ticks):
        now = gate.ticks(u.ep_time).clone()
        native = gate.ticks(u.scan_t).clone()
        hist_push(native != gate.last_native, ss.obs["lidar"], native)
        a = torch.randint(0, 5, (n, NS), device=dev, generator=gen)
        log["aux"].append(aux.clone())
        ss.gate_step(a)
        # composite after gating (= NAV05's input): section columns = native scan of the section's last acquisition
        for s in range(NS):
            match = hist_t == gate.last_forward[:, s][None]
            found = match.any(0)
            ref = hist_img[match.long().argmax(0), torch.arange(n, device=dev)]
            same = (gate.last_obs[..., cols[s][0]:cols[s][-1] + 1] == ref[..., cols[s][0]:cols[s][-1] + 1]).flatten(1).all(1)
            comp["image_scan_not_in_history"] += int((~found).sum())
            comp["image_section_mismatch"] += int((found & ~same).sum())
        (img, aux), r, d, info = ss.advance()
        if bool(d.any()):
            hist_t[:, d] = -1
            hist_push(d, ss.obs["lidar"], gate.ticks(u.scan_t))
        E = info["episode"]
        for key, v in (("now", now), ("native", native), ("a", a), ("mask", info["mask"]), ("r", r),
                       ("r_env", info["r_env"]), ("d", d), ("ep_fse", E["fse_exact"]), ("ep_acq", E["acq"]),
                       ("ep_len", E["length"]), ("ep_return", E["return"]), ("ep_budget", E["budget_penalty_sum"]),
                       ("ep_cost", E["frame_cost_sum"])):
            log[key].append(v.clone())
        log["period"].append(torch.where(d[:, None], torch.full_like(gate.periods, -1), gate.periods))
    L = {k: torch.stack(v).cpu().numpy() for k, v in log.items()}
    bad = {k: 0 for k in ("rule", "native_interval", "reward", "fse", "acq", "return", "budget_penalty", "reset_obs",
                          "fps_ratio", "age_ratio", "frame_ratio", "fse_from_ratios", "mask_without_native")}
    n_ep = n_term = n_ticks = n_partial = n_budget = 0
    dec = np.zeros(NS)
    intervals = set()
    for i in range(n):
        start = 0
        for k in range(args.ticks):
            if not (L["d"][k, i] or k == args.ticks - 1):
                continue
            t0 = int(L["now"][start, i])
            per, nxt, since, acq = [25] * NS, [t0 + 25] * NS, [0] * NS, [1] * NS
            prev_native, ret, rays, pen_done = int(L["native"][start, i]), 0.0, TOT, False
            for j in range(start, k + 1):
                nat, now_ = int(L["native"][j, i]), int(L["now"][j, i])
                x = L["aux"][j][i]
                for s in range(NS):
                    bad["fps_ratio"] += abs(x[s] - (1.0 / (per[s] * 0.01)) / 4.0) > 1e-5
                    bad["age_ratio"] += abs(x[NS + s] - min(since[s] / 25.0, 1.0)) > 1e-6
                    bad["frame_ratio"] += abs(x[2 * NS + s] - min(acq[s] / B, 1.0)) > 1e-6
                if all(acq[s] < B for s in range(NS)):                 # below the clip: sum_s w_s beta_s = FSE / B
                    bad["fse_from_ratios"] += abs(sum(RAYS[s] / TOT * x[2 * NS + s] for s in range(NS))
                                                  - rays / TOT / B) > 1e-6
                new = nat != prev_native
                if new and j > start:
                    intervals.add(nat - prev_native)
                    bad["native_interval"] += (nat - prev_native) not in (20, 40)
                prev_native = nat if new else prev_native
                d_rays = 0
                for s in range(NS):
                    since[s] += 1
                    fwd = new and nat >= nxt[s]
                    bad["mask_without_native"] += bool(L["mask"][j, i, s]) and nat != now_
                    if fwd:
                        last = nat
                        while nxt[s] <= nat:
                            nxt[s] += per[s]
                        req = P[int(L["a"][j, i, s])]
                        if req != per[s]:
                            per[s], nxt[s] = req, last + req
                        since[s], acq[s], d_rays = 0, acq[s] + 1, d_rays + RAYS[s]
                        dec[s] += 1
                    bad["rule"] += bool(L["mask"][j, i, s]) != fwd
                    if j < k or not L["d"][k, i]:
                        bad["rule"] += int(L["period"][j, i, s]) != per[s]
                n_partial += 0 < d_rays < TOT
                rays += d_rays
                pen = (rays > B * TOT) and not pen_done
                pen_done |= pen
                n_budget += pen
                bad["reward"] += abs(L["r"][j, i] - (L["r_env"][j, i] - fc * d_rays / TOT - 15.0 * pen)) > 1e-4
                ret += float(L["r"][j, i])
                n_ticks += 1
            if L["d"][k, i]:
                n_ep += 1
                n_term += 1
                bad["fse"] += abs(L["ep_fse"][k, i] - rays / TOT) > 1e-12
                bad["acq"] += [int(v) for v in L["ep_acq"][k, i]] != acq
                bad["return"] += abs(L["ep_return"][k, i] - ret) > 1e-2
                bad["budget_penalty"] += abs(L["ep_budget"][k, i] - 15.0 * pen_done) > 1e-6
                if k + 1 < args.ticks:                    # next tick: reset composite of the new episode, 4 Hz, FSE 1
                    x = L["aux"][k + 1][i]
                    bad["reset_obs"] += not (int(L["now"][k + 1, i]) == 0 and np.allclose(x[:NS], 1.0)
                                             and np.all(x[NS:2 * NS] == 0.0) and np.allclose(x[2 * NS:], 1 / B)
                                             and not L["mask"][k + 1, i].any())
            start = k + 1
    C.update(ticks=n_ticks, episodes_completed=n_ep, partial_acquisition_ticks=n_partial,
             budget_penalties=n_budget, applied_decisions_per_section=dec.astype(int).tolist(),
             native_intervals_ticks=sorted(intervals), violations=bad, composite=comp,
             applied_action_hist={nm: np.bincount(L["a"][..., s][L["mask"][..., s].astype(bool)].astype(int),
                                                  minlength=5).tolist() for s, nm in enumerate(layout.names)})
    ok = all(v == 0 for v in bad.values()) and all(v == 0 for v in comp.values()) and n_ep > 0 and n_partial > 0
C["nav05_state_unchanged"] = all(torch.equal(v, nav_before[k]) for k, v in nav.state_dict().items())
out["pass"] = bool(ok and C["nav05_state_unchanged"])
odir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(ROOT, args.out_dir)
os.makedirs(odir, exist_ok=True)
tag = (f"uniform{args.uniform:g}Hz" if args.uniform else "random") + (f"_{args.tag}" if args.tag else "")
J = lambda o: o.item() if hasattr(o, "item") else str(o)  # noqa: E731
out["command"] = sys.argv
out["repo"] = X.git_state(X.REPO_ROOT)
json.dump(out, open(os.path.join(odir, f"sts02_validation_{tag}.json"), "w"), indent=1, default=J)
print("[STS02-VALIDATION]", json.dumps(out, default=J), flush=True)
os._exit(0)
