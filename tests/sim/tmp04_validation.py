"""TMP04 simulator validation of the temporal sensing wrapper (AdaptiveSensing/training/temporal/temporal_sensing.py,
unchanged) in the 7.0 m sectioned corridor with the frozen NAV18 policy (seed 42, model_1999). Copy of
tests/sim/tmp02_validation.py (unchanged); the checks are TMP02's, the env / policy / reference recordings are TMP04's.

  --fixed <hz>   sec3p_c180 protocol (180 envs; episodes, pole positions, seeds and 60 s timeout as TMP03 /
                 evaluate_fixed_rate_sectioned.py), constant action = <hz>, gate reset rate = <hz>: every first episode
                 must equal the TMP03 recording (outcome, steps, navigation return, accepted / native scans, observation
                 age) -> same navigation, same gate. With --frame_cost c (default 0.2, nonzero on purpose) the sensing
                 return must be nav_return - c * (accepted - 1) (the reset frame free) and causal = accepted - 1, i.e.
                 the bookkeeping of the TMP04 calibration (frame_cost_calibration_sec7m.py).
  --adaptive     TMP04's TRAINING env (the TMP04 config's env section: sampled A / B / P episodes, displaced poles),
                 uniformly random sensing actions over several episodes per env: every tick checked against a literal
                 transcription of the reference / real-robot rule (accept, re-anchor, discard), masks, frame accounting,
                 reward decomposition, ratios, terminal ticks and reset attribution; plus the NAV18 input contract.

    bin/isaacrun -g <gpu> -- python tests/sim/tmp04_validation.py --headless --fixed 2
    bin/isaacrun -g <gpu> -- python tests/sim/tmp04_validation.py --headless --adaptive
Results: AdaptiveSensing/eval/temporal/TMP04_sec7m-pstart_adaptive-nav18/validation/tmp04_validation_<mode>[_<tag>].json
"""
import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from Navigation.evaluation.sectioned_protocol import PROTOCOLS, layout_episodes, protocol_episodes  # noqa: E402
from tools import experiments as X  # noqa: E402

NAV18 = ("Navigation/runs_3d/NAV18_sectioned7m-pstart_lidar3d-dense15x10_cnn/2026-12-01_00-56-49_ppo_cnn_dense_n4096_s42/"
         "model_1999.pt")
TMP03 = "AdaptiveSensing/eval/temporal/TMP03_sectioned7m-pstart_fixed-rate-nav18/sec3p_c180"
CFG = "AdaptiveSensing/configs/temporal/TMP04_sec7m-pstart_adaptive-nav18.yaml"
FPS = [0.2, 0.5, 1.0, 2.0, 4.0]
p = argparse.ArgumentParser()
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--fixed", type=float)
g.add_argument("--adaptive", action="store_true")
p.add_argument("--ticks", type=int, default=1200, help="--adaptive: control ticks (several episodes per env)")
p.add_argument("--num_envs", type=int, default=256, help="--adaptive: envs of the training env")
p.add_argument("--frame_cost", type=float, default=None, help="default: 0.2 (--fixed), 0.03 (--adaptive, as TMP02)")
p.add_argument("--out_dir", default="AdaptiveSensing/eval/temporal/TMP04_sec7m-pstart_adaptive-nav18/validation")
p.add_argument("--tag", default=None, help="suffix of the result file name")
p.add_argument("--compare_dir", default=None, help="--fixed: TMP03 output to compare with (default: the stored recording)")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
if args.frame_cost is None:
    args.frame_cost = 0.2 if args.fixed else 0.03
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import st_nav.tasks.nav2d  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from st_nav.tasks.nav2d.corridor_env import OUTCOME_NAMES  # noqa: E402
from AdaptiveSensing.common.nav_policy_sec7m import load_nav_policy, nav_contract_mismatches, nav_run_cfgs_sec7m  # noqa: E402
from AdaptiveSensing.training.temporal.temporal_sensing import TemporalSensing  # noqa: E402

dev = args.device
ck = os.path.join(ROOT, NAV18)
nav_agent_cfg, run_exp, nav_env_cfg = nav_run_cfgs_sec7m(ck, dev)
task = run_exp["task"]
out = {"mode": "fixed" if args.fixed else "adaptive", "frame_cost": args.frame_cost, "checks": {}}
C = out["checks"]
if args.fixed:                                                   # protocol env, as evaluate_fixed_rate_sectioned.py
    cfg = nav_env_cfg
    pr = PROTOCOLS["sec3p_c180"]
    eps = protocol_episodes(cfg.layout.to_layout_cfg(), "sec3p_c180")
    n = len(eps)
    cfg.layout.episodes = layout_episodes(eps)
    cfg.scene.num_envs, cfg.sim.device, cfg.seed, cfg.episode_length_s = n, dev, 42, pr["timeout_s"]
else:                                                            # TMP04 training env (the config's env section)
    exp = X.yaml.safe_load(open(os.path.join(ROOT, CFG)))
    assert exp["task"] == task
    cfg, _ = X.task_cfgs(task)
    X.apply_overrides(cfg, exp["env"], "env")
    n = args.num_envs
    cfg.scene.num_envs, cfg.sim.device, cfg.seed = n, dev, 1
    C["nav_contract_mismatches"] = nav_contract_mismatches(cfg, nav_env_cfg)
genv = gym.make(task, cfg=cfg)
env = RslRlVecEnvWrapper(genv, clip_actions=nav_agent_cfg.clip_actions)
nav = load_nav_policy(env, nav_agent_cfg, ck, dev)
u = genv.unwrapped
nav_before = {k: v.clone() for k, v in nav.state_dict().items()}
C["timing"] = {"physics_dt": u.physics_dt, "control_dt": u.step_dt, "native_period": u.scan_period,
               "max_episode_length": int(u.max_episode_length)}

if args.fixed:
    hz, fc = args.fixed, args.frame_cost
    ts = TemporalSensing(env, nav, FPS, fc, 500, 15.0, reset_hz=hz)
    a = torch.full((n,), FPS.index(hz), device=dev)
    ts.reset()
    keys = ("outcome", "length", "nav_return", "return", "frame_cost_sum", "budget_penalty_sum", "frames", "native_scans",
            "age_ticks_sum", "age_ticks_max", "causal")
    res = {k: torch.zeros(n, device=dev) for k in keys}
    seen = torch.zeros(n, dtype=torch.bool, device=dev)
    for k in range(int(u.max_episode_length) + 5):
        _, r, d, info = ts.step(a)
        new_end = d & ~seen
        for key in res:
            res[key] = torch.where(new_end, info["episode"][key].float(), res[key])
        seen |= d
        if bool(seen.all()):
            break
    R = {k: v.cpu().numpy() for k, v in res.items()}
    tdir = [args.compare_dir] if args.compare_dir else [
        os.path.join(ROOT, TMP03, x) for x in os.listdir(os.path.join(ROOT, TMP03)) if x.endswith(f"_fixed{hz:g}Hz")]
    rows = []
    for i in range(n):
        m = json.load(open(os.path.join(tdir[0], f"episode_{i:04d}", "metadata.json")))
        rows.append({"outcome": m["outcome"], "n_steps": m["n_steps"], "episode_return": m["episode_return"],
                     "success": str(bool(m["success"])), "category": m.get("category"),
                     **{k: m["scan_gate"][k] for k in ("accepted_scans", "native_scans", "mean_obs_age_s", "max_obs_age_s")}})
    mism = {"outcome": 0, "n_steps": 0, "episode_return": 0, "accepted_scans": 0, "native_scans": 0,
            "mean_obs_age_s": 0, "max_obs_age_s": 0, "category": 0}
    book = {"causal_ne_frames_minus_1": 0, "frame_cost_sum_ne": 0, "return_ne_nav_minus_cost": 0, "budget_penalty": 0}
    for i, row in enumerate(rows):
        L = R["length"][i]
        mism["outcome"] += OUTCOME_NAMES.get(int(R["outcome"][i]), "running") != row["outcome"]
        mism["n_steps"] += int(L) != int(row["n_steps"])
        mism["episode_return"] += abs(round(float(R["nav_return"][i]), 3) - float(row["episode_return"])) > 2e-3
        mism["accepted_scans"] += int(R["frames"][i]) != int(row["accepted_scans"])
        mism["native_scans"] += int(R["native_scans"][i]) != int(row["native_scans"])
        mism["mean_obs_age_s"] += abs(round(R["age_ticks_sum"][i] * u.physics_dt / L, 4) - float(row["mean_obs_age_s"])) > 1e-4
        mism["max_obs_age_s"] += abs(round(R["age_ticks_max"][i] * u.physics_dt, 4) - float(row["max_obs_age_s"])) > 1e-4
        mism["category"] += row["category"] != eps[i].get("category")
        charged = int(R["frames"][i]) - 1                               # the reset frame is free
        book["causal_ne_frames_minus_1"] += int(R["causal"][i]) != charged
        book["frame_cost_sum_ne"] += abs(R["frame_cost_sum"][i] - fc * charged) > 1e-3
        book["return_ne_nav_minus_cost"] += abs(R["return"][i] - (R["nav_return"][i] - fc * charged)) > 1e-3
        book["budget_penalty"] += R["budget_penalty_sum"][i] != 0
    succ = float(np.mean([OUTCOME_NAMES.get(int(o), "") == "goal" for o in R["outcome"]]))
    C.update(hz=hz, tmp03_dir=os.path.relpath(tdir[0], ROOT), episodes=n, mismatches_vs_tmp03=mism,
             frame_cost_bookkeeping_violations=book, success=succ,
             success_tmp03=float(np.mean([r_["success"] == "True" for r_ in rows])),
             accepted_total=int(R["frames"].sum()), causal_total=int(R["causal"].sum()),
             sensing_return_mean=float(R["return"].mean()), nav_return_mean=float(R["nav_return"].mean()))
    ok = all(v == 0 for v in mism.values()) and all(v == 0 for v in book.values())
else:
    gen = torch.Generator(device=dev).manual_seed(0)
    fc, P = args.frame_cost, [500, 200, 100, 50, 25]
    ts = TemporalSensing(env, nav, FPS, fc, 500, 15.0)
    img, aux = ts.reset()
    log = {k: [] for k in ("now", "native", "a", "mask", "period", "r", "r_env", "d", "held", "aux", "nav_held",
                           "ep_frames", "ep_causal", "ep_len", "ep_return", "ep_nav_return", "img_eq_held")}
    for k in range(args.ticks):
        now = ts.gate.ticks(u.ep_time).clone()
        native = ts.gate.ticks(u.scan_t).clone()
        held_t = ts.gate.last_forward.clone()
        log["img_eq_held"].append((img == ts.gate.last_obs).flatten(1).all(1))
        a = torch.randint(0, 5, (n,), device=dev, generator=gen)
        log["aux"].append(aux.clone())
        (img, aux), r, d, info = ts.step(a)
        for key, v in (("now", now), ("native", native), ("a", a), ("mask", info["mask"]), ("r", r),
                       ("r_env", info["r_env"]), ("d", d), ("held", held_t), ("nav_held", ts.gate.last_forward),
                       ("ep_frames", info["episode"]["frames"]), ("ep_causal", info["episode"]["causal"]),
                       ("ep_len", info["episode"]["length"]), ("ep_return", info["episode"]["return"]),
                       ("ep_nav_return", info["episode"]["nav_return"])):
            log[key].append(v.clone())
        log["period"].append(torch.where(d, torch.full_like(ts.gate.periods, -1), ts.gate.periods))
    L = {k: torch.stack(v).cpu().numpy() for k, v in log.items()}
    bad = {"rule": 0, "native_interval": 0, "reward": 0, "frames": 0, "causal": 0, "return": 0, "return_identity": 0,
           "reset_obs": 0, "age_ratio": 0, "frame_ratio": 0, "fps_ratio": 0, "mask_without_native": 0,
           "obs_not_held_scan": int((~L["img_eq_held"]).sum())}
    n_ep = n_term_fwd = n_ticks = n_mask = 0
    lengths, outcomes = [], []
    intervals = set()
    for i in range(n):
        start = 0
        for k in range(args.ticks):
            if not (L["d"][k, i] or k == args.ticks - 1):
                continue
            seg = range(start, k + 1)
            period, nxt, last_fwd, prev_native, since, frames = 25, int(L["now"][start, i]) + 25, int(L["now"][start, i]), int(L["native"][start, i]), 0, 1
            ret = 0.0
            for j in seg:
                nat, now_, a_ = int(L["native"][j, i]), int(L["now"][j, i]), int(L["a"][j, i])
                fps_r, age_r, fr_r = L["aux"][j][i]
                bad["fps_ratio"] += abs(fps_r - (1.0 / (period * 0.01)) / 4.0) > 1e-5
                bad["age_ratio"] += abs(age_r - min(since / 25.0, 1.0)) > 1e-6
                bad["frame_ratio"] += abs(fr_r - min(frames / 500.0, 1.0)) > 1e-6
                new = nat != prev_native
                if new and j > start:
                    intervals.add(nat - prev_native)
                    bad["native_interval"] += (nat - prev_native) not in (20, 40)
                prev_native = nat if new else prev_native
                since += 1
                fwd = new and nat >= nxt
                bad["mask_without_native"] += bool(L["mask"][j, i]) and nat != now_
                if fwd:
                    last_fwd = nat
                    while nxt <= nat:
                        nxt += period
                    if P[a_] != period:
                        period, nxt = P[a_], last_fwd + P[a_]
                    since, frames = 0, frames + 1
                bad["rule"] += bool(L["mask"][j, i]) != fwd
                if j < k or not L["d"][k, i]:
                    bad["rule"] += int(L["period"][j, i]) != period
                bad["reward"] += abs(L["r"][j, i] - (L["r_env"][j, i] - fc * fwd)) > 1e-5
                ret += float(L["r"][j, i])
                n_ticks += 1
                n_mask += fwd
            if L["d"][k, i]:
                n_ep += 1
                n_term_fwd += bool(L["mask"][k, i])
                lengths.append(k + 1 - start)
                bad["frames"] += int(L["ep_frames"][k, i]) != frames
                bad["causal"] += int(L["ep_causal"][k, i]) != frames - 1
                bad["return"] += abs(L["ep_return"][k, i] - ret) > 1e-2
                bad["return_identity"] += abs(L["ep_return"][k, i] - (L["ep_nav_return"][k, i] - fc * (frames - 1))) > 1e-2
                if k + 1 < args.ticks:                    # next tick: reset scan of the new episode, 4 Hz, frame 1
                    fps_r, age_r, fr_r = L["aux"][k + 1][i]
                    bad["reset_obs"] += not (int(L["now"][k + 1, i]) == 0 and int(L["held"][k + 1, i]) == 0
                                             and abs(fps_r - 1.0) < 1e-6 and age_r == 0.0
                                             and abs(fr_r - 1 / 500) < 1e-6 and not L["mask"][k + 1, i])
            start = k + 1
    C.update(envs=n, ticks=n_ticks, episodes_completed=n_ep, accepted=int(n_mask), causal_fraction=n_mask / n_ticks,
             terminal_ticks_with_accepted_scan=n_term_fwd, native_intervals_ticks=sorted(intervals), violations=bad,
             episode_length_ticks_mean_max=[float(np.mean(lengths)), int(np.max(lengths))] if lengths else None,
             applied_action_hist=np.bincount(L["a"][L["mask"].astype(bool)].astype(int), minlength=5).tolist())
    ok = all(v == 0 for v in bad.values()) and n_ep > 0 and not C["nav_contract_mismatches"]
C["nav_state_unchanged"] = all(torch.equal(v, nav_before[k]) for k, v in nav.state_dict().items())
out["pass"] = bool(ok and C["nav_state_unchanged"])
odir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(ROOT, args.out_dir)
os.makedirs(odir, exist_ok=True)
tag = (f"fixed{args.fixed:g}Hz" + ("_vs_" + os.path.basename(os.path.normpath(args.compare_dir)) if args.compare_dir else "")
       if args.fixed else "adaptive")
J = lambda o: o.item() if hasattr(o, "item") else str(o)  # noqa: E731
tag += f"_{args.tag}" if args.tag else ""
out["command"] = sys.argv
out["repo"] = X.git_state(X.REPO_ROOT)
json.dump(out, open(os.path.join(odir, f"tmp04_validation_{tag}.json"), "w"), indent=1, default=J)
print("[TMP04-VALIDATION]", json.dumps(out, default=J), flush=True)
os._exit(0)
