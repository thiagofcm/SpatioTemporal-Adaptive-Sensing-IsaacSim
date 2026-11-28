"""Evaluation of a trained spatiotemporal sensing policy (STS02 checkpoint) over the frozen NAV05 policy, on the TMP01 /
STS01 protocol (ref_chase_c10: the same 100 episodes, seeds, scene as the fixed-rate and fixed-section evaluations).

Sensing exactly as in training (AdaptiveSensing/training/spatiotemporal/spatiotemporal_sensing.py: per-section real-robot gate, each
section's decision at a control instant gates that instant's native scan for that section, set_target_fps per section
on acceptance, reset rates 4 Hz); the sensing policy acts deterministically (argmax per section, as the reference
evaluator) with its LSTM state reset at every episode start. Tables: the clean reference schema + two ordered section
tuples (AdaptiveSensing/evaluation/spatiotemporal/metrics.py); adaptive_return with the checkpoint's training
frame cost unless --frame_cost is given. Per-episode recordings only with --record (section-aware lidar.npz, as STS01).

    bin/isaacrun -g 6 -- python AdaptiveSensing/scripts/spatiotemporal/evaluate_adaptive.py --headless \
        --checkpoint <run>/checkpoints/model_00763.pt [--record]
    --force_sections fL fC fR: constant actions and gate reset rates instead of the policy (validation: must reproduce
                               the STS01 fixed-section evaluation of the same rates)
Output: AdaptiveSensing/eval/spatiotemporal/<exp_id>/<protocol>/<run>_model_<iteration>/ (+ the protocol summary.csv row)
"""
import argparse
import json
import math
import os
import sys
import time

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from tools import experiments as X  # noqa: E402

NATIVE_PERIOD_S = 0.25
PROTOCOLS = {"ref_chase_c10": dict(episodes=100, start_seed=4000, goal=(-2.0, -2.0), timeout_s=70.0)}

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True, help="STS02 checkpoint (train_spatiotemporal_ppo.py model_<iteration>.pt)")
p.add_argument("--protocol", default="ref_chase_c10", choices=sorted(PROTOCOLS))
p.add_argument("--seed", type=int, default=42)                  # env seed of the protocol (as TMP01 / STS01)
p.add_argument("--frame_cost", type=float, default=None, help="default: the checkpoint's training frame cost")
p.add_argument("--budget", type=int, default=None, help="default: the checkpoint's budget")
p.add_argument("--budget_penalty", type=float, default=None, help="default: the checkpoint's budget penalty")
p.add_argument("--force_sections", type=float, nargs="+", default=None,
               help="validation: constant per-section rates (left to right) instead of the policy")
p.add_argument("--record", action="store_true", help="also write per-episode recordings (episode_NNNN/)")
p.add_argument("--fast_path", default="all", help="env performance fast path (bitwise-equivalent): all | none | items")
p.add_argument("--out_dir", default=None)
p.add_argument("--overwrite", action="store_true")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
for k, v in PROTOCOLS[args.protocol].items():
    setattr(args, k, v)
ck_path = os.path.abspath(args.checkpoint)
run_dir = os.path.dirname(os.path.dirname(ck_path))
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import st_nav.tasks.nav2d  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from st_nav.scenes import corridor_static_random as S  # noqa: E402
from st_nav.scenes._obstacle_motion import OBSTACLE_RADIUS  # noqa: E402
from st_nav.tasks.nav2d.corridor_env import OUTCOME_NAMES  # noqa: E402
from AdaptiveSensing.common.nav_policy import load_nav_policy, nav_run_cfgs  # noqa: E402
from AdaptiveSensing.evaluation.spatiotemporal import metrics as SM  # noqa: E402
from AdaptiveSensing.evaluation.spatiotemporal.recorder import SectionEpisodeRecorder  # noqa: E402
from AdaptiveSensing.evaluation.spatiotemporal.sections import SectionLayout  # noqa: E402
from AdaptiveSensing.training.spatiotemporal.sensing_agent import SectionSensingAgent  # noqa: E402
from AdaptiveSensing.training.spatiotemporal.spatiotemporal_sensing import SpatiotemporalSensing  # noqa: E402
from tools import episode_data as ED  # noqa: E402

t_start = time.time()
ck = torch.load(ck_path, map_location="cpu", weights_only=False)
A_ = ck["args"]
exp_id = ck.get("exp_id", "STS02_chase-ob1ob2_adaptive-nav05")
frame_cost = float(A_["frame_cost"] if args.frame_cost is None else args.frame_cost)
budget = int(A_["budget"] if args.budget is None else args.budget)
budget_penalty = float(A_["budget_penalty"] if args.budget_penalty is None else args.budget_penalty)
fps_choices = [float(f) for f in ck["fps_choices"]]
forced = args.force_sections
if forced is not None and (len(forced) != len(A_["sections"]) or any(f not in fps_choices for f in forced)):
    raise SystemExit(f"--force_sections needs {len(A_['sections'])} rates from {fps_choices}")
config = None if forced is None else "-".join(f"{h:g}" for h in forced)
policy_name = os.path.basename(run_dir) + f"_model_{int(ck['iteration']):05d}" + (
    f"_forced{config}Hz" if forced is not None else "")
if args.out_dir is None:
    args.out_dir = str(X.paths(exp_id)["eval"] / args.protocol / policy_name)
if os.path.exists(os.path.join(args.out_dir, "episodes.csv")) and not args.overwrite:
    raise SystemExit(f"{args.out_dir} already has results; pass --overwrite")
nav_ck = A_["nav_checkpoint"] if os.path.isabs(A_["nav_checkpoint"]) else os.path.join(X.REPO_ROOT, A_["nav_checkpoint"])


def reference_start_pose(seed):                    # = evaluate_3d.py / evaluate_fixed_rate.py / evaluate_fixed_sections.py
    rng = np.random.default_rng(seed)
    i = int(rng.integers(len(S.START_POSE_LIST)))
    dyaw = float(rng.uniform(-S.START_YAW_NOISE, S.START_YAW_NOISE))
    return i, (*S.START_POSE_LIST[i], (S.START_YAW_CENTER + dyaw + math.pi) % (2 * math.pi) - math.pi)


dev = args.device
n = args.episodes
starts = [reference_start_pose(args.start_seed + i) for i in range(n)]
nav_agent_cfg, nav_run_exp, cfg = nav_run_cfgs(nav_ck, dev)      # NAV05's env settings (= TMP01 / STS01) + protocol
cfg.scene.num_envs, cfg.sim.device, cfg.seed, cfg.episode_length_s = n, dev, args.seed, args.timeout_s
cfg.start_poses = tuple(s for _, s in starts)
cfg.goals = (tuple(args.goal),)
cfg.fast_path = () if args.fast_path == "none" else tuple(x.strip() for x in args.fast_path.split(","))
genv = gym.make("STNav-TB4-Corridor-Lidar3D-v0", cfg=cfg)
env = RslRlVecEnvWrapper(genv, clip_actions=nav_agent_cfg.clip_actions)
nav = load_nav_policy(env, nav_agent_cfg, nav_ck, dev)
u = genv.unwrapped
corr = u.corr
if abs(u.scan_period - NATIVE_PERIOD_S) > 1e-9 or abs(u.step_dt - 0.2) > 1e-9:
    raise SystemExit(f"unexpected timing: native period {u.scan_period} s, control step {u.step_dt} s")
layout = SectionLayout.from_grid(corr.lidar.cfg.grid_col, u.img_shape[2], A_["sections"])
if layout.to_dict()["rays"] != ck["sections"]["rays"] or layout.to_dict()["columns"] != ck["sections"]["columns"]:
    raise SystemExit(f"section layout of the env {layout.to_dict()['rays']} differs from the checkpoint's")
NS, names, w = layout.n_sections, layout.names, layout.weights
agent = SectionSensingAgent(tuple(ck["img_shape"]), NS, len(fps_choices), A_["lstm_hidden_size"],
                            tuple(A_["cnn_channels"]), A_["cnn_kernel"], A_["cnn_stride"], A_["cnn_projection_dim"]).to(dev)
agent.load_state_dict(ck["model_state_dict"])
agent.eval()
sense = SpatiotemporalSensing(env, nav, layout, fps_choices, frame_cost, budget, budget_penalty, reset_hz=forced)
gate = sense.gate
t_setup = time.time() - t_start
torch.set_grad_enabled(False)

lstm = agent.initial_state(n, dev)
force_idx = None if forced is None else torch.tensor([fps_choices.index(f) for f in forced], device=dev).expand(n, NS)


def decide(img, aux, done):
    """Sensing action of this instant, (N, S) (argmax per section; LSTM reset where done)."""
    global lstm
    if force_idx is not None:
        return force_idx
    a, _, _, _, lstm = agent.get_action_and_value(img, aux, lstm, done, deterministic=True)
    return a


rec = SectionEpisodeRecorder(u, layout, capture_lidar=args.record)
img, aux = sense.reset()
rec.record_reset(sense.obs)
p0, _ = corr.robot_pose2d()
chk_start = float(torch.max((p0 - corr.start[:, :2]).norm(dim=1)))
chk_goal = float((corr.goal - torch.tensor(args.goal, device=dev)).abs().max())
om = corr.obs_model
ob_ep = {"active": om.active.cpu().numpy().copy(), "speed": om.speed.cpu().numpy().copy(),
         "path_y": om.path_y.cpu().numpy().copy()}
done_once = torch.zeros(n, dtype=torch.bool, device=dev)
ret = torch.zeros(n, device=dev)
path = torch.zeros(n, device=dev)
res = {k: torch.zeros(n, device=dev) for k in ("outcome", "steps", "final_dist", "ret", "path")}
SN = ("return", "length", "native_scans", "causal", "decisions", "fps_inforce_sum", "fps_applied_sum", "applied",
      "age_ticks_sum", "age_ticks_max", "acq", "budget_exceeded")
sens = {k: torch.zeros(n, NS, device=dev) if k in ("fps_inforce_sum", "fps_applied_sum", "applied", "age_ticks_sum",
                                                    "age_ticks_max", "acq") else torch.zeros(n, device=dev) for k in SN}
sens["fse"] = torch.zeros(n, dtype=torch.float64, device=dev)
sens["n_any"] = torch.zeros(n, device=dev)
applied_hist = torch.zeros(n, NS, len(fps_choices), device=dev)
a = decide(img, aux, torch.zeros(n, device=dev))
sense.gate_step(a)                                                   # tick 0 (the reset scan is not new)
rec.record_section_rates(sense.fps_t[a], gate.hz_in_force())         # recording only (row 0)
prev = p0.clone()
t_loop = time.time()
for k in range(int(u.max_episode_length) + 2):
    alive = ~done_once
    applied_hist += torch.nn.functional.one_hot(sense._tick[0], len(fps_choices)).float() * (
        sense._tick[2] & alive[:, None]).float()[..., None]
    (img, aux), r, d, info = sense.advance()
    term = rec.end_state
    new_end = d & alive
    if bool(new_end.any()):                                          # first episode ends: freeze its sensing record
        E = info["episode"]
        for key in SN:
            v = E[key].float()
            sens[key] = torch.where(new_end.view(-1, *([1] * (v.dim() - 1))), v, sens[key])
        sens["fse"] = torch.where(new_end, E["fse_exact"], sens["fse"])
        sens["n_any"] = torch.where(new_end, info["gate_end"]["n_any"].float(), sens["n_any"])
    a = decide(img, aux, d.float())                                  # next instant: decide and gate its scan
    fwd = sense.gate_step(a)
    rew, dones, ext = info["r_env"], info["dones"], info["extras"]
    rec.record_step_sections(info["nav_action"], rew, dones, ext, sense.obs, fwd,
                             t_scan=gate.last_forward.max(1).values.float() * u.physics_dt)
    rec.record_section_rates(sense.fps_t[a], gate.hz_in_force())     # recording only: selected / in-force rates
    pos_end = torch.stack([term["x"], term["y"]], 1)
    path += torch.where(alive, (pos_end - prev).norm(dim=1), torch.zeros_like(path))
    ret += torch.where(alive, rew, torch.zeros_like(rew))
    if bool(new_end.any()):
        res["outcome"][new_end] = ext["outcome"][new_end].float()
        res["steps"][new_end] = float(k + 1)
        res["final_dist"][new_end] = term["goal_d"][new_end]
        res["ret"][new_end], res["path"][new_end] = ret[new_end], path[new_end]
        done_once |= new_end
    prev = corr.robot_pose2d()[0].clone()
    if bool(done_once.all()):
        break
t_eval = time.time() - t_loop

R = {k: v.cpu().numpy() for k, v in res.items()}
SE = {k: v.cpu().numpy() for k, v in sens.items()}
H = applied_hist.cpu().numpy()
dtp = u.physics_dt
out_dir = args.out_dir
os.makedirs(out_dir, exist_ok=True)
sensing_cfg = {"policy": "forced constant section rates (validation)" if forced is not None else
               "trained sensing policy, deterministic (argmax per section), LSTM reset per episode",
               "checkpoint": os.path.relpath(ck_path, X.REPO_ROOT), "iteration": int(ck["iteration"]),
               "global_step": int(ck["global_step"]), "fps_choices": fps_choices, "sections": layout.to_dict(),
               "reset_hz": list(sense.reset_hz), "frame_cost": frame_cost, "budget": budget,
               "budget_penalty": budget_penalty,
               "gate": "real-robot gate + set_target_fps per section (AdaptiveSensing/evaluation/spatiotemporal/"
                       "scan_gate.py), each section's decision at a control instant gates that instant's native "
                       "scan (AdaptiveSensing/training/spatiotemporal/spatiotemporal_sensing.py)",
               "native_lidar_period_s": u.scan_period, "control_dt_s": u.step_dt, "physics_dt_s": dtp,
               "section_tuple_order": list(names)}
with open(os.path.join(out_dir, "run_config.json"), "w") as f:
    json.dump({"exp_id": exp_id, "protocol": args.protocol, "sensing": sensing_cfg,
               "nav_checkpoint": os.path.relpath(nav_ck, X.REPO_ROOT), "training_run": os.path.relpath(run_dir, X.REPO_ROOT),
               "settings": {k: getattr(args, k) for k in ("episodes", "start_seed", "goal", "timeout_s", "seed",
                                                          "force_sections", "record", "fast_path")},
               "command": sys.argv, "repo": X.git_state(X.REPO_ROOT), "recording_schema": ED.SCHEMA_VERSION,
               "env_cfg_resolved": cfg.to_dict()}, f, indent=1, default=str)

rows, diag = [], []
chk = {"adaptive_return_vs_reward_sum_max_diff": 0.0, "fse_vs_acquisitions_max_diff": 0.0}
for i in range(n):
    oc = OUTCOME_NAMES.get(int(R["outcome"][i]), "running")
    ns = int(R["steps"][i])
    last = rec.rows[ns]                                              # terminal state (= trajectory.csv last row)
    fx, fy, fth = (round(float(last[c][i]), 6) for c in ("x", "y", "yaw"))
    kind, _ = SM.collision_type_mem(fx, fy, rec.geometry(i)["walls"], last["obst"][i][:, :2], ob_ep["active"][i],
                                    OBSTACLE_RADIUS)
    L = max(int(SE["length"][i]), 1)
    mean_sec = SE["fps_inforce_sum"][i] / L                          # (S,) mean rate in force per section
    acq = [int(x) for x in SE["acq"][i]]
    fse = float(SE["fse"][i])
    chk["fse_vs_acquisitions_max_diff"] = max(chk["fse_vs_acquisitions_max_diff"],
                                              abs(fse - sum(r_ * a_ for r_, a_ in zip(layout.rays, acq)) / layout.total_rays))
    row = SM.episode_row(
        episode=i, seed=rec.seeds0["episode_seed"][i], hz=forced, fse=fse, env_outcome=oc, n_steps=ns,
        nav_return=round(float(R["ret"][i]), 3), final_goal_distance_m=round(float(R["final_dist"][i]), 4),
        distance_traveled_m=round(float(R["path"][i]), 3), final_pose=(fx, fy, fth), collision_kind=kind,
        start=(starts[i][1][0], starts[i][1][1], round(starts[i][1][2], 5)), goal=args.goal, frame_cost=frame_cost,
        budget=budget, budget_penalty=budget_penalty, weights=w,
        extra={"section_mean_fps": SM.section_tuple(mean_sec), "section_frame_count": SM.section_tuple(acq)},
        policy_type="fixed_sections" if forced is not None else "adaptive",
        mean_fps=None if forced is not None else float(sum(w_ * m_ for w_, m_ in zip(w, mean_sec))))
    chk["adaptive_return_vs_reward_sum_max_diff"] = max(chk["adaptive_return_vs_reward_sum_max_diff"],
                                                        abs(row["adaptive_return"] - float(SE["return"][i])))
    rows.append(row)
    ap = SE["applied"][i]
    diag.append({"episode": i, "outcome": oc, "n_steps": ns, "fse": round(fse, 6), "acquisitions": acq,
                 "accepted_scans": int(SE["n_any"][i]), "native_scans": int(SE["native_scans"][i]),
                 "applied_decisions": [int(x) for x in ap],
                 "mean_applied_fps": [round(float(SE["fps_applied_sum"][i][s] / ap[s]), 4) if ap[s] else None
                                      for s in range(NS)],
                 "mean_obs_age_s": [round(float(SE["age_ticks_sum"][i][s]) * dtp / L, 4) for s in range(NS)],
                 "max_obs_age_s": [round(float(SE["age_ticks_max"][i][s]) * dtp, 4) for s in range(NS)],
                 "applied_decisions_by_fps": {nm: {f"{f:g}": int(H[i, s, j]) for j, f in enumerate(fps_choices)}
                                              for s, nm in enumerate(names)},
                 "start_pose_index": starts[i][0], "ob_speed_mps": ob_ep["speed"][i].round(4).tolist(),
                 "ob_path_y_m": ob_ep["path_y"][i].round(4).tolist()})
fields = SM.ADAPTIVE_EPISODE_FIELDS
if args.record:
    def episode_meta(e, row):
        return {"episode_index": e, "exp_id": exp_id, "protocol": args.protocol, "policy": policy_name,
                "checkpoint": os.path.relpath(ck_path, X.REPO_ROOT),
                "seeds": {"start_pose_seed": args.start_seed + e, "static_obstacles_seed": None, "env_seed": args.seed},
                "goal": {"x": args.goal[0], "y": args.goal[1]}, "deterministic_policy": True,
                "section_gate": {**sensing_cfg, **diag[e]},
                **{k: row[k] for k in ("outcome", "success", "n_steps", "nav_return", "final_goal_distance_m",
                                       "distance_traveled_m")}}
    rec.export(out_dir, R["steps"], rows, rec.static_metadata(cfg), episode_meta)
    ED.write_json(os.path.join(out_dir, "world_geometry.json"), rec.fixed_geometry())
SM.write_episodes(os.path.join(out_dir, "episodes.csv"), rows, fields)
summary = SM.summarize_adaptive(rows, policy_name)
steps_all = np.array([d_["n_steps"] for d_ in diag])
S_ = {"summary": summary, "tables_schema": "AdaptiveSensing/evaluation/spatiotemporal/metrics.py (STS02)",
      "sensing_policy": sensing_cfg,
      "outcomes": {name: int(sum(d_["outcome"] == name for d_ in diag)) for name in list(OUTCOME_NAMES.values()) + ["running"]},
      "sensing": {"fse_mean": float(np.mean([d_["fse"] for d_ in diag])),
                  "acquisitions_mean": dict(zip(names, np.mean([d_["acquisitions"] for d_ in diag], 0).round(3).tolist())),
                  "applied_decisions_by_fps": {nm: {f"{f:g}": int(H[:, s, j].sum()) for j, f in enumerate(fps_choices)}
                                               for s, nm in enumerate(names)},
                  "obs_age_s_mean": dict(zip(names, (np.array([d_["mean_obs_age_s"] for d_ in diag])
                                                     * steps_all[:, None]).sum(0) / steps_all.sum())),
                  "obs_age_s_max": dict(zip(names, np.max([d_["max_obs_age_s"] for d_ in diag], 0).tolist()))},
      "episodes": diag,
      "checks": {"max_start_placement_err_m": chk_start, "max_goal_err": chk_goal, **chk},
      "timing_s": {"launch_and_setup": round(t_setup, 1), "episodes": round(t_eval, 1),
                   "total": round(time.time() - t_start, 1)}}
json.dump(S_, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=float)
SM.update_summary_csv(os.path.join(os.path.dirname(os.path.normpath(out_dir)), "summary.csv"), summary,
                      SM.ADAPTIVE_SUMMARY_FIELDS)
print("[STS-EVAL-ADAPTIVE]", json.dumps({"summary": summary, "checks": S_["checks"], "timing_s": S_["timing_s"]},
                                        default=float), flush=True)
os._exit(0)
