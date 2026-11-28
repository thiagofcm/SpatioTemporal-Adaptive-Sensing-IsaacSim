"""Pre-refactor snapshot (AdaptiveSensingOld) vs reorganized code (AdaptiveSensing): bitwise on CPU."""
import sys, os
from types import SimpleNamespace
import torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.getcwd() + "/tests/unit")
import test_spatiotemporal_sensing as TS
import test_temporal_sensing as TT
from AdaptiveSensingOld.training.spatiotemporal.agent import SectionSensingAgent as OldA
from AdaptiveSensingOld.training.spatiotemporal.ppo import section_minibatch_update as old_upd, compute_gae as old_gae
from AdaptiveSensingOld.training.spatiotemporal.sensing import SpatiotemporalSensing as OldS
from AdaptiveSensingOld.evaluation.spatiotemporal import section_metrics as OldM
from AdaptiveSensingOld.training.temporal_sensing import TemporalSensing as OldT
from AdaptiveSensingOld.training.sensing_agent import SensingAgent as OldTA
from AdaptiveSensingOld.training.recurrent_ppo import minibatch_update as old_tupd
from AdaptiveSensing.training.spatiotemporal.sensing_agent import SectionSensingAgent as NewA
from AdaptiveSensing.training.spatiotemporal.recurrent_ppo import section_minibatch_update as new_upd, compute_gae as new_gae
from AdaptiveSensing.training.spatiotemporal.spatiotemporal_sensing import SpatiotemporalSensing as NewS
from AdaptiveSensing.evaluation.spatiotemporal import metrics as NewM
from AdaptiveSensing.training.temporal.temporal_sensing import TemporalSensing as NewT
from AdaptiveSensing.training.temporal.sensing_agent import SensingAgent as NewTA
from AdaptiveSensing.training.temporal.recurrent_ppo import minibatch_update as new_tupd
res = {}
ARGS = SimpleNamespace(clip_coef=0.2, norm_adv=True, clip_vloss=True, ent_coef=0.05, vf_coef=0.5, max_grad_norm=0.5)

def eq_tree(a, b):
    if isinstance(a, dict): return a.keys() == b.keys() and all(eq_tree(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)): return len(a) == len(b) and all(eq_tree(x, y) for x, y in zip(a, b))
    if torch.is_tensor(a): return torch.equal(a, b)
    return a == b

# ---- agents: full size and small, init + forward + update (spatiotemporal and temporal)
for name, OA, NA, kw, S in (("sts02_agent", OldA, NewA, {}, 3), ("tmp02_agent", OldTA, NewTA, {}, None)):
    ok = True
    for seed in (0, 1, 7):
        torch.manual_seed(seed); a0 = OA(); torch.manual_seed(seed); a1 = NA()
        ok &= list(a0.state_dict()) == list(a1.state_dict()) and eq_tree(dict(a0.state_dict()), dict(a1.state_dict()))
        g = torch.Generator().manual_seed(seed); B = 6
        img, aux = torch.rand(B, 1, 34, 139, generator=g), torch.rand(B, 9 if S else 3, generator=g)
        st, d = a0.initial_state(B, "cpu"), (torch.rand(B, generator=g) < .3).float()
        act = torch.randint(0, 5, (B, S) if S else (B,), generator=g)
        o0 = a0.get_action_and_value(img, aux, st, d, act); o1 = a1.get_action_and_value(img, aux, st, d, act)
        ok &= eq_tree(o0, o1)
    res[name] = ok

# ---- updates on a random rollout buffer (small image), gradients bitwise
def buf_for(S, T=10, N=8, seed=3):
    g = torch.Generator().manual_seed(seed)
    sh = (T, N, S) if S else (T, N)
    b = {"img": torch.rand(T, N, 1, 34, 139, generator=g), "aux": torch.rand(T, N, 9 if S else 3, generator=g),
         "dones": (torch.rand(T, N, generator=g) < .1).float(), "masks": (torch.rand(*sh, generator=g) < .4).float(),
         "actions": torch.randint(0, 5, sh, generator=g).float(), "logprobs": -torch.rand(*sh, generator=g) * 2,
         "advantages": torch.randn(T, N, generator=g), "returns": torch.randn(T, N, generator=g),
         "values": torch.randn(T, N, generator=g)}
    st = (torch.randn(1, N, 64, generator=g) * .1, torch.randn(1, N, 64, generator=g) * .1)
    return b, st
for name, OA, NA, fo, fn, S in (("sts02_update", OldA, NewA, old_upd, new_upd, 3), ("tmp02_update", OldTA, NewTA, old_tupd, new_tupd, None)):
    b, st = buf_for(S)
    torch.manual_seed(0); a0 = OA(); torch.manual_seed(0); a1 = NA()
    mb = torch.tensor([3, 0, 6, 5])
    out0 = fo(a0, torch.optim.SGD(a0.parameters(), lr=0), b, mb, st, ARGS, chunk_envs=2, step=False)
    out1 = fn(a1, torch.optim.SGD(a1.parameters(), lr=0), b, mb, st, ARGS, chunk_envs=2, step=False)
    ok = all(torch.equal(out0[k], out1[k]) for k in out0 if torch.is_tensor(out0[k]))
    ok &= all(torch.equal(p.grad, q.grad) for p, q in zip(a0.parameters(), a1.parameters()))
    o0, o1 = torch.optim.Adam(a0.parameters(), lr=1e-3, eps=1e-5), torch.optim.Adam(a1.parameters(), lr=1e-3, eps=1e-5)
    for _ in range(2):
        fo(a0, o0, b, mb, st, ARGS, chunk_envs=2); fn(a1, o1, b, mb, st, ARGS, chunk_envs=2)
    ok &= eq_tree(dict(a0.state_dict()), dict(a1.state_dict()))
    res[name] = ok
g = torch.Generator().manual_seed(9)
r, v, d = torch.randn(20, 5, generator=g), torch.randn(20, 5, generator=g), (torch.rand(20, 5, generator=g) < .2).float()
nv, nd = torch.randn(1, 5, generator=g), torch.tensor([0., 1, 0, 0, 1])
res["gae"] = eq_tree(old_gae(r, v, d, nv, nd, .99, .98), new_gae(r, v, d, nv, nd, .99, .98))

# ---- sensing wrappers on the FakeEnv, random actions, several episodes per env
def run_s(Cls, acts, reset_hz=None, fc=0.25, budget=12):
    env = TS.WideEnv(6, [list(x) for x in TS.LENS])
    nav = lambda o: (env.nav_inputs.append(o["lidar"].clone()), torch.zeros(6, 2))[1]
    ss = Cls(env, nav, TS.LAYOUT, TS.FPS, fc, budget, 15.0, reset_hz=reset_hz)
    out = [ss.reset()]
    for k in range(acts.shape[0]):
        o, rr, dd, info = ss.step(acts[k])
        out.append((o, rr, dd, info["mask"], info["d_fse"], {k_: v_ for k_, v_ in info["episode"].items()}, env.nav_inputs[-1]))
    return out
acts = torch.randint(0, 5, (900, 6, 3), generator=torch.Generator().manual_seed(4))
res["sts02_sensing_random"] = eq_tree(run_s(OldS, acts), run_s(NewS, acts))
fixed = torch.tensor([4, 2, 0]).expand(900, 6, 3).clone()
res["sts02_sensing_fixed_4_1_0.2"] = eq_tree(run_s(OldS, fixed, (4.0, 1.0, 0.2)), run_s(NewS, fixed, (4.0, 1.0, 0.2)))
def run_t(Cls, acts):
    env = TT.FakeEnv(6, [list(x) for x in TS.LENS])
    nav = lambda o: (env.nav_inputs.append(o["lidar"].clone()), torch.zeros(6, 2))[1]
    ts = Cls(env, nav, TT.FPS, 0.25, 12, 15.0)
    out = [ts.reset()]
    for k in range(acts.shape[0]):
        o, rr, dd, info = ts.step(acts[k]); out.append((o, rr, dd, info["mask"], dict(info["episode"]), env.nav_inputs[-1]))
    return out
ta = torch.randint(0, 5, (900, 6), generator=torch.Generator().manual_seed(4))
res["tmp02_sensing_random"] = eq_tree(run_t(OldT, ta), run_t(NewT, ta))

# ---- tables
w = (1564 / 4726, 1598 / 4726, 1564 / 4726)
base = dict(episode=3, seed=11, env_outcome="safety_violation", n_steps=40, nav_return=-21.123, final_goal_distance_m=4.2,
            distance_traveled_m=1.5, final_pose=(1.0, 2.0, 0.5), collision_kind="wall", start=(2.4, 2.4, -3.0),
            goal=(-2.0, -2.0), frame_cost=0.2, budget=500, budget_penalty=15.0, weights=w)
rows_eq = []
for hz, fse in (((4.0, 1.0, 0.2), 10.302158), ((2.0, 2.0, 2.0), 17.0), (None, 6.70496)):
    kw = dict(base, hz=hz, fse=fse, extra={"section_mean_fps": "(0.4, 0.3, 1.5)", "section_frame_count": "(5, 4, 22)"})
    if hz is None: kw.update(policy_type="adaptive", mean_fps=0.737391)
    r0, r1 = OldM.episode_row(**kw), NewM.episode_row(**kw)
    rows_eq.append(r0 == r1); rr = [r1] * 3
res["tables_rows"] = all(rows_eq)
res["tables_fields"] = (OldM.episode_fields(("left", "center", "right"), 2) == NewM.episode_fields(("left", "center", "right"), 2)
                        and OldM.summary_fields(("left",)) == NewM.summary_fields(("left",))
                        and OldM.ADAPTIVE_EPISODE_FIELDS == NewM.ADAPTIVE_EPISODE_FIELDS
                        and OldM.ADAPTIVE_SUMMARY_FIELDS == NewM.ADAPTIVE_SUMMARY_FIELDS)
res["tables_summarize_adaptive"] = OldM.summarize_adaptive(rr, "x") == NewM.summarize_adaptive(rr, "x")
print(res); print("ALL EQUAL" if all(res.values()) else "DIFFERENCES")
