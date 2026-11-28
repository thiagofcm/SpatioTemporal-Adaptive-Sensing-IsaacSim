"""SpatiotemporalSensing (AdaptiveSensing/training/spatiotemporal/spatiotemporal_sensing.py) on the torch-only stand-in for the Isaac
Lab env of the TMP02 tests (a copy of the tests/unit/test_temporal_sensing.py FakeEnv: native 4 Hz scheduler at the 5 Hz control
instants, DirectRLEnv auto-reset order), widened to a 2 x 7 image with sections of 2 / 3 / 2 columns (4 / 6 / 4 rays:
unequal weights). Every column of a scan carries (scan tick, episode id), so the age and origin of every column of the
composite are checked. TemporalSensing is imported only as the reference for the uniform-action equivalence check.

Checks: identical actions in all sections = TemporalSensing (rewards, any-section mask, per-section ratios = TMP02
ratios, NAV05 inputs, episode counters) bitwise; each section = the literal real-robot rule with re-anchoring; column
origins; ignored-action invariance; FSE and reward decomposition; nine-variable observation and normalization
(sum_s w_s beta_s = FSE / budget); reset observation; terminal tick; budget penalty once; fixed rates = the STS01 gate."""
import os
import sys

import pytest
import torch
from tensordict import TensorDict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from AdaptiveSensing.evaluation.spatiotemporal.scan_gate import SectionScanGate  # noqa: E402
from AdaptiveSensing.evaluation.spatiotemporal.sections import SectionLayout  # noqa: E402
from AdaptiveSensing.training.spatiotemporal.spatiotemporal_sensing import SpatiotemporalSensing, aux_names  # noqa: E402
from AdaptiveSensing.training.temporal.temporal_sensing import TemporalSensing  # noqa: E402

# FakeEnv: copy of the TMP02 test fixture (tests/unit/test_temporal_sensing.py), kept independent
FPS = [0.2, 0.5, 1.0, 2.0, 4.0]
PERIODS = [500, 200, 100, 50, 25]


class FakeEnv:
    """Native LiDAR scheduler of corridor_env._get_observations; episodes end after `ep_len[i]` control steps."""

    def __init__(self, n, ep_lens, r_env=1.0):
        self.num_envs, self.device = n, "cpu"
        self.unwrapped = self
        self.step_dt, self.physics_dt, self.scan_period = 0.2, 0.01, 0.25
        self.ep_lens = [list(x) for x in ep_lens]                # episode lengths per env, consumed in order
        self.ep_time = torch.zeros(n)
        self.next_scan_t = torch.zeros(n)
        self.scan_t = torch.zeros(n)
        self.ep_len = torch.zeros(n, dtype=torch.long)
        self.ep_id = torch.zeros(n)
        self.r_env = r_env
        self.lidar = torch.zeros(n, 1, 2, 3)
        self.nav_inputs = []
        self._obs()

    def _scan(self):
        tol = 0.5 * self.physics_dt
        due = self.ep_time + tol >= self.next_scan_t
        self.scan_t = torch.where(due, self.ep_time, self.scan_t)
        self.next_scan_t = torch.where(due, self.next_scan_t + self.scan_period * torch.ceil(
            (self.ep_time + tol - self.next_scan_t) / self.scan_period).clamp(min=1), self.next_scan_t)
        tick = torch.round(self.scan_t / self.physics_dt)
        new = self.lidar.clone()
        new[:, 0, 0, 0], new[:, 0, 0, 1] = tick, self.ep_id
        self.lidar = torch.where(due.view(-1, 1, 1, 1), new, self.lidar)

    def _obs(self):
        self._scan()
        self.obs = TensorDict({"policy": torch.stack([self.ep_time, self.ep_id], 1), "lidar": self.lidar.clone()},
                              batch_size=[self.num_envs])
        return self.obs

    def get_observations(self):
        return self.obs

    def step(self, act):
        self.ep_len += 1
        self.ep_time += self.step_dt
        lim = torch.tensor([x[0] if x else 10 ** 9 for x in self.ep_lens])
        done = self.ep_len >= lim
        rew = torch.full((self.num_envs,), self.r_env) + 0.01 * self.ep_len.float()
        outcome = torch.where(done, torch.ones_like(self.ep_len), torch.zeros_like(self.ep_len))
        for i in torch.nonzero(done).flatten().tolist():           # auto-reset (DirectRLEnv: after rewards)
            self.ep_lens[i].pop(0)
            self.ep_time[i], self.next_scan_t[i], self.ep_len[i] = 0.0, 0.0, 0
            self.ep_id[i] += 1
        obs = self._obs()
        return obs, rew, done.long(), {"outcome": outcome, "time_outs": torch.zeros_like(done)}



W, ROWS = 7, 2
LAYOUT = SectionLayout.from_grid([c for _ in range(ROWS) for c in range(W)], W, (2, 3, 2))
NS = 3


class WideEnv(FakeEnv):
    """FakeEnv with a (1, 2, 7) image: row 0 = scan tick, row 1 = episode id, in every column."""

    def __init__(self, n, ep_lens, r_env=1.0):
        self._w = True
        super().__init__(n, ep_lens, r_env)

    def _scan(self):
        if not hasattr(self, "lidar") or self.lidar.shape[-1] != W:
            self.lidar = torch.zeros(self.num_envs, 1, ROWS, W)
        tol = 0.5 * self.physics_dt
        due = self.ep_time + tol >= self.next_scan_t
        self.scan_t = torch.where(due, self.ep_time, self.scan_t)
        self.next_scan_t = torch.where(due, self.next_scan_t + self.scan_period * torch.ceil(
            (self.ep_time + tol - self.next_scan_t) / self.scan_period).clamp(min=1), self.next_scan_t)
        new = self.lidar.clone()
        new[:, 0, 0, :] = torch.round(self.scan_t / self.physics_dt)[:, None]
        new[:, 0, 1, :] = self.ep_id[:, None]
        self.lidar = torch.where(due.view(-1, 1, 1, 1), new, self.lidar)


def make(n, ep_lens, fc=0.1, budget=500, bp=15.0, reset_hz=None):
    env = WideEnv(n, ep_lens)

    def nav(o):
        env.nav_inputs.append(o["lidar"][:, 0].clone())               # (N, 2, W)
        return torch.zeros(n, 2)

    return env, SpatiotemporalSensing(env, nav, LAYOUT, FPS, fc, budget, bp, reset_hz=reset_hz)


def run(env, ss, actions):
    """actions: (K, N, S) indices. Per-tick records (observation before the tick, outputs of the tick)."""
    img, aux = ss.reset()
    recs = []
    for k in range(actions.shape[0]):
        rec = {"img": img[:, 0].clone(), "aux": aux.clone(), "now": torch.round(env.ep_time / env.physics_dt),
               "ep": env.ep_id.clone(), "native_tick": torch.round(env.scan_t / env.physics_dt), "a": actions[k].clone()}
        (img, aux), r, d, info = ss.step(actions[k])
        rec.update(r=r, d=d, mask=info["mask"], period=ss.gate.periods.clone(), nav=env.nav_inputs[-1],
                   episode={k_: v.clone() for k_, v in info["episode"].items()}, r_env=info["r_env"],
                   d_fse=info["d_fse"])
        recs.append(rec)
    return recs


LENS = [[37, 350, 121], [350, 350, 350], [5, 7, 300], [100, 2, 1, 400], [349, 351], [60] * 20]


def test_uniform_actions_equal_temporal_sensing():
    n, K = 6, 900
    acts = torch.randint(0, 5, (K, n), generator=torch.Generator().manual_seed(3))
    env_t = FakeEnv(n, LENS)
    nav_t = []
    ts = TemporalSensing(env_t, lambda o: (nav_t.append(o["lidar"].clone()), torch.zeros(n, 2))[1], FPS, 0.25, 30, 15.0)
    env_s, ss = make(n, LENS, fc=0.25, budget=30)
    img_t, aux_t = ts.reset()
    img_s, aux_s = ss.reset()
    for k in range(K):
        for s in range(NS):                                           # x = [phi_s.., alpha_s.., beta_s..]
            assert torch.equal(aux_s[:, [s, NS + s, 2 * NS + s]], aux_t), (k, s)
        assert torch.equal(img_s[:, 0, 0, :], img_t[:, 0, 0, :1].expand(-1, W))      # same held scan in every column
        (img_t, aux_t), r_t, d_t, i_t = ts.step(acts[k])
        (img_s, aux_s), r_s, d_s, i_s = ss.step(acts[k][:, None].expand(-1, NS))
        assert torch.equal(r_s, r_t) and torch.equal(d_s, d_t), k     # bitwise: full acquisition costs exactly fc
        assert torch.equal(i_s["mask"], i_t["mask"][:, None].expand(-1, NS))
        assert torch.equal(env_s.nav_inputs[-1][:, 0, :], nav_t[-1][:, 0, 0, :1].expand(-1, W))
        E_t, E_s = i_t["episode"], i_s["episode"]
        for kt, ks in (("frames", "fse"), ("causal", "causal"), ("return", "return"), ("nav_return", "nav_return"),
                       ("budget_penalty_sum", "budget_penalty_sum"), ("frame_cost_sum", "frame_cost_sum"),
                       ("length", "length"), ("native_scans", "native_scans")):
            assert torch.equal(E_s[ks], E_t[kt]), (k, ks)
        for kt in ("fps_inforce_sum", "fps_applied_sum", "fps_selected_sum", "age_ticks_sum", "age_ticks_max"):
            assert torch.equal(E_s[kt], E_t[kt][:, None].expand(-1, NS)), (k, kt)


def literal_section(native, actions_s, start_now, reset_period=25):
    """Real-robot rule (real_eval_adaptive.py) for one section of one episode: per tick (accepted, period after)."""
    period, nxt, last, prev = reset_period, start_now + reset_period, start_now, start_now
    out = []
    for nat, a in zip(native, actions_s):
        new = nat != prev
        prev = nat
        fwd = new and nat >= nxt
        if fwd:
            last = nat
            while nxt <= nat:
                nxt += period
            if PERIODS[a] != period:
                period, nxt = PERIODS[a], last + PERIODS[a]
        out.append((fwd, period))
    return out


def episodes(recs, i):
    """(start, end) tick ranges of env i's episodes (last one possibly unfinished)."""
    out, start = [], 0
    for k, r in enumerate(recs):
        if bool(r["d"][i]) or k == len(recs) - 1:
            out.append((start, k))
            start = k + 1
    return out


def test_random_actions_literal_rule_columns_and_accounting():
    n, K, fc = 6, 900, 0.25
    acts = torch.randint(0, 5, (K, n, NS), generator=torch.Generator().manual_seed(11))
    env, ss = make(n, LENS, fc=fc)
    recs = run(env, ss, acts)
    w = [r / LAYOUT.total_rays for r in LAYOUT.rays]
    n_mixed = 0
    for i in range(n):
        for start, end in episodes(recs, i):
            seg = recs[start:end + 1]
            done = bool(recs[end]["d"][i])
            nat = [int(r["native_tick"][i]) for r in seg]
            acq = [1] * NS
            since = [0] * NS
            last = [nat[0]] * NS
            exp = [literal_section(nat, [int(r["a"][i, s]) for r in seg], nat[0]) for s in range(NS)]
            ret = 0.0
            for j, r in enumerate(seg):
                # observation before tick j: per-section ratios, column origins
                x = r["aux"][i]
                period_before = [25] * NS if j == 0 else [exp[s][j - 1][1] for s in range(NS)]
                for s, (c0, c1) in enumerate(LAYOUT.col_bounds):
                    assert abs(float(x[s]) - 100.0 / period_before[s] / 4.0) < 1e-6
                    assert abs(float(x[NS + s]) - min(since[s] / 25.0, 1.0)) < 1e-6
                    assert abs(float(x[2 * NS + s]) - acq[s] / 500.0) < 1e-7
                    assert bool((r["img"][i, 0, c0:c1] == last[s]).all())          # columns = section's last scan
                    assert bool((r["img"][i, 1, c0:c1] == r["ep"][i]).all())       # never another episode's scan
                fse = sum(w[s] * acq[s] for s in range(NS))
                assert abs(sum(w[s] * float(x[2 * NS + s]) for s in range(NS)) - fse / 500.0) < 1e-6
                acc = []
                for s in range(NS):
                    since[s] += 1
                    fwd, per = exp[s][j]
                    assert bool(r["mask"][i, s]) == fwd, (i, start, j, s)
                    if not (done and j == len(seg) - 1):
                        assert int(r["period"][i, s]) == per
                    if fwd:
                        acc.append(s)
                        since[s], acq[s], last[s] = 0, acq[s] + 1, nat[j]
                n_mixed += 0 < len(acc) < NS
                d_fse = sum(LAYOUT.rays[s] for s in acc) / LAYOUT.total_rays
                assert abs(float(r["d_fse"][i]) - d_fse) < 1e-7
                assert abs(float(r["r"][i]) - (float(r["r_env"][i]) - fc * d_fse)) < 1e-6
                ret += float(r["r"][i])
                # NAV05 input after gating: section columns = the section's latest accepted scan
                for s, (c0, c1) in enumerate(LAYOUT.col_bounds):
                    assert bool((r["nav"][i, 0, c0:c1] == last[s]).all())
            if done:
                ep = recs[end]["episode"]
                assert [int(v) for v in ep["acq"][i]] == acq
                assert abs(float(ep["fse"][i]) - sum(w[s] * acq[s] for s in range(NS))) < 1e-5
                assert abs(float(ep["fse_exact"][i]) - sum(LAYOUT.rays[s] * acq[s] for s in range(NS))
                           / LAYOUT.total_rays) < 1e-12
                assert int(ep["length"][i]) == len(seg)
                assert int(ep["decisions"][i]) == sum(acq) - NS
                assert abs(float(ep["return"][i]) - ret) < 1e-3
                assert abs(float(ep["frame_cost_sum"][i]) - fc * (float(ep["fse_exact"][i]) - 1)) < 1e-4
                if end + 1 < K:                                       # reset observation of the next episode
                    nx = recs[end + 1]
                    assert torch.allclose(nx["aux"][i], torch.tensor([1.0] * NS + [0.0] * NS + [1 / 500] * NS))
                    assert bool((nx["img"][i, 1] == nx["ep"][i]).all()) and bool((nx["img"][i, 0] == 0).all())
                    assert not bool(nx["mask"][i].any())
    assert n_mixed > 100                                              # partial acquisitions are exercised


def test_ignored_actions_do_not_matter():
    """Flipping every unapplied action component leaves images, ratios, rewards, masks and NAV05 inputs bitwise equal."""
    n, K = 6, 600
    acts = torch.randint(0, 5, (K, n, NS), generator=torch.Generator().manual_seed(5))
    env1, ss1 = make(n, LENS)
    r1 = run(env1, ss1, acts)
    mask = torch.stack([r["mask"] for r in r1]).bool()
    flipped = torch.where(mask, acts, (acts + 1 + torch.randint(0, 4, acts.shape,
                                                                generator=torch.Generator().manual_seed(6))) % 5)
    assert bool((flipped[~mask] != acts[~mask]).all())
    env2, ss2 = make(n, LENS)
    r2 = run(env2, ss2, flipped)
    for a, b in zip(r1, r2):
        for k in ("img", "aux", "r", "mask", "nav", "d"):
            assert torch.equal(a[k], b[k]), k


def test_terminal_tick_and_reset_attribution():
    """5-tick episode, all sections at 4 Hz: scans at 0.4 / 0.6 / 0.8 s accepted by every section, the 0.8 s one on
    the terminal tick (counted, charged). Right section switched to 0.2 Hz at 0.4 s: it then misses 0.6 and 0.8 s."""
    env, ss = make(1, [[5, 10 ** 6]], fc=0.5)
    acts = torch.full((8, 1, NS), 4)
    acts[2, 0, 2] = 0
    recs = run(env, ss, acts)
    assert [r["mask"][0].tolist() for r in recs[:5]] == [[0, 0, 0], [0, 0, 0], [1, 1, 1], [1, 1, 0], [1, 1, 0]]
    last = recs[4]
    w_lc = (LAYOUT.rays[0] + LAYOUT.rays[1]) / LAYOUT.total_rays
    assert bool(last["d"]) and abs(float(last["r"]) - (float(last["r_env"]) - 0.5 * w_lc)) < 1e-6
    assert last["episode"]["acq"][0].tolist() == [4, 4, 2]
    assert abs(float(last["episode"]["fse_exact"][0]) - (1 + 1 + 2 * w_lc)) < 1e-12
    nx = recs[5]                                                      # new episode: reset scan, not new, all 4 Hz
    assert not bool(nx["mask"].any()) and int(nx["ep"]) == 1
    assert torch.allclose(nx["aux"][0], torch.tensor([1.0] * NS + [0.0] * NS + [1 / 500] * NS))


def test_budget_penalty_once_in_fse():
    """Budget 10 FSE; only the left section (4 rays of 14) at 4 Hz, the others at 0.2 Hz: FSE crosses 10 once."""
    env, ss = make(1, [[300, 10 ** 6]], fc=0.0, budget=10, bp=15.0)
    acts = torch.tensor([4, 0, 0]).expand(400, 1, NS).clone()
    recs = run(env, ss, acts)
    pen = [k for k, r in enumerate(recs[:300]) if abs(float(r["r"] - r["r_env"]) + 15.0) < 1e-6]
    assert len(pen) == 1
    k = pen[0]
    fse_before = float(recs[k]["episode"]["fse_exact"][0]) - float(recs[k]["d_fse"][0])
    assert fse_before <= 10 < float(recs[k]["episode"]["fse_exact"][0])
    assert float(recs[299]["episode"]["budget_exceeded"]) == 1.0
    pen2 = [j for j, r in enumerate(recs[300:]) if abs(float(r["r"] - r["r_env"]) + 15.0) < 1e-6]
    assert pen2 == [k]                                                # once per episode, reset with the episode


@pytest.mark.parametrize("hz", [(4.0, 1.0, 0.2), (0.2, 2.0, 0.5), (1.0, 4.0, 2.0)])
def test_fixed_rates_equal_sts01_gate(hz):
    """Reset rates = the fixed rates and constant actions: lock-step with the STS01 evaluation's SectionScanGate
    (constant rates, set_rate never called; step on every instant's scan, reset where done): identical masks, held
    composite, deadlines, counters and rays at every tick, across episode resets."""
    n, K = 6, 900
    env, ss = make(n, LENS, reset_hz=hz)
    ref = SectionScanGate(n, LAYOUT, hz, env.physics_dt)
    acts = torch.tensor([FPS.index(h) for h in hz]).expand(K, n, NS).clone()
    _, aux = ss.reset()
    ref.reset(torch.ones(n, dtype=torch.bool), env.get_observations()["lidar"], env.scan_t)
    for k in range(K):
        assert torch.allclose(aux[:, :NS], torch.tensor(hz) / 4.0)
        _, ref_fwd = ref.step(env.get_observations()["lidar"], env.scan_t)
        (_, aux), _, d, info = ss.step(acts[k])
        assert torch.equal(info["mask"].bool(), ref_fwd), k
        ref.reset(d, env.get_observations()["lidar"], env.scan_t)
        for a in ("last_obs", "periods", "next_sample", "last_forward", "n_forward", "n_native", "n_any", "rays"):
            assert torch.equal(getattr(ss.gate, a), getattr(ref, a)), (k, a)


def test_aux_names_variable_major():
    assert aux_names(LAYOUT) == [f"{v}_{s}" for v in ("fps_ratio", "obs_age_ratio", "frame_ratio")
                                 for s in ("left", "center", "right")]
