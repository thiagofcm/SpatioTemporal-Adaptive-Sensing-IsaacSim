"""Spatiotemporal adaptive sensing around the unchanged Isaac Lab navigation env (STS02): frozen NAV05 + the STS01
per-section real-robot scan gate + sensing reward in full-scan equivalents, vectorized over the envs; the sensing
policy acts through `step(action)` with one rate index per section.

Independent implementation, written from the temporal wrapper as a template (AdaptiveSensing/training/temporal/
temporal_sensing.py, TMP02) with the per-section gate SectionScanGate (AdaptiveSensing/evaluation/spatiotemporal/
scan_gate.py, validated in STS01). Reference
spatiotemporal env: adaptive_sensor_policy (branch spatiotemporal) envs/turtlebot_var_scan_rate.py (per-sector
deadlines, `sector_action_mask`, beams-weighted frame cost).

Order of one control tick k at time t_k (sections s = left, center, right; the native scan rendered at t_k is in the
env observation returned by the previous env.step; it is gated at the START of tick k by the action selected at t_k):

    s_k = (held composite image BEFORE gating the t_k scan,
           x_k = [phi_L, phi_C, phi_R, alpha_L, alpha_C, alpha_R, beta_L, beta_C, beta_R])        (variable-major)
           phi_s = f_s / max(fps)  alpha_s = clip(c_s / 25, 0, 1)  beta_s = clip(n_s / budget, 0, 1)
           (c_s: control ticks since section s's last acquisition, n_s: its acquisitions incl. the reset scan;
            sum_s w_s beta_s = FSE / budget, w_s = rays_s / total rays)
    a_k = (a_L, a_C, a_R) ~ sensing policy(s_k)                       (outside; LSTM steps every tick)
    c_s += 1
    per section, the TMP02 rule: gate the t_k scan (new native scan and t_k >= next_sample_time[s]) -> m_{k,s}
        on m_{k,s}: section s's columns of the held image <- scan(t_k); deadline advanced by whole periods;
                    set_target_fps(fps[a_{k,s}]) (a changed rate re-anchors: next = t_k + 1 / fps); c_s = 0; n_s += 1
        otherwise a_{k,s} is discarded
    NAV05({"policy": current navigation features, "lidar": held composite})   (frozen, as STS01)
    env.step (20 physics steps; native 4 Hz scheduler unchanged)
    r_k = r_env - frame_cost * sum_s w_s m_{k,s} - budget_penalty * [first tick with FSE > budget];  mask_k = m_k (N, 3)
    done envs: episode closed with the counters above; gate.reset (reset scan accepted by every section, every rate =
               reset rate, c = 0, n = 1, not charged): the reset observation belongs to the next episode only

Terminal tick, reset attribution and the native timing are TMP02's. All three sections acquiring together cost exactly
frame_cost (integer rays: sum_s rays_s = total rays), so with identical actions in all sections the rewards, masks
(any_s), counters and NAV05 inputs equal the temporal wrapper's (tests/unit/test_spatiotemporal_sensing.py).
"""
from __future__ import annotations

import torch

from AdaptiveSensing.evaluation.spatiotemporal.scan_gate import SectionScanGate, period_ticks
from AdaptiveSensing.evaluation.spatiotemporal.sections import SectionLayout

AUX_VARIABLES = ("fps_ratio", "obs_age_ratio", "frame_ratio")       # x_k = [variable][section], variable-major
# per-episode accumulators: (N,) totals and (N, S) per-section values (valid where done)
EP_KEYS = ("return", "nav_return", "frame_cost_sum", "budget_penalty_sum", "length", "fse", "native_scans", "causal",
           "decisions", "budget_exceeded", "outcome", "time_out")
EP_SECTION_KEYS = ("acq", "applied", "fps_inforce_sum", "fps_selected_sum", "fps_applied_sum", "age_ticks_sum",
                   "age_ticks_max")


def aux_names(layout: SectionLayout) -> list[str]:
    return [f"{v}_{s}" for v in AUX_VARIABLES for s in layout.names]


class SpatiotemporalSensing:
    def __init__(self, env, nav_policy, layout: SectionLayout, fps_choices, frame_cost: float, budget: int,
                 budget_penalty: float, reset_hz=None):
        """env: RslRlVecEnvWrapper of the navigation env. reset_hz: rate of every section after every reset (default
        max(fps_choices)); one value or one per section (fixed-section validation: the fixed rates)."""
        self.env, self.u, self.nav, self.layout = env, env.unwrapped, nav_policy, layout
        u = self.u
        self.n, self.dev, self.S = u.num_envs, u.device, layout.n_sections
        self.fps_choices = [float(f) for f in fps_choices]
        self.max_fps, self.min_fps = max(self.fps_choices), min(self.fps_choices)
        self.frame_cost, self.budget, self.budget_penalty = float(frame_cost), int(budget), float(budget_penalty)
        self.control_hz = 1.0 / u.step_dt
        self.max_obs_interval = self.control_hz / self.min_fps           # reference: control_frequency / min(fps)
        rh = self.max_fps if reset_hz is None else reset_hz
        self.reset_hz = tuple([float(rh)] * self.S if isinstance(rh, (int, float)) else [float(h) for h in rh])
        self.periods = torch.tensor([period_ticks(f, u.physics_dt) for f in self.fps_choices], device=self.dev)
        self.fps_t = torch.tensor(self.fps_choices, device=self.dev)
        self.gate = SectionScanGate(self.n, layout, self.reset_hz, u.physics_dt, device=self.dev)
        self.section_rays = layout.rays_tensor(self.dev)                 # (S,) int64
        self.total_rays = layout.total_rays
        self.weights = (self.section_rays.double() / self.total_rays).float()   # w_s (sum = 1 in float64)
        self.steps_since = torch.zeros(self.n, self.S, dtype=torch.int64, device=self.dev)
        self.budget_applied = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        f32 = dict(dtype=torch.float32, device=self.dev)
        self.acc = {**{k: torch.zeros(self.n, **f32) for k in EP_KEYS},
                    **{k: torch.zeros(self.n, self.S, **f32) for k in EP_SECTION_KEYS}}
        self.acc["age_ticks_max"] = self.acc["age_ticks_max"].long()
        self.obs = None

    # ------------------------------------------------------------------------------------------------ observations
    def sensing_obs(self):
        """(image (N, 1, H, W), x (N, 3 S)) from the held composite BEFORE the scan of the current instant is gated."""
        g = self.gate
        fps_ratio = (g.hz_in_force() / self.max_fps).float()
        age_ratio = torch.clamp(self.steps_since.float() / self.max_obs_interval, 0.0, 1.0)
        frame_ratio = torch.clamp(g.n_forward.float() / self.budget, 0.0, 1.0)
        return g.last_obs, torch.cat([fps_ratio, age_ratio, frame_ratio], dim=1)

    def reset(self):
        self.obs = self.env.get_observations()
        allm = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        self.gate.reset(allm, self.obs["lidar"], self.u.scan_t)
        self.steps_since.zero_()
        self.budget_applied.zero_()
        for v in self.acc.values():
            v.zero_()
        return self.sensing_obs()

    # ------------------------------------------------------------------------------------------------ one tick
    def step(self, action: torch.Tensor):
        """One control tick: gate the scan of this instant with `action` (N, S), then navigate and step the env."""
        self.gate_step(action)
        return self.advance()

    def gate_step(self, action: torch.Tensor) -> torch.Tensor:
        """First half of a tick: each section's action selected at this instant gates the native scan of this instant
        for that section (accept / discard, set_target_fps on acceptance). Returns the accepted mask (N, S)."""
        g, u = self.gate, self.u
        a = action.long()
        self.steps_since += 1
        rays_before = g.rays.clone()
        new, fwd = g.step(self.obs["lidar"], u.scan_t)                    # the scan of this instant, every section
        g.set_rate(fwd, self.periods[a])                                  # effective only where accepted
        self.steps_since = torch.where(fwd, torch.zeros_like(self.steps_since), self.steps_since)
        first = (g.rays > self.budget * self.total_rays) & ~self.budget_applied     # FSE > budget (exact, in rays)
        self.budget_applied |= first
        self._tick = (a, new, fwd, first, g.rays - rays_before)
        return fwd

    def advance(self):
        """Second half of a tick: NAV05 on the held composite, env step, sensing reward, episode bookkeeping, resets."""
        g, u = self.gate, self.u
        a, new, fwd, first, d_rays = self._tick
        age = g.ticks(u.ep_time)[:, None] - g.last_forward                # (N, S) ages of what NAV05 receives
        nav_obs = self.obs.clone(recurse=False)
        nav_obs["lidar"] = g.last_obs
        with torch.no_grad():
            nav_act = self.nav(nav_obs)
        obs, r_env, dones, extras = self.env.step(nav_act)
        fwd_f, first_f = fwd.float(), first.float()
        d_fse = (d_rays.double() / self.total_rays).float()               # sum_s w_s m_s; exactly 1.0 for all three
        reward = r_env - self.frame_cost * d_fse - self.budget_penalty * first_f
        d = dones.bool()
        A = self.acc
        A["return"] += reward
        A["nav_return"] += r_env
        A["frame_cost_sum"] += self.frame_cost * d_fse
        A["budget_penalty_sum"] += self.budget_penalty * first_f
        A["length"] += 1
        A["causal"] += fwd.any(dim=1).float()
        A["decisions"] += fwd_f.sum(dim=1)
        A["applied"] += fwd_f
        A["fps_inforce_sum"] += g.hz_in_force().float()                  # reference mean_fps: rate in force per tick
        sel = self.fps_t[a]
        A["fps_selected_sum"] += sel
        A["fps_applied_sum"] += sel * fwd_f
        A["age_ticks_sum"] += age.float()
        A["age_ticks_max"] = torch.maximum(A["age_ticks_max"], age)
        A["acq"] = g.n_forward.float()
        A["fse"] = (g.rays.double() / self.total_rays).float()
        A["native_scans"] = g.n_native.float()
        A["budget_exceeded"] = self.budget_applied.float()
        A["outcome"] = extras["outcome"].float() if "outcome" in extras else torch.zeros_like(r_env)
        A["time_out"] = extras["time_outs"].float() if "time_outs" in extras else torch.zeros_like(r_env)
        episode = {k: v.clone() for k, v in A.items()}                    # valid where done
        episode["fse_exact"] = g.rays.double() / self.total_rays          # float64 (CSV / budget accounting)
        gate_end = {"last_forward": g.last_forward.clone(), "int_min": g.int_min.clone(), "int_max": g.int_max.clone(),
                    "n_any": g.n_any.clone()}
        info = {"mask": fwd_f, "new": new, "budget_first": first, "r_env": r_env, "d_fse": d_fse, "episode": episode,
                "fps_in_force": g.hz_in_force().float(), "age_ticks": age, "gate_end": gate_end,
                "nav_action": nav_act, "dones": dones, "extras": extras}
        # episode ends: the reset observation starts the next episode (FSE 1, reset rates, not charged)
        g.reset(d, obs["lidar"], u.scan_t)
        self.steps_since = torch.where(d[:, None], torch.zeros_like(self.steps_since), self.steps_since)
        self.budget_applied &= ~d
        for v in A.values():
            v.masked_fill_(d.view(-1, *([1] * (v.dim() - 1))), 0)
        self.obs = obs
        return self.sensing_obs(), reward, d, info
