"""2-compartment burn fluid model (protocol §3.2), vectorised over patients.

All volumes are mL/kg and all flows mL/kg/h:

    dV1/dt = U - k_leak(t)*V1 + k_lymph*V2 - UO(V1) - 0.3*E
    dV2/dt =     k_leak(t)*V1 - k_lymph*V2           - 0.7*E
    k_leak(t) = k0 * (TBSA/40) * (1 + 0.3*INH) * exp(-t/tau) + k_base
    UO(V1)    = K_renal * UO_max * expit((V1/V1_0 - theta) / width)
    E         = (25 + TBSA) * BSA / BW

t is hours since injury. The infusion rate U is held constant over each hour
(zero-order hold), and hourly UO is the exact RK4 integral of UO over that hour,
i.e. what a urimeter would collect.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from .cohort import Population
from .config import SimConfig


def k_leak(t: float, p: Population, cfg: SimConfig) -> np.ndarray:
    return p.k0 * (p.tbsa / cfg.tbsa_ref) * (1.0 + cfg.inh_factor * p.inh) * np.exp(-t / p.tau) + cfg.k_base


def uo_rate(v1: np.ndarray, p: Population, cfg: SimConfig) -> np.ndarray:
    return p.k_renal * cfg.uo_max * expit((v1 / cfg.v1_0 - p.theta) / cfg.uo_width)


def derivatives(t: float, v1, v2, u, p: Population, cfg: SimConfig):
    """Returns dV1, dV2, UO (all mL/kg/h)."""
    kl = k_leak(t, p, cfg)
    uo = uo_rate(v1, p, cfg)
    leak = kl * v1
    lymph = cfg.k_lymph * v2
    e1 = cfg.evap_frac_v1 * p.evap
    e2 = p.evap - e1
    return u - leak + lymph - uo - e1, leak - lymph - e2, uo


class BatchSim:
    """Advances n patients one hour at a time. Used by the arms and, later, the RL env."""

    def __init__(self, pop: Population, cfg: SimConfig = SimConfig()):
        self.p = pop
        self.cfg = cfg
        self.n_sub = int(round(1.0 / cfg.dt))
        if abs(self.n_sub * cfg.dt - 1.0) > 1e-9:
            raise ValueError("dt must divide 1 h")
        self.reset()

    def reset(self):
        n = len(self.p)
        self.t = self.cfg.t_start
        self.v1 = np.full(n, self.cfg.v1_init_frac * self.cfg.v1_0)
        self.v2 = np.full(n, self.cfg.v2_init)
        self.hour = 0

    def step(self, rate: np.ndarray):
        """Infuse `rate` (mL/kg/h) for one hour. Returns (uo_hour, v2_peak_in_hour)."""
        cfg, p, h = self.cfg, self.p, self.cfg.dt
        u = np.clip(rate, cfg.rate_min, cfg.rate_max)
        v1, v2, t = self.v1, self.v2, self.t
        q = np.zeros_like(v1)  # integral of UO over the hour
        v2_peak = v2.copy()
        for _ in range(self.n_sub):
            a1, a2, aq = derivatives(t, v1, v2, u, p, cfg)
            b1, b2, bq = derivatives(t + h / 2, v1 + h / 2 * a1, v2 + h / 2 * a2, u, p, cfg)
            c1, c2, cq = derivatives(t + h / 2, v1 + h / 2 * b1, v2 + h / 2 * b2, u, p, cfg)
            d1, d2, dq = derivatives(t + h, v1 + h * c1, v2 + h * c2, u, p, cfg)
            v1 = v1 + h / 6 * (a1 + 2 * b1 + 2 * c1 + d1)
            v2 = v2 + h / 6 * (a2 + 2 * b2 + 2 * c2 + d2)
            q = q + h / 6 * (aq + 2 * bq + 2 * cq + dq)
            t = t + h
            np.maximum(v2_peak, v2, out=v2_peak)
        self.v1, self.v2, self.t = v1, v2, self.cfg.t_start + self.hour + 1
        self.hour += 1
        return q, v2_peak

    @property
    def done(self) -> bool:
        return self.hour >= self.cfg.n_hours


def simulate(pop: Population, arm, cfg: SimConfig = SimConfig(), *, uo_noise_sd: float = 0.0,
             rng: np.random.Generator | None = None, obs_delay: int = 0) -> dict:
    """Run one arm on every patient for cfg.n_hours. Returns hourly arrays of shape (n, T).

    The arm sees measured UO (true UO + Gaussian noise, floored at 0), delayed by
    `obs_delay` hours (robustness R2/R3). Outcomes always use true UO.
    """
    n, T = len(pop), cfg.n_hours
    sim = BatchSim(pop, cfg)
    rec = {k: np.empty((n, T)) for k in ("rate", "uo", "uo_obs", "v1", "v2", "v2_peak")}
    rng = rng or np.random.default_rng(0)
    rate = np.clip(arm.initial_rate(pop, cfg), cfg.rate_min, cfg.rate_max)
    for h in range(T):
        rec["rate"][:, h] = rate
        uo, v2pk = sim.step(rate)
        rec["uo"][:, h] = uo
        noise = rng.normal(0.0, uo_noise_sd, n) if uo_noise_sd > 0 else 0.0
        rec["uo_obs"][:, h] = np.maximum(uo + noise, 0.0)
        rec["v1"][:, h] = sim.v1
        rec["v2"][:, h] = sim.v2
        rec["v2_peak"][:, h] = v2pk
        if h + 1 < T:
            seen = rec["uo_obs"][:, max(h - obs_delay, 0)]
            rate = np.clip(arm.next_rate(h, sim.t, seen, rate, pop, cfg), cfg.rate_min, cfg.rate_max)
    rec["t_start"] = cfg.t_start + np.arange(T)  # hour h covers [t_start[h], t_start[h]+1)
    return rec
