"""2-compartment burn fluid model, vectorised over patients (run 3, "combined").

Protocol V5 §3.2 structure (leak, lymph, V1/V2) with the kidney, loss and
measurement equations of burnsim.py V5 (23 Nov 2026). All volumes are mL/kg and
all flows mL/kg/h:

    dV1/dt = U - k_leak(t)*V1 + k_lymph*V2 - UO - (1-g)*E - INS
    dV2/dt =     k_leak(t)*V1 - k_lymph*V2           - g*E
    dUO/dt = (UO_target(V1) - UO) / tau_renal
    k_leak(t)    = k0 * (TBSA/40) * (1 + 0.3*INH) * exp(-t/tau) + k_base
    u*(V1)       = slope * w * ln(1 + exp((V1/V1_0 - theta) / w))        softplus, no ceiling
    UO_target    = K_renal * u* / (1 + u*/uo_soft)                          gradual limit
    g            = evap_v2_max * V2+ / (V2+ + evap_v2_half)                 V2's share of E fades as V2 empties
    E            = (25 + TBSA) * BSA / BW,   INS = insensible loss

The changes from protocol V5 target these suspected artifacts (see config.DEVIATIONS; no
adversarial test has shown the result is harder to exploit). V1 and V2 can still go below 0
when a patient is starved at the minimum rate:
  - logistic kidney (width 0.025, ceiling 1.6): UO was a near step in V1, so the
    0.5-1.0 band spanned ~3% of V1 and overload above the ceiling was invisible.
  - no renal lag: one UO reading pinned V1 exactly.
  - 70 % of E from V2: V2 could go negative (non-physical) late on day 2.
  - iid Gaussian noise sd 0.05: averaging two readings removed most of it, and
    sub-mL precision leaked V1 near anuria.

t is hours since injury. The infusion rate U is held constant over each hour
(zero-order hold). Hourly UO is the exact RK4 integral of UO over the hour (what
a urimeter collects). The measured value the arms and the agent see is
    UO_obs = round(max(0, UO*(1+eps)) * BW / 5 mL) * 5 mL / BW,   eps ~ AR(1)(sigma, phi)
Outcomes and the reward use true UO.
"""
from __future__ import annotations

import numpy as np

from .cohort import Population
from .config import SimConfig


def k_leak(t: float, p: Population, cfg: SimConfig) -> np.ndarray:
    return p.k0 * (p.tbsa / cfg.tbsa_ref) * (1.0 + cfg.inh_factor * p.inh) * np.exp(-t / p.tau) + cfg.k_base


def uo_target(v1: np.ndarray, p: Population, cfg: SimConfig) -> np.ndarray:
    """Steady-state UO (mL/kg/h) for a given V1: softplus with a gradual limit K_renal*uo_soft."""
    x = (v1 / cfg.v1_0 - p.theta) / cfg.uo_width
    u = cfg.uo_slope * cfg.uo_width * np.logaddexp(0.0, x)
    return p.k_renal * u / (1.0 + u / cfg.uo_soft)


def evap_v2_share(v2: np.ndarray, cfg: SimConfig) -> np.ndarray:
    v2p = np.maximum(v2, 0.0)
    return cfg.evap_v2_max * v2p / (v2p + cfg.evap_v2_half)


def derivatives(t: float, v1, v2, ur, u, p: Population, cfg: SimConfig):
    """Returns dV1, dV2, dUO (mL/kg/h, mL/kg/h, mL/kg/h^2)."""
    leak = k_leak(t, p, cfg) * v1
    lymph = cfg.k_lymph * np.maximum(v2, 0.0)
    g = evap_v2_share(v2, cfg)
    d1 = u - leak + lymph - ur - (1.0 - g) * p.evap - cfg.insensible
    d2 = leak - lymph - g * p.evap
    dur = (uo_target(v1, p, cfg) - ur) / cfg.tau_renal
    return d1, d2, dur


def ar1_eps(n: int, T: int, rng: np.random.Generator, sigma: float, phi: float) -> np.ndarray:
    """Stationary AR(1) relative measurement error, shape (n, T), marginal SD sigma."""
    e = np.zeros((n, T))
    if sigma <= 0:
        return e
    e[:, 0] = rng.normal(0.0, sigma, n)
    innov = np.sqrt(1.0 - phi ** 2)
    for h in range(1, T):
        e[:, h] = phi * e[:, h - 1] + innov * rng.normal(0.0, sigma, n)
    return e


def measure(uo: np.ndarray, eps: np.ndarray, weight: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """True hourly UO (mL/kg/h) -> measured, read to the nearest cfg.obs_round_ml per hour."""
    ml = np.maximum(0.0, uo * (1.0 + eps)) * weight
    if cfg.obs_round_ml > 0:
        ml = np.round(ml / cfg.obs_round_ml) * cfg.obs_round_ml
    return ml / weight


class BatchSim:
    """Advances n patients one hour at a time. Used by the arms and by the RL env."""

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
        self.ur = uo_target(self.v1, self.p, self.cfg)  # kidney at steady state when fluid starts
        self.hour = 0
        self.infused = np.zeros(n)  # cumulative mL/kg, for the mass balance
        self.urine = np.zeros(n)
        self.lost = np.zeros(n)  # evaporative + insensible

    def mass_error(self) -> np.ndarray:
        """Infused - urine - losses - change in V1+V2 (mL/kg); zero up to round-off."""
        stored = self.v1 + self.v2 - self.cfg.v1_init_frac * self.cfg.v1_0 - self.cfg.v2_init
        return self.infused - self.urine - self.lost - stored

    def step(self, rate: np.ndarray):
        """Infuse `rate` (mL/kg/h) for one hour. Returns (uo_hour, v2_peak_in_hour)."""
        cfg, p, h = self.cfg, self.p, self.cfg.dt
        u = np.clip(rate, cfg.rate_min, cfg.rate_max)
        v1, v2, ur, t = self.v1, self.v2, self.ur, self.t
        q = np.zeros_like(v1)  # integral of UO over the hour
        v2_peak = v2.copy()
        for _ in range(self.n_sub):
            a1, a2, ar = derivatives(t, v1, v2, ur, u, p, cfg)
            b1, b2, br = derivatives(t + h / 2, v1 + h / 2 * a1, v2 + h / 2 * a2, ur + h / 2 * ar, u, p, cfg)
            c1, c2, cr = derivatives(t + h / 2, v1 + h / 2 * b1, v2 + h / 2 * b2, ur + h / 2 * br, u, p, cfg)
            d1, d2, dr = derivatives(t + h, v1 + h * c1, v2 + h * c2, ur + h * cr, u, p, cfg)
            # UO is a state, so its RK4 integral uses the stage values of ur
            q = q + h / 6 * (ur + 2 * (ur + h / 2 * ar) + 2 * (ur + h / 2 * br) + (ur + h * cr))
            v1 = v1 + h / 6 * (a1 + 2 * b1 + 2 * c1 + d1)
            v2 = v2 + h / 6 * (a2 + 2 * b2 + 2 * c2 + d2)
            ur = ur + h / 6 * (ar + 2 * br + 2 * cr + dr)
            t = t + h
            np.maximum(v2_peak, v2, out=v2_peak)
        self.v1, self.v2, self.ur, self.t = v1, v2, ur, self.cfg.t_start + self.hour + 1
        self.infused = self.infused + u
        self.urine = self.urine + q
        self.lost = self.lost + p.evap + cfg.insensible
        self.hour += 1
        return q, v2_peak

    @property
    def done(self) -> bool:
        return self.hour >= self.cfg.n_hours


def simulate(pop: Population, arm, cfg: SimConfig = SimConfig(), *, obs_sigma: float | None = None,
             rng: np.random.Generator | None = None, obs_delay: int = 0) -> dict:
    """Run one arm on every patient for cfg.n_hours. Returns hourly arrays of shape (n, T).

    The arm sees measured UO (`measure`, AR(1) error with marginal SD `obs_sigma`,
    default cfg.obs_sigma), delayed by `obs_delay` hours (robustness R2/R3).
    Outcomes always use true UO. Pass the same `rng` seed to every arm for common
    random numbers.
    """
    n, T = len(pop), cfg.n_hours
    sim = BatchSim(pop, cfg)
    rec = {k: np.empty((n, T)) for k in ("rate", "uo", "uo_obs", "v1", "v2", "v2_peak")}
    rng = rng or np.random.default_rng(0)
    eps = ar1_eps(n, T, rng, cfg.obs_sigma if obs_sigma is None else obs_sigma, cfg.obs_phi)
    rate = np.clip(arm.initial_rate(pop, cfg), cfg.rate_min, cfg.rate_max)
    for h in range(T):
        rec["rate"][:, h] = rate
        uo, v2pk = sim.step(rate)
        rec["uo"][:, h] = uo
        rec["uo_obs"][:, h] = measure(uo, eps[:, h], pop.weight, cfg)
        rec["v1"][:, h] = sim.v1
        rec["v2"][:, h] = sim.v2
        rec["v2_peak"][:, h] = v2pk
        if h + 1 < T:
            seen = rec["uo_obs"][:, max(h - obs_delay, 0)]
            rate = np.clip(arm.next_rate(h, sim.t, seen, rate, pop, cfg), cfg.rate_min, cfg.rate_max)
    rec["t_start"] = cfg.t_start + np.arange(T)  # hour h covers [t_start[h], t_start[h]+1)
    rec["mass_err"] = sim.mass_error()
    return rec
