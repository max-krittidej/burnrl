"""Virtual patients (protocol §3.5).

A cohort is sampled in two layers:
  1. `draw_cohort` draws the raw random numbers once (weights, TBSA, standard-
     normal z for k_leak,0, ...), from a seed range.
  2. `Population.from_draws` turns them into model parameters for a given
     PopulationConfig.
Keeping the raw draws fixed means every grid point in calibration sees the same
patients (common random numbers), so the loss surface is smooth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MASTER_SEED, SEED_RANGES, PopulationConfig


def rng_for(range_name: str, master_seed: int = MASTER_SEED) -> np.random.Generator:
    if range_name not in SEED_RANGES:
        raise KeyError(f"unknown seed range {range_name!r}")
    return np.random.default_rng(np.random.SeedSequence(master_seed, spawn_key=(SEED_RANGES[range_name],)))


@dataclass
class Draws:
    """Raw random numbers for n patients. Independent of calibrated values.

    The draws, their order and the truncation-by-rejection reproduce
    burnsim.py V5 `sample_patients` exactly, so the same seed range gives the
    same patients in both codes (checked in tests/test_model.py).
    """

    male: np.ndarray
    age: np.ndarray
    weight: np.ndarray
    tbsa: np.ndarray
    inh: np.ndarray
    z_k0: np.ndarray  # raw standard normal; clipped in Population.from_draws
    u_tau: np.ndarray
    z_krenal: np.ndarray  # raw standard normal; k_renal clipped in Population.from_draws
    ids: list[str]

    def __len__(self) -> int:
        return len(self.weight)

    def subset(self, idx) -> "Draws":
        idx = np.asarray(idx)
        return Draws(self.male[idx], self.age[idx], self.weight[idx], self.tbsa[idx], self.inh[idx],
                     self.z_k0[idx], self.u_tau[idx], self.z_krenal[idx], [self.ids[i] for i in idx])


def _trunc_normal(rng: np.random.Generator, mu, sd, lo: float, hi: float, n: int) -> np.ndarray:
    """Normal truncated to [lo, hi] by redrawing out-of-range values (as burnsim.py)."""
    mu = np.broadcast_to(mu, (n,)).astype(float)
    sd = np.broadcast_to(sd, (n,)).astype(float)
    x = rng.normal(mu, sd)
    bad = (x < lo) | (x > hi)
    while bad.any():
        x[bad] = rng.normal(mu[bad], sd[bad])
        bad = (x < lo) | (x > hi)
    return x


def draw_cohort(n: int, rng: np.random.Generator, pop: PopulationConfig = PopulationConfig(),
                prefix: str = "P") -> Draws:
    male = (rng.random(n) < pop.p_male).astype(int)
    age = _trunc_normal(rng, pop.age_mean, pop.age_sd, pop.age_lo, pop.age_hi, n)
    weight = _trunc_normal(rng, np.where(male == 1, pop.weight_male[0], pop.weight_female[0]),
                           np.where(male == 1, pop.weight_male[1], pop.weight_female[1]),
                           pop.weight_lo, pop.weight_hi, n)
    tbsa = rng.uniform(pop.tbsa_lo, pop.tbsa_hi, n)
    inh = (rng.random(n) < pop.p_inhalation).astype(float)
    z_k0 = rng.standard_normal(n)
    u_tau = rng.random(n)  # same stream value as rng.uniform(tau_lo, tau_hi)
    z_krenal = rng.standard_normal(n)  # same stream value as rng.normal(mean, sd)
    ids = [f"{prefix}-{i + 1:03d}" for i in range(n)]
    return Draws(male, age, weight, tbsa, inh, z_k0, u_tau, z_krenal, ids)


def cohort(range_name: str, n: int, *, allow_test: bool = False) -> Draws:
    """Draw the fixed cohort for a seed range. The test cohort is locked."""
    if range_name == "test" and not allow_test:
        raise PermissionError("The test cohort is locked until the policy is final (protocol §3.5). "
                              "Pass allow_test=True only for the single final evaluation.")
    prefix = {"calibration": "CAL", "test": "TEST", "validation": "VAL",
              "face_validation": "FV", "train": "TR"}[range_name]
    return draw_cohort(n, rng_for(range_name), prefix=prefix)


def bsa_dubois(weight_kg: np.ndarray, male: np.ndarray, pop: PopulationConfig = PopulationConfig()) -> np.ndarray:
    """DuBois BSA (m^2) with a fixed sex-specific height (assumption, as burnsim.py V5)."""
    h = np.where(np.asarray(male) == 1, pop.height_male_cm, pop.height_female_cm)
    return 0.007184 * np.power(weight_kg, 0.425) * np.power(h, 0.725)


@dataclass
class Population:
    """Per-patient model parameters as arrays of length n."""

    weight: np.ndarray
    tbsa: np.ndarray
    inh: np.ndarray
    k0: np.ndarray
    tau: np.ndarray
    k_renal: np.ndarray
    theta: np.ndarray
    evap: np.ndarray  # mL/kg/h
    ids: list[str]

    def __len__(self) -> int:
        return len(self.weight)

    @classmethod
    def from_draws(cls, d: Draws, pop: PopulationConfig = PopulationConfig()) -> "Population":
        n = len(d)
        k0 = pop.k0_median * np.exp(pop.k0_logsd * np.clip(d.z_k0, -pop.z_k0_clip, pop.z_k0_clip))
        tau = pop.tau_lo + (pop.tau_hi - pop.tau_lo) * d.u_tau
        k_renal = np.clip(pop.k_renal_mean + pop.k_renal_sd * d.z_krenal, pop.k_renal_lo, pop.k_renal_hi)
        evap = (25.0 + d.tbsa) * bsa_dubois(d.weight, d.male, pop) / d.weight
        return cls(d.weight, d.tbsa, d.inh, k0, tau, k_renal, np.full(n, pop.theta), evap, list(d.ids))

    def tile(self, reps: int) -> "Population":
        """Repeat the cohort `reps` times (used to batch grid points)."""
        f = lambda x: np.tile(x, reps)
        return Population(f(self.weight), f(self.tbsa), f(self.inh), f(self.k0), f(self.tau),
                          f(self.k_renal), f(self.theta), f(self.evap), self.ids * reps)

    def scaled(self, **factors: float) -> "Population":
        """Copy with parameters multiplied, e.g. scaled(k0=1.3) for robustness R1."""
        kw = {k: getattr(self, k) for k in ("weight", "tbsa", "inh", "k0", "tau", "k_renal", "theta", "evap")}
        for k, f in factors.items():
            kw[k] = kw[k] * f
        return Population(**kw, ids=list(self.ids))


def sample_population(n: int, rng: np.random.Generator, pop: PopulationConfig = PopulationConfig()) -> Population:
    """Fresh patients (training-time domain randomisation)."""
    return Population.from_draws(draw_cohort(n, rng, pop), pop)

