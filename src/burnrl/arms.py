"""Formula-based resuscitation arms (protocol §3.6, Table 5).

A4/A5 (PPO) will plug into the same interface:
    initial_rate(pop, cfg) -> array
    next_rate(hour_idx, t_next, uo_seen, rate, pop, cfg) -> array
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cohort import Population
from .config import ArmConfig, SimConfig


def formula_rate(t: float, ml_kg_pct: float, pop: Population, cfg: SimConfig, arm: ArmConfig) -> np.ndarray:
    """Scheduled rate (mL/kg/h) for the hour starting at t hours after injury.

    Half the 24-h volume is due by hour 8 after injury, so with fluid starting at
    hour 1 it runs over 7 h; the second half runs over hours 8-24.
    """
    total = ml_kg_pct * pop.tbsa
    if t < arm.first_half_until:
        return total / 2.0 / (arm.first_half_until - cfg.t_start)
    if t < arm.day1_until:
        return total / 2.0 / (arm.day1_until - arm.first_half_until)
    return np.full(len(pop), arm.maintenance_rate)


@dataclass
class OpenLoop:
    """A1 (Parkland) or the Brooke open-loop reference used for stylized fact S3."""

    ml_kg_pct: float
    arm: ArmConfig = ArmConfig()

    def initial_rate(self, pop, cfg):
        return formula_rate(cfg.t_start, self.ml_kg_pct, pop, cfg, self.arm)

    def next_rate(self, h, t_next, uo_seen, rate, pop, cfg):
        return formula_rate(t_next, self.ml_kg_pct, pop, cfg, self.arm)


@dataclass
class Titrated:
    """A2 (Parkland) and A3 (Brooke): start at the formula rate, then +/-20 % per hour on UO (Table 5).

    Default (run 3): free titration from the starting rate, as burnsim.py and as the PPO arms, so A4 vs A2
    differs only in the titration policy. `follow_schedule=True` is the run 2 reading, kept as a
    sensitivity analysis: the schedule's step changes at hour 8 and 24 are also applied, as a ratio of the
    cap-clipped schedule, so a patient whose UO stays in band gets exactly the open-loop schedule:

        next = rate x titration factor x sched(t_next) / sched(t_next - 1)
    """

    ml_kg_pct: float
    arm: ArmConfig = ArmConfig()
    follow_schedule: bool = False

    def _sched(self, t, pop, cfg):
        return np.clip(formula_rate(t, self.ml_kg_pct, pop, cfg, self.arm), cfg.rate_min, cfg.rate_max)

    def initial_rate(self, pop, cfg):
        return formula_rate(cfg.t_start, self.ml_kg_pct, pop, cfg, self.arm)

    def next_rate(self, h, t_next, uo_seen, rate, pop, cfg):
        s = self.arm.titration_step
        factor = np.where(uo_seen < cfg.uo_lo, 1 + s, np.where(uo_seen > cfg.uo_hi, 1 - s, 1.0))
        if not self.follow_schedule:
            return rate * factor  # clipped by the caller
        step = self._sched(t_next, pop, cfg) / self._sched(t_next - 1.0, pop, cfg)
        return np.clip(rate * factor, cfg.rate_min, cfg.rate_max) * step


def standard_arms(arm: ArmConfig = ArmConfig()) -> dict:
    return {
        "A1": OpenLoop(arm.parkland_ml_kg_pct, arm),
        "A2": Titrated(arm.parkland_ml_kg_pct, arm),
        "A3": Titrated(arm.brooke_ml_kg_pct, arm),
    }


def schedule_titration_arms(arm: ArmConfig = ArmConfig()) -> dict:
    """Run 2 reading of A2/A3 (sensitivity analysis only)."""
    return {"A2": Titrated(arm.parkland_ml_kg_pct, arm, follow_schedule=True),
            "A3": Titrated(arm.brooke_ml_kg_pct, arm, follow_schedule=True)}


ARM_LABELS = {
    "A1": "Parkland open-loop",
    "A2": "Parkland + titration",
    "A3": "Modified Brooke + titration",
    "B_OL": "Brooke open-loop (S3 reference only)",
}
