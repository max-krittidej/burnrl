"""Simple bedside rules derived from the locked PPO policies (exploratory, post hoc; 24 Nov 2026).

ProjectedUO ("3-hour projection rule"):
    P = UO + g * (UO - UO_prev)          g = 3: linear projection of UO three hours ahead
    P < 0.5  -> rate + 10 %;  P > 1.0 -> rate - 20 %;  otherwise hold
Level: the usual rule on the current UO only (A2/A3 when step = 0.20).
Same interface as arms.py. `start` is the starting formula in mL/kg/%TBSA.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .arms import formula_rate
from .config import ArmConfig


@dataclass
class ProjectedUO:
    start: float = 4.0
    g: float = 3.0
    up: float = 0.10
    down: float = 0.20
    arm: ArmConfig = ArmConfig()
    _prev: np.ndarray | None = field(default=None, repr=False)

    def initial_rate(self, pop, cfg):
        self._prev = None
        return formula_rate(cfg.t_start, self.start, pop, cfg, self.arm)

    def next_rate(self, h, t_next, uo_seen, rate, pop, cfg):
        prev = uo_seen if self._prev is None else self._prev
        p = uo_seen + self.g * (uo_seen - prev)
        self._prev = np.array(uo_seen, float)
        return rate * np.where(p < cfg.uo_lo, 1 + self.up, np.where(p > cfg.uo_hi, 1 - self.down, 1.0))


@dataclass
class Level:
    start: float = 4.0
    step: float = 0.20
    arm: ArmConfig = ArmConfig()

    def initial_rate(self, pop, cfg):
        return formula_rate(cfg.t_start, self.start, pop, cfg, self.arm)

    def next_rate(self, h, t_next, uo_seen, rate, pop, cfg):
        return rate * np.where(uo_seen < cfg.uo_lo, 1 + self.step, np.where(uo_seen > cfg.uo_hi, 1 - self.step, 1.0))
