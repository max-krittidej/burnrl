"""A4/A5: a trained policy behind the same interface as the formula arms, so it runs through `simulate`.

The adapter keeps its own history of what the arm has seen (measured, possibly
delayed UO) and of the rates given, and builds the state with `env.build_obs`,
so it matches what the agent saw in training. Actions are deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .arms import formula_rate
from .config import ArmConfig, RLConfig
from .env import apply_action, build_obs


@dataclass
class PPOArm:
    model: object  # anything with predict(obs, deterministic=True) -> (actions, _)
    start_ml_kg_pct: float  # 4.0 for A4 (as A2), 2.0 for A5 (as A3)
    arm: ArmConfig = ArmConfig()
    rl: RLConfig = RLConfig()
    _uo: list = field(default_factory=list, repr=False)
    _cum: np.ndarray | None = field(default=None, repr=False)
    actions: list = field(default_factory=list, repr=False)

    def initial_rate(self, pop, cfg):
        self._uo, self._cum, self.actions = [], np.zeros(len(pop)), []
        return formula_rate(cfg.t_start, self.start_ml_kg_pct, pop, cfg, self.arm)

    def next_rate(self, h, t_next, uo_seen, rate, pop, cfg):
        self._uo.append(np.asarray(uo_seen, float).copy())
        self._cum = self._cum + rate
        prev = self._uo[-2] if len(self._uo) > 1 else self._uo[-1]
        obs = build_obs(h + 1, pop.tbsa, pop.inh, self._uo[-1], prev, rate, self._cum, cfg, self.rl)
        action, _ = self.model.predict(obs, deterministic=True)
        action = np.asarray(action).reshape(-1)
        self.actions.append(action)
        return apply_action(rate, action, cfg, self.rl)
