"""Gymnasium environment for PPO training (protocol §3.7).

One episode = one virtual patient over the 48-h horizon. Fluid starts at the
first-8-h formula rate (Parkland in training, `RLConfig.train_starts`; a fixed
`start_ml_kg_pct` overrides it), that rate runs for the first hour,
and the agent then makes 47 hourly decisions, the same as the titrated arms in
`simulate`. The observation is built by `build_obs`, which the evaluation
adapter (`ppo_arm.PPOArm`) also uses, so training and evaluation see the same
state.

State (7, each clipped to 0-1):
  hours elapsed / 48, %TBSA / 100, inhalation (0/1), measured UO last hour,
  measured UO the hour before, current rate, cumulative volume (mL/kg/%TBSA).

The reward uses true UO; the agent only sees measured UO (model.measure: AR(1)
relative error, read to the nearest 5 mL), with a fresh error series each episode.
"""
from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from .arms import formula_rate
from .cohort import Population, sample_population
from .config import MASTER_SEED, OUTPUTS, SEED_RANGES, ArmConfig, PopulationConfig, RLConfig, SimConfig
from .model import BatchSim, ar1_eps, measure

CALIBRATED = OUTPUTS / "calibration" / "calibrated.json"


def load_calibrated(path: Path = CALIBRATED) -> tuple[SimConfig, PopulationConfig, ArmConfig]:
    """Only the fitted population values come from the file; the cohort structure (demographics,
    clipping, BSA) always comes from PopulationConfig, so a file written under an older cohort
    definition cannot change how patients are generated."""
    d = json.loads(Path(path).read_text())
    fitted = {k: d["population"][k] for k in ("k0_median", "k0_logsd", "theta")}
    return SimConfig(**d["sim"]), PopulationConfig(**fitted), ArmConfig(**d["arms"])


def build_obs(hours_done, tbsa, inh, uo_last, uo_prev, rate, cumvol_mlkg, cfg: SimConfig, rl: RLConfig) -> np.ndarray:
    """Normalised state, shape (n, 7), float32. All inputs are arrays of length n (or scalars)."""
    cols = [
        np.broadcast_to(np.asarray(hours_done, float) / cfg.n_hours, np.shape(tbsa)),
        np.asarray(tbsa) / 100.0,
        np.asarray(inh),
        np.asarray(uo_last) / rl.obs_uo_scale,
        np.asarray(uo_prev) / rl.obs_uo_scale,
        np.asarray(rate) / rl.obs_rate_scale,
        np.asarray(cumvol_mlkg) / np.asarray(tbsa) / rl.obs_cumvol_scale,
    ]
    return np.clip(np.stack(cols, axis=-1), 0.0, 1.0).astype(np.float32)


def apply_action(rate, action, cfg: SimConfig, rl: RLConfig):
    pct = np.asarray(rl.action_pcts)[np.asarray(action)]
    return np.clip(rate * (1.0 + pct), cfg.rate_min, cfg.rate_max)


def reward(uo_true, rate, action, cfg: SimConfig, rl: RLConfig):
    band = np.where(uo_true < cfg.uo_lo, rl.r_oliguria, np.where(uo_true > cfg.uo_hi, rl.r_over, rl.r_in_band))
    return band - rl.vol_lambda * rate / rl.vol_scale + rl.r_change * (np.asarray(action) != rl.noop_action)


def train_rng(seed: int) -> np.random.Generator:
    """Patient stream for one training seed: independent of every cohort range and of other seeds."""
    return np.random.default_rng(np.random.SeedSequence(MASTER_SEED, spawn_key=(SEED_RANGES["train"], seed)))


class BurnEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sim_cfg: SimConfig | None = None, pop_cfg: PopulationConfig | None = None,
                 arm_cfg: ArmConfig | None = None, rl: RLConfig = RLConfig(), *, seed: int = 0,
                 start_ml_kg_pct: float | None = None, patient: Population | None = None,
                 obs_sigma: float | None = None):
        if sim_cfg is None or pop_cfg is None or arm_cfg is None:
            s, p, a = load_calibrated()
            sim_cfg, pop_cfg, arm_cfg = sim_cfg or s, pop_cfg or p, arm_cfg or a
        self.cfg, self.pop_cfg, self.arm_cfg, self.rl = sim_cfg, pop_cfg, arm_cfg, rl
        names = {"parkland": arm_cfg.parkland_ml_kg_pct, "brooke": arm_cfg.brooke_ml_kg_pct}
        self.starts = [names[s] for s in rl.train_starts] if start_ml_kg_pct is None else [start_ml_kg_pct]
        self.start = self.starts[0]
        self.fixed_patient = patient  # for tests / replay; otherwise resampled each episode
        self.obs_sigma = sim_cfg.obs_sigma if obs_sigma is None else obs_sigma
        self._rng = train_rng(seed)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(7,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(len(rl.action_pcts))

    def _measure(self, uo):
        """Measured UO for the hour just simulated (sim.hour is already advanced)."""
        return measure(uo, self.eps[:, self.sim.hour - 1], self.sim.p.weight, self.cfg)

    def _obs(self):
        p = self.sim.p
        return build_obs(self.sim.hour, p.tbsa, p.inh, self.uo_last, self.uo_prev, self.rate,
                         self.cumvol, self.cfg, self.rl)[0]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = train_rng(seed)
        if len(self.starts) > 1:
            self.start = self.starts[int(self._rng.integers(len(self.starts)))]
        p = self.fixed_patient or sample_population(1, self._rng, self.pop_cfg)
        self.sim = BatchSim(p, self.cfg)
        self.eps = ar1_eps(1, self.cfg.n_hours, self._rng, self.obs_sigma, self.cfg.obs_phi)
        self.rate = np.clip(formula_rate(self.cfg.t_start, self.start, p, self.cfg, self.arm_cfg),
                            self.cfg.rate_min, self.cfg.rate_max)
        uo, _ = self.sim.step(self.rate)  # hour 1 at the formula rate, before the first decision
        self.cumvol = self.rate.copy()
        self.uo_last = self._measure(uo)
        self.uo_prev = self.uo_last.copy()
        return self._obs(), {"uo": float(uo[0]), "start_ml_kg_pct": self.start}

    def step(self, action):
        action = int(action)
        self.rate = apply_action(self.rate, action, self.cfg, self.rl)
        uo, _ = self.sim.step(self.rate)
        self.cumvol = self.cumvol + self.rate
        self.uo_prev, self.uo_last = self.uo_last, self._measure(uo)
        r = float(reward(uo, self.rate, action, self.cfg, self.rl)[0])
        return self._obs(), r, self.sim.done, False, {"uo": float(uo[0]), "rate": float(self.rate[0])}
