import numpy as np
import pytest

from burnrl.arms import Titrated
from burnrl.cohort import Population, cohort
from burnrl.config import RLConfig
from burnrl.env import BurnEnv, load_calibrated, reward
from burnrl.model import simulate
from burnrl.ppo_arm import PPOArm

CFG, POPCFG, ARMCFG = load_calibrated()
RL = RLConfig()


class RulePolicy:
    """Stand-in for a trained model: +20 % if UO low, -20 % if high, else hold (reads the normalised obs)."""

    def predict(self, obs, deterministic=True):
        uo = np.atleast_2d(obs)[:, 3] * RL.obs_uo_scale
        return np.where(uo < 0.5, 4, np.where(uo > 1.0, 0, 2)), None


def test_check_env():
    from stable_baselines3.common.env_checker import check_env
    check_env(BurnEnv(seed=0), warn=True)


def test_episode_length_and_bounds():
    env = BurnEnv(seed=1)
    obs, _ = env.reset()
    n, done = 0, False
    while not done:
        obs, r, done, trunc, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        assert CFG.rate_min <= info["rate"] <= CFG.rate_max
        n += 1
    assert n == CFG.n_hours - 1  # 47 decisions after the first formula hour


def test_reward_rules():
    uo = np.array([0.3, 0.7, 1.5])
    rate = np.full(3, 10.0)  # penalty 0.1 x 10/10
    np.testing.assert_allclose(reward(uo, rate, np.array([2, 2, 2]), CFG, RL), [-1.1, 0.9, -0.6])
    np.testing.assert_allclose(reward(uo, rate, np.array([0, 4, 1]), CFG, RL), [-1.2, 0.8, -0.7])


def test_resampling_is_seeded():
    a, b = BurnEnv(seed=3), BurnEnv(seed=3)
    for _ in range(3):
        a.reset(), b.reset()
        assert a.sim.p.tbsa[0] == b.sim.p.tbsa[0] and a.sim.p.k0[0] == b.sim.p.k0[0]
    c = BurnEnv(seed=4)
    c.reset()
    assert c.sim.p.tbsa[0] != a.sim.p.tbsa[0]


@pytest.mark.parametrize("start", [4.0, 2.0])
def test_env_matches_simulate_with_adapter(start):
    """Same policy, no noise: the training env and simulate()+PPOArm give identical trajectories."""
    pop = Population.from_draws(cohort("validation", 6), POPCFG)
    arm = PPOArm(RulePolicy(), start, ARMCFG, RL)
    rec = simulate(pop, arm, CFG, obs_sigma=0.0)
    pol = RulePolicy()
    for i in range(len(pop)):
        p1 = Population(*(np.atleast_1d(getattr(pop, f)[i]) for f in
                          ("weight", "tbsa", "inh", "k0", "tau", "k_renal", "theta", "evap")), ids=[pop.ids[i]])
        env = BurnEnv(CFG, POPCFG, ARMCFG, RL, start_ml_kg_pct=start, patient=p1, obs_sigma=0.0)
        obs, info = env.reset()
        rates, uos = [float(env.rate[0])], [info["uo"]]
        done = False
        while not done:
            a, _ = pol.predict(obs)
            obs, r, done, _, info = env.step(int(a[0]))
            rates.append(info["rate"]), uos.append(info["uo"])
        np.testing.assert_allclose(rates, rec["rate"][i], rtol=1e-12)
        np.testing.assert_allclose(uos, rec["uo"][i], rtol=1e-12)


def test_rule_policy_equals_titration_arm():
    """The adapter with a +/-20 % rule reproduces A2 over all 48 h (sanity check on obs scaling)."""
    pop = Population.from_draws(cohort("validation", 20), POPCFG)
    a = simulate(pop, PPOArm(RulePolicy(), 4.0, ARMCFG, RL), CFG)
    b = simulate(pop, Titrated(4.0, ARMCFG), CFG)
    np.testing.assert_allclose(a["rate"], b["rate"], rtol=1e-12)


def test_training_starts_at_parkland_only():
    env = BurnEnv(seed=0)
    starts = [env.reset()[1]["start_ml_kg_pct"] for _ in range(50)]
    assert set(starts) == {env.arm_cfg.parkland_ml_kg_pct}
    fixed = BurnEnv(seed=0, start_ml_kg_pct=2.0)
    assert {fixed.reset()[1]["start_ml_kg_pct"] for _ in range(20)} == {2.0}
