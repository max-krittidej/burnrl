import numpy as np
import pytest
from scipy.integrate import solve_ivp

from burnrl.arms import OpenLoop, Titrated, formula_rate, standard_arms
from burnrl.cohort import Population, cohort, draw_cohort, rng_for
from burnrl.config import ArmConfig, PopulationConfig, SimConfig
from burnrl.metrics import outcomes
from burnrl.model import BatchSim, ar1_eps, derivatives, measure, simulate, uo_target

CFG = SimConfig()


@pytest.fixture(scope="module")
def pop():
    return Population.from_draws(cohort("calibration", 40), PopulationConfig(k0_median=0.3, theta=0.93))


def test_rk4_matches_rk45(pop):
    """Fixed-step RK4 (dt 0.1 h) agrees with adaptive RK45 at tight tolerance."""
    rate = np.full(len(pop), 6.0)
    sim = BatchSim(pop, CFG)
    for _ in range(24):
        sim.step(rate)
    for i in range(0, len(pop), 7):
        p1 = Population(*(np.atleast_1d(getattr(pop, f)[i]) for f in
                          ("weight", "tbsa", "inh", "k0", "tau", "k_renal", "theta", "evap")), ids=[pop.ids[i]])
        f = lambda t, y: np.concatenate(derivatives(t, y[:1], y[1:2], y[2:3], rate[:1], p1, CFG))
        v10 = np.array([CFG.v1_init_frac * CFG.v1_0])
        y0 = [v10[0], CFG.v2_init, uo_target(v10, p1, CFG)[0]]
        ref = solve_ivp(f, (CFG.t_start, CFG.t_start + 24), y0, method="RK45", rtol=1e-9, atol=1e-9)
        assert sim.v1[i] == pytest.approx(ref.y[0, -1], abs=1e-3)
        assert sim.v2[i] == pytest.approx(ref.y[1, -1], abs=1e-3)


def test_mass_balance(pop):
    """Infused = urine + evaporative + insensible + change in V1 + V2 (mL/kg), to round-off (spec T5)."""
    for arm in standard_arms().values():
        rec = simulate(pop, arm, CFG)
        infused = rec["rate"].sum(axis=1)
        out = rec["uo"].sum(axis=1) + CFG.n_hours * (pop.evap + CFG.insensible)
        stored = rec["v1"][:, -1] + rec["v2"][:, -1] - CFG.v1_init_frac * CFG.v1_0 - CFG.v2_init
        np.testing.assert_allclose(infused, out + stored, atol=1e-8)
        assert np.abs(rec["mass_err"]).max() < 1e-8


def test_v2_never_negative(pop):
    """V2 >= 0 for the formula arms, and under starvation for as long as V1 > 0."""
    for arm in [*standard_arms().values(), OpenLoop(2.0)]:
        rec = simulate(pop, arm, CFG)
        assert rec["v2"].min() >= 0.0
    # Starved at the minimum rate, large burns drain V1 below 0 within hours (losses from V1 do not
    # fade; same in burnsim) and V2 follows. Known non-physical state, not fixed; only the V1 > 0 part is tested.
    sim = BatchSim(pop, CFG)
    alive = np.ones(len(pop), bool)
    for _ in range(CFG.n_hours):
        sim.step(np.zeros(len(pop)))
        alive &= sim.v1 > 0
        assert sim.v2[alive].min(initial=0.0) >= 0.0


def test_parkland_open_loop_gives_4ml_in_24h(pop):
    small = pop.tbsa <= 17.5  # first-8-h rate 4*TBSA/14 <= cap 10
    o = outcomes(simulate(pop, OpenLoop(4.0), CFG), pop, CFG)
    np.testing.assert_allclose(o["vol24"][small], 4.0, rtol=1e-12)
    assert (o["vol24"] <= 4.0 + 1e-9).all()  # the cap only ever removes volume


def test_brooke_open_loop_unclipped_gives_2ml_in_24h(pop):
    small = pop.tbsa <= 35  # first-8-h rate 2*TBSA/14 <= cap 10
    assert small.any()
    o = outcomes(simulate(pop, OpenLoop(2.0), CFG), pop, CFG)
    np.testing.assert_allclose(o["vol24"][small], 2.0, rtol=1e-12)


def test_formula_schedule():
    p = Population.from_draws(draw_cohort(3, rng_for("train")))
    arm = ArmConfig()
    np.testing.assert_allclose(formula_rate(1.0, 4, p, CFG, arm), 4 * p.tbsa / 2 / 7)
    np.testing.assert_allclose(formula_rate(8.0, 4, p, CFG, arm), 4 * p.tbsa / 2 / 16)
    np.testing.assert_allclose(formula_rate(30.0, 4, p, CFG, arm), 1.5)


def test_titration_rule(pop):
    arm = Titrated(4.0)
    n = len(pop)
    rate = np.full(n, 5.0)
    uo = np.resize([0.3, 0.7, 1.4], n)
    new = arm.next_rate(0, 2.0, uo, rate, pop, CFG)
    np.testing.assert_allclose(new, np.resize([6.0, 5.0, 4.0], n))  # within the first 8 h the schedule is flat


def test_titrated_arm_in_band_follows_open_loop_schedule(pop):
    """If UO is always in band, A2 delivers exactly A1 (Table 5: 'same schedule as A1')."""

    class InBand(Titrated):
        def next_rate(self, h, t_next, uo_seen, rate, pop, cfg):
            return super().next_rate(h, t_next, np.full(len(pop), 0.75), rate, pop, cfg)

    a = simulate(pop, InBand(4.0, follow_schedule=True), CFG)
    b = simulate(pop, OpenLoop(4.0), CFG)
    np.testing.assert_allclose(a["rate"], b["rate"], rtol=1e-12)


def test_free_titration_ignores_schedule(pop):
    """Default A2: in-band UO keeps the rate across the schedule's steps at hours 8 and 24."""
    rate, uo = np.full(len(pop), 5.0), np.full(len(pop), 0.75)
    for h, t in ((6, 8.0), (22, 24.0)):
        np.testing.assert_allclose(Titrated(4.0).next_rate(h, t, uo, rate, pop, CFG), rate)


def test_titration_carries_over_schedule_step(pop):
    """A titration factor applied before hour 8 carries over the scheduled drop."""
    arm = Titrated(2.0, follow_schedule=True)
    i = np.where(pop.tbsa < 35)[0][:1]  # unclipped schedule
    p1 = Population(*(np.atleast_1d(getattr(pop, f)[i[0]]) for f in
                      ("weight", "tbsa", "inh", "k0", "tau", "k_renal", "theta", "evap")), ids=[pop.ids[i[0]]])
    r7 = formula_rate(7.0, 2.0, p1, CFG, ArmConfig()) * 1.2  # titrated up once at some point
    new = arm.next_rate(6, 8.0, np.array([0.3]), r7, p1, CFG)
    np.testing.assert_allclose(new, r7 * 1.2 * (7 / 16))


def test_rate_clipped(pop):
    rec = simulate(pop, standard_arms()["A2"], CFG)
    assert rec["rate"].min() >= CFG.rate_min and rec["rate"].max() <= CFG.rate_max


def test_kidney_curve_shape():
    """Strictly increasing, no plateau, gradual limit K_renal*uo_soft; 0.2 -> 1.0 over ~10 % of V1 (spec P1)."""
    p1 = Population.from_draws(cohort("calibration", 1), PopulationConfig(theta=0.9))
    v = np.linspace(10, 200, 2000)
    uo = uo_target(v, p1.tile(len(v)), CFG)
    assert np.all(np.diff(uo) > 0)
    assert uo.max() < p1.k_renal[0] * CFG.uo_soft
    assert uo[v / CFG.v1_0 > 2.0].min() > 2.0  # overload is visible (spec T3)
    k = p1.k_renal[0]
    span = np.interp(1.0 * k, uo, v) - np.interp(0.2 * k, uo, v)
    assert 0.08 < span / CFG.v1_0 < 0.14


def test_renal_lag(pop):
    """After a step down in rate UO falls over the following hours, not within the same instant."""
    sim = BatchSim(pop, CFG)
    for _ in range(12):
        sim.step(np.full(len(pop), 6.0))
    ur0 = sim.ur.copy()
    sim.step(np.full(len(pop), 0.25))
    assert (sim.ur < ur0).mean() > 0.9


def test_measurement_model():
    rng = np.random.default_rng(0)
    e = ar1_eps(2000, 48, rng, 0.12, 0.5)
    assert e.std() == pytest.approx(0.12, rel=0.05)
    lag1 = np.corrcoef(e[:, :-1].ravel(), e[:, 1:].ravel())[0, 1]
    assert lag1 == pytest.approx(0.5, abs=0.05)
    w = np.array([60.0, 60.0, 80.0])
    obs = measure(np.array([0.7, 0.0, 1.0]), np.zeros(3), w, CFG)
    np.testing.assert_allclose(obs * w % CFG.obs_round_ml, 0.0, atol=1e-9)  # whole 5-mL readings
    np.testing.assert_allclose(obs, [40 / 60, 0.0, 80 / 80])


def test_seeds_reproducible_and_independent():
    a, b = cohort("calibration", 50), cohort("calibration", 50)
    np.testing.assert_array_equal(a.weight, b.weight)
    v = cohort("validation", 50)
    assert not np.allclose(a.weight, v.weight)


def test_test_cohort_locked():
    with pytest.raises(PermissionError):
        cohort("test", 500)


def test_cohort_ranges():
    d = cohort("calibration", 500)
    assert d.weight.min() >= 40 and d.weight.max() <= 110
    assert d.tbsa.min() >= 20 and d.tbsa.max() <= 70
    assert 0.12 < d.inh.mean() < 0.28


def test_noise_and_delay_only_affect_what_arm_sees(pop):
    rec = simulate(pop, standard_arms()["A1"], CFG, obs_sigma=0.2, rng=np.random.default_rng(1), obs_delay=1)
    clean = simulate(pop, standard_arms()["A1"], CFG)
    np.testing.assert_allclose(rec["uo"], clean["uo"])  # open-loop ignores observations
    assert not np.allclose(rec["uo_obs"], rec["uo"])


def test_kidney_matches_burnsim():
    """Our UO_target equals burnsim's _ur_target (per kg) for the same V1, theta and K_renal."""
    b = pytest.importorskip("burnsim")
    p1 = Population.from_draws(cohort("calibration", 5), PopulationConfig(theta=0.88))
    c = {"bw": p1.weight, "krenal": p1.k_renal}
    for frac in (0.6, 0.85, 0.9, 1.0, 1.5):
        V1 = frac * b.V10_PER_KG * p1.weight
        ref = b._ur_target(V1, {**c, "theta": 0.88, "V10": b.V10_PER_KG * p1.weight}) / p1.weight
        np.testing.assert_allclose(uo_target(V1 / p1.weight, p1, CFG), ref, rtol=1e-12)


def test_cohort_matches_burnsim():
    """Same seed range -> same patients as burnsim.py V5 sample_patients (reference_sim/burnsim.py)."""
    b = pytest.importorskip("burnsim")
    ref = b.make_cohort(200, 2, k0_med=0.19, k0_sd=0.25)
    d = cohort("calibration", 200)
    p = Population.from_draws(d, PopulationConfig(k0_median=0.19, k0_logsd=0.25))
    assert list(d.ids) == list(ref["id"])
    np.testing.assert_array_equal(d.male, ref["male"])
    np.testing.assert_array_equal(d.age, ref["age"])
    for mine, theirs in [(p.weight, "bw"), (p.tbsa, "tbsa"), (p.inh, "inh"), (p.k0, "k0"), (p.tau, "tau"), (p.k_renal, "krenal")]:
        np.testing.assert_allclose(mine, ref[theirs], rtol=0, atol=1e-12)
    np.testing.assert_allclose(p.evap, (25 + ref["tbsa"]) * b.bsa(ref["bw"], ref["male"]) / ref["bw"], rtol=1e-12)
