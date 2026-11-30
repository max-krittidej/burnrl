import numpy as np
import pytest

from burnrl import cohort as C
from burnrl.evaluate import holm, hypotheses, paired


def test_holm_matches_hand_calculation():
    # m=4: sorted p 0.01,0.02,0.03,0.5 -> 0.04, 0.06, 0.06 (monotone), 0.5
    assert np.allclose(holm([0.03, 0.01, 0.5, 0.02]), [0.06, 0.04, 0.5, 0.06])


def test_paired_estimand_is_mean_of_seed_means():
    rng = np.random.default_rng(0)
    d = rng.normal(5, 3, (5, 200))
    r = paired(d, "ttr")
    assert r["mean_diff"] == pytest.approx(d.mean(axis=1).mean())
    assert r["ci_lo"] < r["mean_diff"] < r["ci_hi"]


def test_hypothesis_rules():
    n = 500
    h = hypotheses(np.full((5, n), 12.0), np.full((5, n), 0.2))
    assert h["H1_met"] and h["H2_met"] and h["both_met"]
    h = hypotheses(np.full((5, n), 8.0), np.full((5, n), 0.6))
    assert not h["H1_met"] and not h["H2_met"]


def test_test_cohort_stays_locked_without_flag():
    with pytest.raises(PermissionError):
        C.cohort("test", 10)
