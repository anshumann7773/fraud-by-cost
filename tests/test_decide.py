import numpy as np
import pytest

from fraud.decide import Calibration, Costs, best_threshold, by_amount

COSTS = Costs(block=10, fee=20)


def test_costs_of_the_four_cases():
    fraud = np.array([True, True, False, False])
    blocked = np.array([True, False, True, False])
    assert COSTS.of(fraud, np.full(4, 100.0), blocked).tolist() == [0, 120, 10, 0]


def test_large_payments_need_less_suspicion():
    probability = np.full(3, 0.05)
    assert by_amount(probability, np.array([5.0, 150.0, 500.0]), COSTS).tolist() == [False, False, True]


def test_by_amount_is_the_cheapest_decision_if_the_probabilities_are_true():
    choose = np.random.default_rng(0)
    p, amount = choose.beta(0.3, 3, 200_000), choose.exponential(100, 200_000)
    fraud = choose.random(len(p)) < p
    best = COSTS.of(fraud, amount, by_amount(p, amount, COSTS)).sum()
    for wrong in (p * 5, p / 5):
        assert best < COSTS.of(fraud, amount, by_amount(np.clip(wrong, 0, 1), amount, COSTS)).sum()
    assert best < COSTS.of(fraud, amount, p >= best_threshold(p, fraud, amount, COSTS)).sum()


@pytest.mark.parametrize("seed", range(20))
def test_best_threshold_against_trying_all(seed):
    choose = np.random.default_rng(seed)
    score = choose.integers(0, 8, 40) / 8             # many equal scores
    fraud, amount = choose.random(40) < score / 3, choose.exponential(50, 40)
    cheapest = min(COSTS.of(fraud, amount, score >= t).sum() for t in [*score, np.inf])
    chosen = best_threshold(score, fraud, amount, COSTS)
    assert COSTS.of(fraud, amount, score >= chosen).sum() == pytest.approx(cheapest)


def test_without_frauds_nothing_is_blocked():
    assert best_threshold(np.array([0.2, 0.9]), np.zeros(2, bool), np.ones(2), COSTS) == np.inf


def test_calibration_repairs_a_model_that_shouts():
    choose = np.random.default_rng(1)
    p = choose.beta(0.5, 10, 100_000)
    fraud = choose.random(len(p)) < p
    shouting = 50 * p / (50 * p + 1 - p)              # what class weights do to a probability
    assert shouting.sum() > 5 * fraud.sum()
    honest = Calibration().fit(shouting, fraud)(shouting)
    assert honest.sum() == pytest.approx(fraud.sum(), rel=0.01)
    assert np.abs(honest - p).max() < 0.05
