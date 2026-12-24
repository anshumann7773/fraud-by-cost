"""The most expensive bugs in this field make the result look better. These tests look for them."""

import numpy as np
import pandas as pd
import pytest

from fraud import score
from fraud.data import FEATURES, prepare, read_arff
from fraud.decide import Costs
from fraud.delay import heard_of
from fraud.mistakes import smote
from fraud.report import report, resample


@pytest.fixture
def payments():
    choose = np.random.default_rng(0)
    n = 6000
    x = choose.normal(size=(n, 28))
    fraud = choose.random(n) < 1 / (1 + np.exp(4 - 2 * x[:, 0]))
    raw = pd.DataFrame(x, columns=FEATURES[:28])
    raw.insert(0, "Time", np.sort(choose.uniform(0, 48 * 3600, n)))
    return prepare(raw.assign(Amount=choose.exponential(80, n), Class=fraud.astype(int)))


def test_scores_do_not_depend_on_the_future(payments):
    before = score.score_window("logistic", payments, 24, 30, Costs())
    changed = payments.copy()
    later = changed.Hour >= 30
    changed.loc[later, FEATURES] = 99.0
    changed.loc[later, "Fraud"] = ~changed.loc[later, "Fraud"]
    pd.testing.assert_frame_equal(before, score.score_window("logistic", changed, 24, 30, Costs()))


def test_the_answers_of_a_window_do_not_change_its_scores(payments):
    before = score.score_window("logistic", payments, 24, 30, Costs())
    changed = payments.copy()
    inside = (changed.Hour >= 24) & (changed.Hour < 30)
    changed.loc[inside, "Fraud"] = ~changed.loc[inside, "Fraud"]
    after = score.score_window("logistic", changed, 24, 30, Costs())
    pd.testing.assert_frame_equal(before.drop(columns="fraud"), after.drop(columns="fraud"))


def test_out_of_fold_never_scores_what_it_has_seen(payments):
    class Memory:
        def fit(self, x, y):
            self.seen = set(x.index)
            return self

        def predict_proba(self, x):
            assert not self.seen & set(x.index)
            return np.zeros((len(x), 2))
    score.out_of_fold(Memory, payments)


def test_the_report_adds_up(payments):
    windows = [score.score_window(name, payments, 24, 48.1, Costs()) for name in ("logistic", "logistic, weighted",
                                                                                  "boosted trees", "extra trees")]
    result = report(pd.concat(windows, ignore_index=True), Costs())
    second = payments[payments.Hour >= 24]
    assert result["payments"] == len(second) and result["frauds"] == second.Fraud.sum()
    for row in result["rules"]:
        assert row["low"] <= row["cost"] <= row["high"]
        assert row["frauds caught"] + row["good customers blocked"] == row["blocked"]


def test_resampling_keeps_the_mean():
    costs = np.zeros((1000, 1))
    costs[:50] = 10
    assert resample(costs).mean() == pytest.approx(500, rel=0.02)


def test_copies_are_removed_and_the_order_is_time():
    row = dict.fromkeys(FEATURES[:28], 0.0)
    raw = pd.DataFrame([{"Time": t, **row, "Amount": 1.0, "Class": 0} for t in (7200, 3600, 3600)])
    assert prepare(raw).Hour.tolist() == [1, 2]


def test_reading_arff(tmp_path):
    path = tmp_path / "small.arff"
    path.write_text("@relation x\n@attribute Time numeric\n@attribute Class {'0','1'}\n@data\n0,'0'\n5,'1'\n")
    assert read_arff(path).to_dict("list") == {"Time": [0, 5], "Class": [0, 1]}


def test_smote_stays_between_its_neighbours():
    x = np.random.default_rng(0).normal(size=(30, 3))
    made = smote(x, 500)
    assert made.shape == (500, 3) and (made >= x.min(0)).all() and (made <= x.max(0)).all()


def test_late_answers_are_not_used(payments):
    known = heard_of(payments, 30, 12)
    past = known[known.Hour < 30]
    assert past.Hour.max() < 18 and len(known[known.Hour >= 30]) == (payments.Hour >= 30).sum()
