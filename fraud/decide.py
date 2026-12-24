"""From a probability to a decision. This is the heart of the project, and it is short."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class Costs:
    """What a mistake costs, in euros. These are assumptions: change them to your own."""

    block: float = 10         # a good customer is stopped: a call, some anger, perhaps a lost sale
    fee: float = 20           # a missed fraud costs its amount, and this for handling the complaint

    def of(self, fraud: np.ndarray, amount: np.ndarray, blocked: np.ndarray) -> np.ndarray:
        """The cost of each payment. Right decisions are free."""
        return np.where(fraud, np.where(blocked, 0, amount + self.fee), np.where(blocked, self.block, 0))


def by_amount(probability: np.ndarray, amount: np.ndarray, costs: Costs) -> np.ndarray:
    """Block if letting it through is expected to cost more than blocking. Needs honest probabilities."""
    return probability * (amount + costs.fee) > (1 - probability) * costs.block


def best_threshold(score: np.ndarray, fraud: np.ndarray, amount: np.ndarray, costs: Costs) -> float:
    """The one threshold for all payments that would have cost the least."""
    order = np.argsort(-score, kind="stable")
    saved = np.where(fraud, amount + costs.fee, -costs.block)[order].cumsum()
    # Equal scores can't be separated, so only look at the last one of each.
    last = np.append(np.diff(score[order]) != 0, True)
    saved = np.where(last, saved, -np.inf)
    best = saved.argmax()
    return float(score[order][best]) if saved[best] > 0 else np.inf


def log_odds(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


class Calibration:
    """Learns what a score really means: of 100 payments with a probability of 0.3, about 30 should be frauds."""

    def fit(self, score: np.ndarray, fraud: np.ndarray) -> "Calibration":
        self.line = LogisticRegression(alpha=1e-6).fit(log_odds(score)[:, None], fraud)
        return self

    def __call__(self, score: np.ndarray) -> np.ndarray:
        return self.line.predict_proba(log_odds(score)[:, None])[:, 1]
