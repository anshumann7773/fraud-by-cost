"""Score every payment of the second day, with models that only know the past.

    python -m fraud.score        # writes results/scores.parquet

The second day is cut into four windows of six hours. For each window, a model learns from everything before it. To
learn what its scores mean, it needs payments that it has not seen, so the past is cut into blocks of time, and each
block is scored by a model that was trained without it.
"""

import time

import numpy as np
import pandas as pd

from fraud.data import FEATURES, load
from fraud.decide import Calibration, Costs, best_threshold
from fraud.models import MODELS

WINDOWS = [24, 30, 36, 42, 48.1]
BLOCKS = 4


def out_of_fold(make, past: pd.DataFrame) -> np.ndarray:
    block = np.arange(len(past)) * BLOCKS // len(past)
    scores = np.empty(len(past))
    for n in range(BLOCKS):
        rest = past[block != n]
        scores[block == n] = make().fit(rest[FEATURES], rest.Fraud).predict_proba(past[block == n][FEATURES])[:, 1]
    return scores


def score_window(name: str, payments: pd.DataFrame, start: float, end: float, costs: Costs) -> pd.DataFrame:
    make, past = MODELS[name], payments[payments.Hour < start]
    window = payments[(payments.Hour >= start) & (payments.Hour < end)]
    known = out_of_fold(make, past)
    raw = make().fit(past[FEATURES], past.Fraud).predict_proba(window[FEATURES])[:, 1]
    return pd.DataFrame({
        "payment": window.index, "model": name, "window": start, "fraud": window.Fraud, "amount": window.Amount,
        "raw": raw, "probability": Calibration().fit(known, past.Fraud)(raw),
        "threshold": best_threshold(known, past.Fraud.to_numpy(), past.Amount.to_numpy(), costs)})


def main() -> None:
    payments, parts = load(), []
    for name in MODELS:
        begin = time.time()
        parts += [score_window(name, payments, *window, Costs()) for window in zip(WINDOWS, WINDOWS[1:], strict=False)]
        print(f"{name:20} {time.time() - begin:5.0f} s", flush=True)
    pd.concat(parts, ignore_index=True).to_parquet("results/scores.parquet")


if __name__ == "__main__":
    main()
