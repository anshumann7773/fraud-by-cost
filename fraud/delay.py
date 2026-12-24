"""A bank hears about a fraud when the customer complains. What does it cost if the answers come late?

    python -m fraud.delay        # writes results/delay.json
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fraud.data import load
from fraud.decide import Costs
from fraud.models import MODELS
from fraud.report import resample
from fraud.score import WINDOWS, score_window

DELAYS = [0, 6, 12, 18]        # hours
NAMES = ["logistic, weighted", "boosted trees"]


def heard_of(payments: pd.DataFrame, start: float, delay: float) -> pd.DataFrame:
    """The payments to score, and of the past only those whose answer has arrived."""
    return payments[(payments.Hour < start - delay) | (payments.Hour >= start)]


def late(name: str, delay: float) -> pd.DataFrame:
    """Score the second day, but learn only from payments that are at least `delay` hours old."""
    payments, parts = load(), []
    for start, end in zip(WINDOWS, WINDOWS[1:], strict=False):
        parts.append(score_window(name, heard_of(payments, start, delay), start, end, Costs()))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    assert set(NAMES) <= set(MODELS)
    jobs = [(name, delay) for name in NAMES for delay in DELAYS]
    with ProcessPoolExecutor(2) as pool:
        scores = list(pool.map(late, *zip(*jobs, strict=True)))
    fraud, amount = scores[0].fraud.to_numpy(), scores[0].amount.to_numpy()
    blocked = [(s.raw >= s.threshold).to_numpy() for s in scores]
    costs = np.column_stack([Costs().of(fraud, amount, b) for b in blocked])
    chance, rows = resample(costs), []
    for n, (name, delay) in enumerate(jobs):
        extra = chance[:, n] - chance[:, jobs.index((name, 0))]
        low, high = np.percentile(extra, [5, 95])
        rows.append({"model": name, "hours late": delay, "cost": round(costs[:, n].sum()),
                     "frauds caught": int((blocked[n] & fraud).sum()),
                     "good customers blocked": int((blocked[n] & ~fraud).sum()),
                     "extra low": round(low), "extra high": round(high)})
    with open("results/delay.json", "w") as file:
        json.dump(rows, file, indent=1)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
