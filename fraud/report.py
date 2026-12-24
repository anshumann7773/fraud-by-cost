"""Compare the ways to decide, in euros.

    python -m fraud.report       # reads results/scores.parquet, writes results/costs.json
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud.decide import Costs, by_amount
from fraud.models import MODELS


def decisions(s: pd.DataFrame, costs: Costs) -> dict[str, np.ndarray]:
    amount = s.amount.to_numpy()
    return {
        "score above 0.5": (s.raw >= 0.5).to_numpy(),
        "best threshold": (s.raw >= s.threshold).to_numpy(),
        "by amount, raw score": by_amount(s.raw.to_numpy(), amount, costs),
        "by amount, calibrated": by_amount(s.probability.to_numpy(), amount, costs),
    }


def resample(costs: np.ndarray, times: int = 2000, seed: int = 0) -> np.ndarray:
    """Total costs if chance had given us slightly different payments. Each column of `costs` is one way to decide."""
    some = costs[(costs != 0).any(axis=1)]
    return np.random.default_rng(seed).poisson(1, (times, len(some))) @ some


def summary(fraud, amount, blocked, cost, chance) -> dict:
    low, high = np.percentile(chance, [5, 95])
    caught = int((blocked & fraud).sum())
    return {"cost": round(cost.sum()), "low": round(low), "high": round(high), "blocked": int(blocked.sum()),
            "frauds caught": caught, "good customers blocked": int(blocked.sum()) - caught,
            "money saved": round(float(amount[blocked & fraud].sum()) / float(amount[fraud].sum()), 3)}


def report(scores: pd.DataFrame, costs: Costs) -> dict:
    first = scores[scores.model == next(iter(MODELS))]
    fraud, amount = first.fraud.to_numpy(), first.amount.to_numpy()
    nothing = costs.of(fraud, amount, np.zeros(len(first), bool))
    names, blocked, columns = [], [], []
    quality = {}
    for model, s in scores.groupby("model", sort=False):
        assert (s.payment.to_numpy() == first.payment.to_numpy()).all()
        quality[model] = {"average precision": round(average_precision_score(s.fraud, s.raw), 3),
                          "roc auc": round(roc_auc_score(s.fraud, s.raw), 3),
                          "accuracy": round(float(((s.raw >= 0.5) == s.fraud).mean()), 5),
                          "frauds expected, raw": round(s.raw.sum()),
                          "frauds expected, calibrated": round(s.probability.sum())}
        for rule, b in decisions(s, costs).items():
            names.append((model, rule))
            blocked.append(b)
            columns.append(costs.of(fraud, amount, b))
    chance = resample(np.column_stack([nothing, *columns]))
    rows = [{"model": m, "rule": r, **summary(fraud, amount, b, c, chance[:, n + 1])}
            for n, ((m, r), b, c) in enumerate(zip(names, blocked, columns, strict=True))]
    difference = {}
    for model in MODELS:
        one, other = (chance[:, names.index((model, r)) + 1] for r in ("by amount, calibrated", "best threshold"))
        low, middle, high = np.percentile(one - other, [5, 50, 95])
        difference[model] = {"low": round(low), "middle": round(middle), "high": round(high),
                             "cheaper in": round(float((one < other).mean()), 3)}
    return {"payments": len(first), "frauds": int(fraud.sum()), "stolen": round(float(amount[fraud].sum())),
            "costs": {"block": costs.block, "fee": costs.fee}, "nothing": round(nothing.sum()),
            "accuracy of doing nothing": round(float(1 - fraud.mean()), 5),
            "quality": quality, "rules": rows, "by amount against best threshold": difference}


def main() -> None:
    result = report(pd.read_parquet("results/scores.parquet"), Costs())
    with open("results/costs.json", "w") as file:
        json.dump(result, file, indent=1)
    print(f"{result['payments']:,} payments, {result['frauds']} frauds. Doing nothing costs {result['nothing']:,} euros"
          f" and is right in {result['accuracy of doing nothing']:.2%} of all cases.\n")
    print(pd.DataFrame(result["quality"]).T.to_string(), "\n")
    print(pd.DataFrame(result["rules"]).to_string(index=False), "\n")
    print(pd.DataFrame(result["by amount against best threshold"]).T.to_string())


if __name__ == "__main__":
    main()
