"""How good does the same model look if it is tested the wrong way?

    python -m fraud.mistakes     # writes results/mistakes.json
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from fraud.data import FEATURES, load
from fraud.models import MODELS


def smote(x: np.ndarray, count: int, seed: int = 0) -> np.ndarray:
    """Invent frauds: each lies somewhere between a real one and one of its five nearest neighbours (Chawla 2002)."""
    choose = np.random.default_rng(seed)
    neighbours = NearestNeighbors(n_neighbors=6).fit(x).kneighbors(x, return_distance=False)[:, 1:]
    one = choose.integers(len(x), size=count)
    other = neighbours[one, choose.integers(5, size=count)]
    return x[one] + choose.random((count, 1)) * (x[other] - x[one])


def balance(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    extra = smote(x[y], int((~y).sum() - y.sum()))
    return np.vstack([x, extra]), np.append(y, np.ones(len(extra), bool))


def main() -> None:
    payments = load()
    x, y = payments[FEATURES].to_numpy(), payments.Fraud.to_numpy()
    past = (payments.Hour < 36).to_numpy()
    share = float((~past).mean())

    def test(train, against) -> dict:
        model = MODELS["boosted trees"]().fit(*train)
        score = model.predict_proba(against[0])[:, 1]
        return {"average precision": round(average_precision_score(against[1], score), 3),
                "frauds in the test": f"{against[1].mean():.2%}"}

    def shuffled(x, y):
        a, b, ya, yb = train_test_split(x, y, test_size=share, stratify=y, random_state=0)
        return (a, ya), (b, yb)

    later = (x[~past], y[~past])
    rows = {
        "learn from the past, test on the future": test((x[past], y[past]), later),
        "shuffle first, then split": test(*shuffled(x, y)),
        "invent frauds, shuffle, then split": test(*shuffled(*balance(x, y))),
        "invent frauds in the past only, test on the future": test(balance(x[past], y[past]), later),
    }
    with open("results/mistakes.json", "w") as file:
        json.dump(rows, file, indent=1)
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
