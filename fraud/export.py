"""Pack the scored payments of the second day for the web page: 7 bytes for each payment.

    python -m fraud.export       # reads results/scores.parquet, writes web/payments.bin and web/payments.json
"""

import json

import numpy as np
import pandas as pd

from fraud.decide import log_odds

MODEL = "logistic, weighted"


def main() -> None:
    scores = pd.read_parquet("results/scores.parquet")
    s = scores[scores.model == MODEL].reset_index(drop=True)
    raw, honest = log_odds(s.raw.to_numpy()), log_odds(s.probability.to_numpy())
    windows = []
    for start, w in s.groupby("window"):
        # Calibration is a straight line between log-odds, so two numbers for each window are enough.
        inside = (np.abs(honest[w.index]) < 15) & (np.abs(raw[w.index]) < 15)
        slope, shift = np.polyfit(raw[w.index][inside], honest[w.index][inside], 1)
        windows.append({"start": start, "count": len(w), "slope": slope, "shift": shift,
                        "threshold": float(log_odds(np.array([w.threshold.iloc[0]]))[0])})
    with open("web/payments.bin", "wb") as file:
        file.write(np.round(s.amount.to_numpy() * 100).astype("<u4").tobytes())
        file.write(np.round(raw * 1000).astype("<i2").tobytes())
        file.write(s.fraud.to_numpy().astype("u1").tobytes())
    with open("web/payments.json", "w") as file:
        json.dump({"count": len(s), "windows": windows}, file, indent=1)


if __name__ == "__main__":
    main()
