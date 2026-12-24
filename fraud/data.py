"""The card payments of two days in September 2013, from the Machine Learning Group of ULB in Brussels."""

import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://www.openml.org/data/v1/download/1673544/creditcard.arff"
SHA256 = "fdaf12730dc1fc426f318b71349f24f5c5fd00aa1152940be7e7509ae3d89d2a"
FOLDER = Path(__file__).parent.parent / "data"
FEATURES = [f"V{n}" for n in range(1, 29)] + ["LogAmount"]


def read_arff(path: Path) -> pd.DataFrame:
    names, header = [], 0
    with open(path) as file:
        for line in file:
            header += 1
            if line.lower().startswith("@attribute"):
                names.append(line.split()[1])
            if line.lower().startswith("@data"):
                break
    return pd.read_csv(path, skiprows=header, names=names, header=None, quotechar="'")


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Remove copies, and keep the order of time."""
    payments = raw.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
    payments["Hour"] = payments.Time / 3600
    payments["LogAmount"] = np.log1p(payments.Amount)
    payments["Fraud"] = payments.Class.astype(bool)
    return payments.drop(columns=["Time", "Class"])


def load() -> pd.DataFrame:
    """The payments. The first call downloads 151 MB."""
    ready, raw = FOLDER / "payments.parquet", FOLDER / "creditcard.arff"
    if ready.exists():
        return pd.read_parquet(ready)
    FOLDER.mkdir(exist_ok=True)
    if not raw.exists():
        print("Downloading the payments (151 MB) ...", file=sys.stderr)
        part = raw.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.rename(raw)
    with open(raw, "rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            sys.exit(f"{raw} is not the expected file. Delete it and try again.")
    payments = prepare(read_arff(raw))
    payments.to_parquet(ready)
    return payments
