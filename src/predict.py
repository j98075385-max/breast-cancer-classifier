"""Predict from a CSV of features. Run:
    python -m src.predict path/to/input.csv
    python -m src.predict --sample      # use 5 rows from the dataset
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.data import load_data

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
LABELS = {0: "malignant", 1: "benign"}


def predict(df: pd.DataFrame) -> pd.DataFrame:
    bundle = joblib.load(MODEL_PATH)
    missing = set(bundle["features"]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    X = df[bundle["features"]]
    proba = bundle["model"].predict_proba(X)[:, 1]
    out = pd.DataFrame({
        "prediction": [LABELS[int(p >= 0.5)] for p in proba],
        "probability_benign": proba.round(4),
    }, index=df.index)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", help="CSV with the 30 feature columns")
    parser.add_argument("--sample", action="store_true", help="demo on 5 dataset rows")
    args = parser.parse_args()

    if args.sample:
        X, _ = load_data()
        df = X.sample(5, random_state=0)
    elif args.csv:
        df = pd.read_csv(args.csv)
    else:
        parser.error("provide a CSV path or --sample")
    print(predict(df).to_string())


if __name__ == "__main__":
    main()
