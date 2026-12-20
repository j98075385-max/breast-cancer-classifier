import pandas as pd

from src.data import load_data, split_data
from src.train import MODEL_PATH, main


def test_data_shapes_and_stratification():
    X, y = load_data()
    assert X.shape == (569, 30)
    X_tr, X_te, y_tr, y_te = split_data(X, y)
    assert len(X_tr) + len(X_te) == len(X)
    assert abs(y_tr.mean() - y_te.mean()) < 0.02


def test_training_meets_quality_bar_and_predicts():
    metrics = main()
    assert metrics["roc_auc"] > 0.95
    assert metrics["recall"] > 0.9
    assert MODEL_PATH.exists()

    from src.predict import predict
    X, _ = load_data()
    out = predict(X.head(3))
    assert list(out.columns) == ["prediction", "probability_benign"]
    assert len(out) == 3
    assert out["probability_benign"].between(0, 1).all()
