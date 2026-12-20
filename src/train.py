"""Train, compare, tune and evaluate models. Run: python -m src.train"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import RANDOM_STATE, load_data, split_data

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORTS = ROOT / "reports"


def build_candidates() -> dict:
    """Candidate pipelines and their hyperparameter grids."""
    return {
        "logistic_regression": (
            Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=5000))]),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "random_forest": (
            Pipeline([("clf", RandomForestClassifier(random_state=RANDOM_STATE))]),
            {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 5, 10]},
        ),
        "gradient_boosting": (
            Pipeline([("clf", GradientBoostingClassifier(random_state=RANDOM_STATE))]),
            {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1],
             "clf__max_depth": [2, 3]},
        ),
    }


def main() -> dict:
    REPORTS.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1) Tune each candidate with cross-validation on the training set only
    results, tuned = {}, {}
    for name, (pipe, grid) in build_candidates().items():
        search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        search.fit(X_train, y_train)
        tuned[name] = search.best_estimator_
        results[name] = {"cv_roc_auc": round(search.best_score_, 4),
                         "best_params": search.best_params_}
        print(f"{name:22s} CV ROC-AUC = {search.best_score_:.4f}  {search.best_params_}")

    # 2) Pick the best model by CV score (never by test score)
    best_name = max(results, key=lambda n: results[n]["cv_roc_auc"])
    model = tuned[best_name]
    print(f"\nBest model: {best_name}")

    # 3) Final evaluation on held-out test set
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "best_model": best_name,
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "candidates": results,
    }
    print("\n" + classification_report(
        y_test, pred, target_names=["malignant", "benign"]))
    print(json.dumps({k: v for k, v in metrics.items() if k != "candidates"}, indent=2))

    # 4) Plots
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["malignant", "benign"], ax=ax, cmap="Blues")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout(); fig.savefig(REPORTS / "confusion_matrix.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax, name=best_name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("ROC curve (test set)")
    fig.tight_layout(); fig.savefig(REPORTS / "roc_curve.png", dpi=150); plt.close(fig)

    imp = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                 n_repeats=20, random_state=RANDOM_STATE)
    order = np.argsort(imp.importances_mean)[-10:]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(X.columns[order], imp.importances_mean[order],
            xerr=imp.importances_std[order], color="#3b6ea5")
    ax.set_title("Top 10 features (permutation importance, test set)")
    ax.set_xlabel("Mean drop in ROC-AUC")
    fig.tight_layout(); fig.savefig(REPORTS / "feature_importance.png", dpi=150); plt.close(fig)

    # 5) Save artifacts
    joblib.dump({"model": model, "features": list(X.columns)}, MODEL_PATH)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model -> {MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    main()
