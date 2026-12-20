"""Data loading and splitting."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the Breast Cancer Wisconsin (Diagnostic) dataset.

    Target: 1 = benign, 0 = malignant (scikit-learn's encoding).
    """
    ds = load_breast_cancer(as_frame=True)
    return ds.data, ds.target


def split_data(X, y, test_size: float = 0.2):
    """Stratified train/test split so class ratios are preserved."""
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
