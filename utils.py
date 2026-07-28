"""Shared conventions for all notebooks: seed, CV split, scoring, threshold tuning."""

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

RANDOM_STATE = 42


def get_cv_splitter(n_splits: int = 5) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro")


def find_best_threshold(y_true, y_proba, n_steps: int = 200) -> tuple[float, float]:
    """Sweep decision thresholds on predicted probabilities to maximize Macro-F1.

    Returns (best_threshold, best_macro_f1).
    """
    thresholds = np.linspace(0.0, 1.0, n_steps + 1)
    scores = [macro_f1(y_true, (y_proba >= t).astype(int)) for t in thresholds]
    best_idx = int(np.argmax(scores))
    return float(thresholds[best_idx]), float(scores[best_idx])


def make_submission(ids, labels, path: str) -> None:
    """Write predictions to `path` in the `id,label` format sample_submission.csv expects."""
    import pandas as pd

    pd.DataFrame({"id": ids, "label": labels}).to_csv(path, index=False)


def load_raw_text(split: str):
    """Load data/{split}.csv (raw text), e.g. split='train' or split='test'."""
    import pandas as pd

    return pd.read_csv(f"data/{split}.csv")


def load_tfidf_features(split: str):
    """Load data/{split}_features.csv (TF-IDF-style features), e.g. split='train' or split='test'."""
    import pandas as pd

    return pd.read_csv(f"data/{split}_features.csv")
