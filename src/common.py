# src/common.py -- written by Student 1; everyone imports it; only S1 edits it
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Settings
SEED = 42
TARGET = "Revenue"

# Column names
CAT_COLS = ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]
LOG_COLS = ["Administrative", "Administrative_Duration", "Informational",
            "Informational_Duration", "ProductRelated", "ProductRelated_Duration", "PageValues"]
NUM_COLS = ["BounceRates", "ExitRates", "SpecialDay", "Weekend"]

# Evaluation metrics
SCORING = {"f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision",
           "precision": "precision", "recall": "recall"}

# Cross-validation
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def load_raw_data():
    ds = fetch_ucirepo(id=468)

    df = pd.concat(
        [ds.data.features, ds.data.targets],
        axis=1
    )

    return df


def load_data():
    df = load_raw_data()

    df = df.drop_duplicates().reset_index(drop=True)

    df["Weekend"] = df["Weekend"].astype(int)
    df[TARGET] = df[TARGET].astype(int)

    return df



# Split dataset
def get_split():
    """X_train, X_test, y_train, y_test. Only Student 4 uses the test part, once."""
    df = load_data()
    X, y = df.drop(columns=TARGET), df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


# Build preprocessing pipeline
def build_preprocessor(exclude=()):
    keep = lambda cols: [c for c in cols if c not in exclude]
    log_then_scale = Pipeline([("log", FunctionTransformer(np.log1p)),
                               ("scale", StandardScaler())])
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), keep(CAT_COLS)),
        ("log", log_then_scale, keep(LOG_COLS)),
        ("num", StandardScaler(), keep(NUM_COLS)),
    ])


# Cross-validation summary
def cv_summary(name, res):
    row = {"model": name}
    for m in SCORING:
        row[f"val_{m}_mean"] = res[f"test_{m}"].mean()
        row[f"val_{m}_std"] = res[f"test_{m}"].std()
        row[f"train_{m}_mean"] = res[f"train_{m}"].mean()
    return row
    