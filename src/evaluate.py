# src/evaluate.py -- written by Student 4; used for the one-time test evaluation (T10)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score, average_precision_score,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay,
)


def to_labels(proba, threshold=0.5):
    """Turn class-1 probabilities into 0/1 labels with the saved threshold."""
    return (np.asarray(proba) >= threshold).astype(int)


def evaluate(y_true, proba, threshold=0.5):
    """F1, precision, recall (at the threshold) and ROC-AUC, PR-AUC (threshold-free)."""
    y_true = np.asarray(y_true)
    y_pred = to_labels(proba, threshold)
    return {
        "threshold": threshold,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }


def plot_confusion(y_true, proba, threshold=0.5, path=None, title="Confusion matrix (test set)"):
    y_pred = to_labels(proba, threshold)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred),
                           display_labels=["No purchase", "Purchase"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=300)
    return fig


def plot_roc(y_true, proba, path=None, title="ROC curve (test set)"):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    RocCurveDisplay.from_predictions(y_true, proba, ax=ax, name="Final model")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=300)
    return fig


def plot_pr(y_true, proba, path=None, title="Precision-recall curve (test set)"):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    PrecisionRecallDisplay.from_predictions(y_true, proba, ax=ax, name="Final model")
    base = np.mean(y_true)
    ax.axhline(base, ls="--", color="grey", label=f"Baseline ({base:.2f})")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=300)
    return fig


def error_table(X, y_true, y_pred, by):
    """Error rate, FP and FN counts per group of column `by` (for the error analysis)."""
    d = pd.DataFrame({"group": X[by].values, "y": np.asarray(y_true), "p": np.asarray(y_pred)})
    d["error"] = (d["y"] != d["p"]).astype(int)
    d["fp"] = ((d["y"] == 0) & (d["p"] == 1)).astype(int)
    d["fn"] = ((d["y"] == 1) & (d["p"] == 0)).astype(int)
    out = d.groupby("group", observed=True).agg(
        n=("y", "size"), purchase_rate=("y", "mean"),
        error_rate=("error", "mean"), FP=("fp", "sum"), FN=("fn", "sum"))
    return out.rename_axis(by).round(3)
