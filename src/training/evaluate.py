import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, confusion_matrix


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        'auc':            float(roc_auc_score(y_true, y_prob)),
        'f1':             float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'balanced_acc':   float(balanced_accuracy_score(y_true, y_pred)),
        'elderly_recall': float(tp / (tp + fn + 1e-8)),
        'young_recall':   float(tn / (tn + fp + 1e-8)),
    }


def aggregate(results: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    keys = results[0].keys()
    return {
        k: (
            float(np.mean([r[k] for r in results])),
            float(np.std([r[k] for r in results])),
        )
        for k in keys
    }
