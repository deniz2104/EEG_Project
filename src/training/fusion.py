import numpy as np
from sklearn.metrics import roc_auc_score
from src.training.prerequisites import sigmoid

def fuse(
    logits_ec: np.ndarray,
    logits_eo: np.ndarray,
    weight_ec: float,
    weight_eo: float,
) -> np.ndarray:
    return sigmoid(weight_ec * logits_ec + weight_eo * logits_eo)

def sweep_fusion(
    logits_ec: np.ndarray,
    logits_eo: np.ndarray,
    y_val: np.ndarray,
    weights: list[tuple[float, float]],
) -> tuple[tuple[float, float], dict[tuple[float, float], np.ndarray]]:
    
    all_probs: dict[tuple[float, float], np.ndarray] = {}
    best_weights = weights[0]
    best_auc     = -1.0

    for w_ec, w_eo in weights:
        probs = fuse(logits_ec, logits_eo, w_ec, w_eo)
        all_probs[(w_ec, w_eo)] = probs

        auc = roc_auc_score(y_val, probs)
        if auc > best_auc:
            best_auc     = auc
            best_weights = (w_ec, w_eo)

    return best_weights, all_probs
