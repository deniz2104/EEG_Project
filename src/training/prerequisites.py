import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from src.training.constants import N_FOLDS

def get_folds(y: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))

def get_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"

def to_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.float32, device=device)

def pos_weight(y_train: np.ndarray, device: torch.device) -> torch.Tensor:
    n_neg = float((y_train == 0).sum())
    n_pos = float((y_train == 1).sum())
    return torch.tensor([n_neg / (n_pos + 1e-8)], dtype=torch.float32, device=device)

def balanced_acc(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds    = (torch.sigmoid(logits) >= 0.5).squeeze(1)
    y_flat   = y.squeeze(1).bool()
    pos_mask = y_flat
    neg_mask = ~y_flat
    tpr = preds[pos_mask].float().mean() if pos_mask.any() else torch.tensor(0.0)
    tnr = (~preds[neg_mask]).float().mean() if neg_mask.any() else torch.tensor(0.0)
    return float((tpr + tnr) / 2)