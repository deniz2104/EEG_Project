import torch
import torch.nn as nn
from typing import TypedDict

N_FOLDS = 5
N_SEEDS = [42, 123, 456]

N_FEATURES   = 7
D_MODEL      = 32
N_HEADS      = 4
N_LAYERS     = 2
DROPOUT      = 0.3

LR               = 5e-4
WEIGHT_DECAY     = 1e-2
MAX_EPOCHS       = 200
PATIENCE         = 10
GRAD_CLIP        = 1.0
LABEL_SMOOTHING  = 0.05
LR_FACTOR        = 0.5
LR_PATIENCE      = 7
LOG_EVERY        = 10

CRITERION = nn.BCEWithLogitsLoss
OPTIMIZER = torch.optim.AdamW
SCHEDULER = torch.optim.lr_scheduler.ReduceLROnPlateau

class History(TypedDict):
    train_loss:    list[float]
    val_loss:      list[float]
    train_bal_acc: list[float]
    val_bal_acc:   list[float]
    stopped_at:    int

FUSION_WEIGHTS: list[tuple[float, float]] = [
    (0.1, 0.9),
    (0.2, 0.8),
    (0.3, 0.7),
    (0.4, 0.6),
    (0.5, 0.5),
    (0.6, 0.4),
    (0.7, 0.3),
    (0.8, 0.2),
    (0.9, 0.1),
]
