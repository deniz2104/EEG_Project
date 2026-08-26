import copy

import numpy as np
import torch
import torch.nn as nn

from src.training.constants import (
    LR, WEIGHT_DECAY, MAX_EPOCHS, PATIENCE,
    LOG_EVERY, GRAD_CLIP, LABEL_SMOOTHING, LR_FACTOR, LR_PATIENCE, OPTIMIZER, SCHEDULER, CRITERION,
    History,
)
from src.training.model import EEGTransformer
from src.training.prerequisites import get_device, to_tensor, pos_weight, balanced_acc

def _train_single(
    model: EEGTransformer,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    criterion: nn.BCEWithLogitsLoss,
    label: str = "",
) -> tuple[EEGTransformer, History]:
    
    optimizer = OPTIMIZER(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = SCHEDULER(optimizer, mode='min', factor=LR_FACTOR, patience=LR_PATIENCE)

    history: History = {
        'train_loss':    [],
        'val_loss':      [],
        'train_bal_acc': [],
        'val_bal_acc':   [],
        'stopped_at':    MAX_EPOCHS,
    }

    best_val_loss    = float('inf')
    best_state       = None
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_logits = model(X_train)
        y_smooth     = y_train * (1 - LABEL_SMOOTHING) + LABEL_SMOOTHING / 2
        loss         = criterion(train_logits, y_smooth)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_loss   = criterion(val_logits, y_val).item()

        train_loss = loss.item()
        tr_acc     = balanced_acc(train_logits.detach(), y_train)
        vl_acc     = balanced_acc(val_logits, y_val)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_bal_acc'].append(tr_acc)
        history['val_bal_acc'].append(vl_acc)

        if epoch % LOG_EVERY == 0:
            gap = val_loss - train_loss
            print(
                f"  {label} Ep {epoch:>3} | "
                f"train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  gap {gap:+.4f} | "
                f"train_acc {tr_acc:.3f}  val_acc {vl_acc:.3f}"
            )

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            best_state       = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                history['stopped_at'] = epoch
                print(f"  {label} Early stop at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    return model, history


def train_fold(
    X_EC_train: np.ndarray,
    X_EO_train: np.ndarray,
    y_train: np.ndarray,
    X_EC_val: np.ndarray,
    X_EO_val: np.ndarray,
    y_val: np.ndarray,
    label: str = "",
) -> tuple[np.ndarray, np.ndarray, History, History]:
    
    device     = get_device()
    n_channels = X_EC_train.shape[1]
    criterion  = CRITERION(pos_weight=pos_weight(y_train, device))

    X_ec_tr = to_tensor(X_EC_train, device)
    X_eo_tr = to_tensor(X_EO_train, device)
    y_tr    = to_tensor(y_train, device).unsqueeze(1)

    X_ec_vl = to_tensor(X_EC_val, device)
    X_eo_vl = to_tensor(X_EO_val, device)
    y_vl    = to_tensor(y_val, device).unsqueeze(1)

    model_ec, history_ec = _train_single(
        EEGTransformer(n_channels).to(device),
        X_ec_tr, y_tr, X_ec_vl, y_vl, criterion,
        label=f"[EC | {label}]",
    )
    model_eo, history_eo = _train_single(
        EEGTransformer(n_channels).to(device),
        X_eo_tr, y_tr, X_eo_vl, y_vl, criterion,
        label=f"[EO | {label}]",
    )

    model_ec.eval()
    model_eo.eval()
    with torch.no_grad():
        val_logits_ec = model_ec(X_ec_vl).squeeze(1).cpu().numpy()
        val_logits_eo = model_eo(X_eo_vl).squeeze(1).cpu().numpy()

    return val_logits_ec, val_logits_eo, history_ec, history_eo
