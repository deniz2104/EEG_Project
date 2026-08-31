import os

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

from src.training.constants import History

TRAINING_VISUALS_DIR = "src/training_visuals"

def _resolve_path(save_path: str) -> str:
    os.makedirs(TRAINING_VISUALS_DIR, exist_ok=True)
    return os.path.join(TRAINING_VISUALS_DIR, save_path)

def plot_training_curves(
    histories_ec: list[History],
    histories_eo: list[History],
    save_path: str = "training_curves.png",
) -> None:
    save_path = _resolve_path(save_path)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Training Curves — Train (solid) vs Val (dashed)", fontsize=13)

    colors = cm.tab20(np.linspace(0, 1, len(histories_ec)))

    _draw_panel(axes[0, 0], histories_ec, "train_loss",    "val_loss",    colors, "EC — Loss",             "Loss")
    _draw_panel(axes[0, 1], histories_eo, "train_loss",    "val_loss",    colors, "EO — Loss",             "Loss")
    _draw_panel(axes[1, 0], histories_ec, "train_bal_acc", "val_bal_acc", colors, "EC — Balanced Accuracy", "Balanced Accuracy")
    _draw_panel(axes[1, 1], histories_eo, "train_bal_acc", "val_bal_acc", colors, "EO — Balanced Accuracy", "Balanced Accuracy")

    handles = [
        plt.Line2D([0], [0], color="gray", linewidth=2,              label="train"),
        plt.Line2D([0], [0], color="gray", linewidth=2, linestyle="--", label="val"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    print(f"\nTraining curves saved → {save_path}")
    plt.close()


def _draw_panel(
    ax,
    histories: list[History],
    train_key: str,
    val_key: str,
    colors,
    title: str,
    ylabel: str,
) -> None:
    all_train, all_val = [], []

    for i, h in enumerate(histories):
        epochs = list(range(1, len(h[train_key]) + 1))
        color  = colors[i]

        ax.plot(epochs, h[train_key], color=color, alpha=0.35, linewidth=1)
        ax.plot(epochs, h[val_key],   color=color, alpha=0.35, linewidth=1, linestyle="--")

        stopped = h.get("stopped_at")
        if stopped and stopped < len(h[train_key]):
            ax.axvline(x=stopped, color=color, alpha=0.2, linewidth=0.8, linestyle=":")

        all_train.append(h[train_key])
        all_val.append(h[val_key])

    _draw_mean(ax, all_train, color="steelblue",  linestyle="-",  label="mean train")
    _draw_mean(ax, all_val,   color="firebrick",  linestyle="--", label="mean val")

    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)


def _draw_mean(ax, curves: list[list[float]], color: str, linestyle: str, label: str) -> None:
    min_len = min(len(c) for c in curves)
    matrix  = np.array([c[:min_len] for c in curves])
    mean    = matrix.mean(axis=0)
    epochs  = list(range(1, min_len + 1))
    ax.plot(epochs, mean, color=color, linewidth=2.5, linestyle=linestyle, label=label)

def _setup_table(ax, fontsize: int, rows: list[list[str]], columns: list[str], cell_colors: list[list[str]] | None = None, alternate_rows: bool = False) -> None:
    tbl = ax.table(
        cellText=rows,
        colLabels=columns,
        cellColours=cell_colors if cell_colors else None,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    for col_idx in range(len(columns)):
        tbl.auto_set_column_width(col_idx)
    for (row, _), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        elif alternate_rows and row % 2 == 0:
            cell.set_facecolor("#f0f4f8")

def save_overfit_summary_table(
    histories_ec: list[History],
    histories_eo: list[History],
    labels: list[str],
    save_path: str = "overfit_summary.png",
) -> None:
    save_path = _resolve_path(save_path)
    columns = ["Run", "EC train", "EC val", "EC gap", "EO train", "EO val", "EO gap"]
    rows = []
    cell_colors = []

    for label, h_ec, h_eo in zip(labels, histories_ec, histories_eo):
        ec_tr  = h_ec['train_loss'][-1]
        ec_vl  = h_ec['val_loss'][-1]
        eo_tr  = h_eo['train_loss'][-1]
        eo_vl  = h_eo['val_loss'][-1]
        ec_gap = ec_vl - ec_tr
        eo_gap = eo_vl - eo_tr

        rows.append([
            label,
            f"{ec_tr:.4f}", f"{ec_vl:.4f}", f"{ec_gap:+.4f}",
            f"{eo_tr:.4f}", f"{eo_vl:.4f}", f"{eo_gap:+.4f}",
        ])

        ec_color = "#ffe0e0" if ec_gap > 0.15 else "white"
        eo_color = "#ffe0e0" if eo_gap > 0.15 else "white"
        cell_colors.append(["white", "white", "white", ec_color, "white", "white", eo_color])

    fig_h = max(2.5, 0.45 * len(rows) + 1.2)
    fig, ax = plt.subplots(figsize=(12, fig_h))
    ax.axis("off")
    ax.set_title("Overfitting Summary (final epoch)", fontsize=13, fontweight="bold", pad=12)

    _setup_table(ax, fontsize=10, rows=rows, columns=columns, cell_colors=cell_colors)

    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    print(f"Overfit summary table saved → {save_path}")
    plt.close()


def save_performance_table(
    best_agg: dict[str, tuple[float, float]],
    ec: float,
    eo: float,
    save_path: str = "performance_summary.png",
) -> None:
    save_path = _resolve_path(save_path)
    el_m, el_s = best_agg['elderly_recall']
    yo_m, yo_s = best_agg['young_recall']
    ba_m, ba_s = best_agg['balanced_acc']
    au_m, au_s = best_agg['auc']

    rows = [
        ["Elderly (y=1) recall",  f"{el_m:.3f} ± {el_s:.3f}"],
        ["Young   (y=0) recall",  f"{yo_m:.3f} ± {yo_s:.3f}"],
        ["Balanced accuracy",     f"{ba_m:.3f} ± {ba_s:.3f}"],
        ["AUC",                   f"{au_m:.3f} ± {au_s:.3f}"],
    ]
    columns = ["Metric", "Mean ± Std"]

    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.axis("off")
    ax.set_title(
        f"Per-Class Performance  (EC={ec} / EO={eo})",
        fontsize=13, fontweight="bold", pad=12,
    )
    _setup_table(ax, fontsize=11, rows=rows, columns=columns, alternate_rows=True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    print(f"Performance table saved → {save_path}")
    plt.close()
