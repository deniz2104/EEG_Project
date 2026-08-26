from src.features import main as features_main
from src.features.dataset import normalize
from src.training.constants import N_SEEDS, FUSION_WEIGHTS, History
from src.training.evaluate import aggregate, compute_metrics
from src.training.prerequisites import get_folds
from src.training.fusion import sweep_fusion
from src.training.plot import (
    plot_training_curves,
    save_overfit_summary_table,
    save_performance_table,
)
from src.training.trainer import train_fold


def run() -> None:
    X_EC, X_EO, y = features_main.run()

    weight_results: dict[tuple[float, float], list[dict[str, float]]] = {
        w: [] for w in FUSION_WEIGHTS
    }
    best_weight_counts: dict[tuple[float, float], int] = {
        w: 0 for w in FUSION_WEIGHTS
    }

    histories_ec: list[History] = []
    histories_eo: list[History] = []
    run_labels:   list[str]  = []

    for seed in N_SEEDS:
        folds = get_folds(y, seed)

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            label = f"S{seed} F{fold_idx + 1}"
            print(f"\n--- {label} ---")

            X_ec_tr, X_ec_vl = X_EC[train_idx], X_EC[val_idx]
            X_eo_tr, X_eo_vl = X_EO[train_idx], X_EO[val_idx]
            y_tr,    y_vl    = y[train_idx],     y[val_idx]

            X_ec_tr, X_ec_vl = normalize(X_ec_tr, X_ec_vl)
            X_eo_tr, X_eo_vl = normalize(X_eo_tr, X_eo_vl)

            logits_ec, logits_eo, history_ec, history_eo = train_fold(
                X_ec_tr, X_eo_tr, y_tr,
                X_ec_vl, X_eo_vl, y_vl,
                label=label,
            )

            histories_ec.append(history_ec)
            histories_eo.append(history_eo)
            run_labels.append(label)

            best_weights, all_probs = sweep_fusion(logits_ec, logits_eo, y_vl, FUSION_WEIGHTS)
            best_weight_counts[best_weights] += 1

            for w, probs in all_probs.items():
                weight_results[w].append(compute_metrics(y_vl, probs))

    agg_by_weight = {w: aggregate(results) for w, results in weight_results.items()}
    overall_best = max(agg_by_weight, key=lambda w: agg_by_weight[w]['auc'][0])
    print(f"\nBest weight by mean AUC: EC={overall_best[0]} / EO={overall_best[1]}")

    best_agg = agg_by_weight[overall_best]
    ec, eo = overall_best

    save_performance_table(best_agg, ec, eo)
    save_overfit_summary_table(histories_ec, histories_eo, run_labels)
    plot_training_curves(histories_ec, histories_eo)

if __name__ == "__main__":
    run()
