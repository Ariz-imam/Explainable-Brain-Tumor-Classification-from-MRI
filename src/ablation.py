"""
ablation.py
-----------
The project's core research contribution: train the SAME architecture
twice -- once on raw (resized+normalized only) images, once on
CLAHE+median-filtered images -- and compare results directly.

This answers the "why is this more than a Kaggle tutorial" question:
you're not just reporting one number, you're isolating the causal effect
of the preprocessing step, which is the basic move of an ablation study
in real research papers.
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt

from config import ABLATION_MODES, LOGS_DIR, PLOTS_DIR, MODELS_DIR
from src.dataset import get_dataloaders
from src.train import train_model
from src.evaluate import evaluate_model
from src.gradcam import save_gradcam_examples


def run_ablation_study():
    results = {}

    for mode in ABLATION_MODES:
        print(f"\n{'='*70}\nABLATION ARM: {mode}\n{'='*70}")

        train_loader, val_loader, test_loader, class_names = get_dataloaders(mode=mode)
        model_path, history = train_model(train_loader, val_loader, mode_name=mode)
        metrics = evaluate_model(model_path, test_loader, mode_name=mode)
        save_gradcam_examples(model_path, test_loader, mode_name=mode, num_examples=8)

        results[mode] = metrics

    comparison_path = os.path.join(LOGS_DIR, "ablation_comparison.json")
    with open(comparison_path, "w") as f:
        json.dump(results, f, indent=2, default=float)

    plot_ablation_comparison(results)
    print_comparison_table(results)

    return results


def plot_ablation_comparison(results: dict, save_dir: str = PLOTS_DIR):
    os.makedirs(save_dir, exist_ok=True)

    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_macro_ovr"]
    modes = list(results.keys())

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(metric_keys))
    width = 0.35

    for i, mode in enumerate(modes):
        values = [results[mode][k] for k in metric_keys]
        offset = (i - 0.5) * width
        ax.bar([xi + offset for xi in x], values, width, label=mode)

    ax.set_xticks(list(x))
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Ablation Study: Raw vs. CLAHE+Median-Filtered Preprocessing")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(save_dir, "ablation_comparison.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved ablation comparison plot -> {out_path}")


def print_comparison_table(results: dict):
    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_macro_ovr"]
    rows = []
    for mode, metrics in results.items():
        row = {"mode": mode}
        row.update({k: round(metrics[k], 4) for k in metric_keys})
        rows.append(row)

    df = pd.DataFrame(rows)
    print("\n=== Ablation Study: Comparison Table ===")
    print(df.to_string(index=False))

    csv_path = os.path.join(LOGS_DIR, "ablation_comparison_table.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved comparison table -> {csv_path}")


if __name__ == "__main__":
    run_ablation_study()
