import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import json

plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

TRANSFORMER_COLOR = "#2196F3"  # blue for transformer
LSTM_COLOR = "#FF5722"  # orange for lstm
ORIG_COLOR = "#9C27B0"  # purple for original dataset bars
UWB_COLOR = "#009688"  # teal for uwb dataset bars


def load_all_results():
    # loads saved results and training histories from both datasets
    # returns four dictionaries covering all evaluation data

    with open("detection_results.json", "r") as f:
        orig_results = json.load(f)
    # loads original dataset detection results saved by detect.py

    with open("uwb_detection_results.json", "r") as f:
        uwb_results = json.load(f)
    # loads uwb dataset detection results saved by detect_uwb.py

    with open("training_history.json", "r") as f:
        orig_history = json.load(f)
    # loads original dataset training history saved by train.py

    with open("uwb_training_history.json", "r") as f:
        uwb_history = json.load(f)
    # loads uwb dataset training history saved by train_uwb.py

    return orig_results, uwb_results, orig_history, uwb_history


# plot 1
def plot_cross_dataset_metrics(orig_results, uwb_results):

    metrics = ["precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Precision", "Recall", "F1 Score", "ROC-AUC"]

    # extracts metric values for all four model-dataset combinations
    orig_t = [orig_results["transformer_metrics"][m] for m in metrics]
    orig_l = [orig_results["lstm_metrics"][m] for m in metrics]
    uwb_t = [uwb_results["transformer_metrics"][m] for m in metrics]
    uwb_l = [uwb_results["lstm_metrics"][m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.2

    fig, ax = plt.subplots(figsize=(14, 7))
    fig.suptitle("Cross-Dataset Performance Comparison: Original (2K) vs UWB (42K)",
                 fontsize=15, fontweight="bold")

    b1 = ax.bar(x - 1.5*width, orig_t, width, color=TRANSFORMER_COLOR,
                alpha=0.9, label="Transformer — Original (2K)", hatch="")
    b2 = ax.bar(x - 0.5*width, orig_l, width, color=LSTM_COLOR,
                alpha=0.9, label="LSTM — Original (2K)", hatch="")
    b3 = ax.bar(x + 0.5*width, uwb_t,  width, color=TRANSFORMER_COLOR,
                alpha=0.55, label="Transformer — UWB (42K)", hatch="//")
    b4 = ax.bar(x + 1.5*width, uwb_l,  width, color=LSTM_COLOR,
                alpha=0.55, label="LSTM — UWB (42K)", hatch="//")
    # hatching on uwb bars distinguishes them from original dataset bars visually

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            height = bar.get_height()
            if height > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        height + 0.008,
                        f"{height:.3f}",
                        ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=12)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Score")
    ax.axhline(0.5, color="grey", linestyle=":", linewidth=1, alpha=0.5)
    # reference line at 0.5 for random baseline
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig("compare_plot_1_cross_dataset_metrics.png", bbox_inches="tight")
    plt.show()
    print("  Saved: compare_plot_1_cross_dataset_metrics.png")


# plot 2
def plot_roc_auc_comparison(orig_results, uwb_results):

    categories = [
        "Transformer\nOriginal (2K)",
        "LSTM\nOriginal (2K)",
        "Transformer\nUWB (42K)",
        "LSTM\nUWB (42K)",
    ]

    values = [
        orig_results["transformer_metrics"]["roc_auc"],
        orig_results["lstm_metrics"]["roc_auc"],
        uwb_results["transformer_metrics"]["roc_auc"],
        uwb_results["lstm_metrics"]["roc_auc"],
    ]

    colors = [
        TRANSFORMER_COLOR,
        LSTM_COLOR,
        TRANSFORMER_COLOR,
        LSTM_COLOR,
    ]

    alphas = [0.9, 0.9, 0.5, 0.5]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("ROC-AUC Across Both Datasets",
                 fontsize=15, fontweight="bold")

    bars = ax.bar(categories, values,
                  color=colors, alpha=1.0, edgecolor="white", linewidth=1.5)

    for bar, alpha, val in zip(bars, alphas, values):
        bar.set_alpha(alpha)
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.4f}",
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1.5,
               label="Random Classifier (AUC = 0.5)")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0, 1.1)
    ax.legend()

    ax.annotate("Original Dataset\n(2,000 samples, 7 features)",
                xy=(0.25, -0.18), xycoords="axes fraction",
                ha="center", fontsize=9, color="grey")
    ax.annotate("UWB Dataset\n(42,000 samples, 10 features)",
                xy=(0.75, -0.18), xycoords="axes fraction",
                ha="center", fontsize=9, color="grey")

    plt.tight_layout()
    plt.savefig("compare_plot_2_roc_auc_comparison.png", bbox_inches="tight")
    plt.show()
    print("  Saved: compare_plot_2_roc_auc_comparison.png")


# plot 3
def plot_convergence_comparison(orig_history, uwb_history):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Convergence: Original Dataset vs UWB Dataset",
                 fontsize=15, fontweight="bold")

    for ax, model_key, model_label in zip(
        axes,
        ["transformer", "lstm"],
        ["Transformer Autoencoder", "LSTM Autoencoder (Baseline)"]
    ):
        orig_train = orig_history[model_key]["train_losses"]
        orig_val = orig_history[model_key]["val_losses"]
        orig_epochs = range(1, len(orig_train) + 1)

        ax.plot(orig_epochs, orig_train, color=ORIG_COLOR, linewidth=2,
                label=f"Train — Original (2K)")
        ax.plot(orig_epochs, orig_val, color=ORIG_COLOR, linewidth=2,
                linestyle="--", alpha=0.7, label=f"Val — Original (2K)")

        uwb_train = uwb_history[model_key]["train_losses"]
        uwb_val = uwb_history[model_key]["val_losses"]
        uwb_epochs = range(1, len(uwb_train) + 1)

        ax.plot(uwb_epochs, uwb_train, color=UWB_COLOR, linewidth=2,
                label=f"Train — UWB (42K)")
        ax.plot(uwb_epochs, uwb_val, color=UWB_COLOR, linewidth=2,
                linestyle="--", alpha=0.7, label=f"Val — UWB (42K)")

        ax.set_title(model_label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.legend(fontsize=9)
        ax.set_yscale("log")

    plt.tight_layout()
    plt.savefig("compare_plot_3_convergence.png", bbox_inches="tight")
    plt.show()
    print("  Saved: compare_plot_3_convergence.png")


# plot 4
def plot_dataset_summary_table(orig_results, uwb_results):

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis("off")
    fig.suptitle("Summary: Original Dataset vs UWB Dataset",
                 fontsize=15, fontweight="bold")

    col_labels = [
        "Property",
        "Transformer\nOriginal",
        "LSTM\nOriginal",
        "Transformer\nUWB",
        "LSTM\nUWB",
    ]

    orig_t = orig_results["transformer_metrics"]
    orig_l = orig_results["lstm_metrics"]
    uwb_t = uwb_results["transformer_metrics"]
    uwb_l = uwb_results["lstm_metrics"]

    rows = [
        ["Dataset",         "Original (2K)",    "Original (2K)",    "UWB (42K)",        "UWB (42K)"],
        ["Features",        "7 (unlabelled)",   "7 (unlabelled)",   "10 (named)",       "10 (named)"],
        ["Ground Truth",    "Inferred",         "Inferred",         "Explicit",         "Explicit"],
        ["Precision",
         f"{orig_t['precision']:.4f}",
         f"{orig_l['precision']:.4f}",
         f"{uwb_t['precision']:.4f}",
         f"{uwb_l['precision']:.4f}"],
        ["Recall",
         f"{orig_t['recall']:.4f}",
         f"{orig_l['recall']:.4f}",
         f"{uwb_t['recall']:.4f}",
         f"{uwb_l['recall']:.4f}"],
        ["F1 Score",
         f"{orig_t['f1_score']:.4f}",
         f"{orig_l['f1_score']:.4f}",
         f"{uwb_t['f1_score']:.4f}",
         f"{uwb_l['f1_score']:.4f}"],
        ["ROC-AUC",
         f"{orig_t['roc_auc']:.4f}",
         f"{orig_l['roc_auc']:.4f}",
         f"{uwb_t['roc_auc']:.4f}",
         f"{uwb_l['roc_auc']:.4f}"],
        ["Anomaly Rate",
         f"{orig_t['anomaly_rate_pct']:.2f}%",
         f"{orig_l['anomaly_rate_pct']:.2f}%",
         f"{uwb_t['anomaly_rate_pct']:.2f}%",
         f"{uwb_l['anomaly_rate_pct']:.2f}%"],
        ["True Positives",
         str(orig_t["true_positives"]),
         str(orig_l["true_positives"]),
         str(uwb_t["true_positives"]),
         str(uwb_l["true_positives"])],
        ["False Positives",
         str(orig_t["false_positives"]),
         str(orig_l["false_positives"]),
         str(uwb_t["false_positives"]),
         str(uwb_l["false_positives"])],
    ]

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)  # increases row height for readability

    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#2E75B6")
        table[0, j].set_text_props(color="white", fontweight="bold")

    for i in range(1, len(rows) + 1):
        for j in range(len(col_labels)):
            if i % 2 == 0:
                table[i, j].set_facecolor("#F5F9FF")
            else:
                table[i, j].set_facecolor("#FFFFFF")

    plt.tight_layout()
    plt.savefig("compare_plot_4_summary_table.png", bbox_inches="tight")
    plt.show()
    print("  Saved: compare_plot_4_summary_table.png")


# plot 5
def plot_error_distribution_comparison(orig_results, uwb_results):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Transformer — Error Distribution: Original vs UWB Dataset",
                 fontsize=15, fontweight="bold")

    datasets = [
        (orig_results, "Original Dataset (2K samples, 7 features)", "#2196F3"),
        (uwb_results,  "UWB Dataset (42K samples, 10 features)",    "#009688"),
    ]

    for ax, (results, title, color) in zip(axes, datasets):
        t_errors = np.array(results["transformer_errors"])
        ground_truth = np.array(results["ground_truth"])
        threshold = results["transformer_threshold"]

        normal_errors = t_errors[ground_truth == 0]
        anomalous_errors = t_errors[ground_truth == 1]

        clip_max = threshold * 5
        normal_clipped = normal_errors[normal_errors <= clip_max]
        anomalous_clipped = anomalous_errors[anomalous_errors <= clip_max]

        ax.hist(normal_clipped,    bins=60, alpha=0.6, color="#4CAF50",
                label="Normal (LOS)", density=True)
        ax.hist(anomalous_clipped, bins=60, alpha=0.6, color="#F44336",
                label="Anomalous (NLOS)", density=True)
        ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5,
                   label=f"Threshold ({threshold:.5f})")
        ax.set_xlim(0, clip_max)
        # fixes x-axis to the detection region so both panels are readable

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Reconstruction Error (MSE, detection region)")
        ax.set_ylabel("Density")
        ax.legend()

    plt.tight_layout()
    plt.savefig("compare_plot_5_error_distributions.png", bbox_inches="tight")
    plt.show()
    print("  Saved: compare_plot_5_error_distributions.png")


if __name__ == "__main__":

    orig_results, uwb_results, orig_history, uwb_history = load_all_results()
    # loads all four json files saved by the training and detection scripts

    print("Generating cross-dataset comparison plots...\n")

    plot_cross_dataset_metrics(orig_results, uwb_results)

    plot_roc_auc_comparison(orig_results, uwb_results)

    plot_convergence_comparison(orig_history, uwb_history)

    plot_dataset_summary_table(orig_results, uwb_results)

    plot_error_distribution_comparison(orig_results, uwb_results)

    print("\nAll comparison plots saved successfully.")

    print("\n" + "="*70)
    print("  CROSS-DATASET SUMMARY")
    print("="*70)
    print(f"  {'Metric':<25} {'T-Orig':>10} {'L-Orig':>10} {'T-UWB':>10} {'L-UWB':>10}")
    print(f"  {'-'*65}")
    for m in ["precision", "recall", "f1_score", "roc_auc"]:
        print(f"  {m:<25} "
              f"{orig_results['transformer_metrics'][m]:>10.4f} "
              f"{orig_results['lstm_metrics'][m]:>10.4f} "
              f"{uwb_results['transformer_metrics'][m]:>10.4f} "
              f"{uwb_results['lstm_metrics'][m]:>10.4f}")
    print("="*70)
    print("  T-Orig = Transformer on Original Dataset")
    print("  L-Orig = LSTM on Original Dataset")
    print("  T-UWB  = Transformer on UWB Dataset")
    print("  L-UWB  = LSTM on UWB Dataset")
