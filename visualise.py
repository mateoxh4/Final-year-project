import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_curve, auc
from sklearn.decomposition import PCA
import json

from model import TransformerAutoencoder, LSTMAutoencoder
from main import get_data, get_scenario_tensors

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# plot style
plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

TRANSFORMER_COLOR = "#2196F3"   # blue
LSTM_COLOR = "#FF5722"   # orange
NORMAL_COLOR = "#4CAF50"   # green
ANOMALY_COLOR = "#F44336"   # red
SCENARIO_COLORS = {
    "RMA_LOS": "#1976D2",
    "RMA_NLOS": "#E53935",
    "UMA_LOS": "#43A047",
    "UMA_NLOS": "#FB8C00",
}


def compute_errors(model, data):
    model.eval()
    with torch.no_grad():
        recon = model(data.to(device))
        errors = torch.mean((data.to(device) - recon) ** 2, dim=1)
    return errors.cpu().numpy()


def compute_threshold(errors):
    return float(errors.mean() + 3 * errors.std())


def load_results():
    with open("detection_results.json", "r") as f:
        return json.load(f)


def load_history():
    with open("training_history.json", "r") as f:
        return json.load(f)


# plot 1
def plot_training_curves(history: dict):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training & Validation Loss Curves", fontsize=15, fontweight="bold")

    for ax, (model_name, color) in zip(
        axes, [("transformer", TRANSFORMER_COLOR), ("lstm", LSTM_COLOR)]
    ):
        h = history[model_name]
        epochs = range(1, len(h["train_losses"]) + 1)

        ax.plot(epochs, h["train_losses"], color=color,
                label="Train Loss", linewidth=2)
        ax.plot(epochs, h["val_losses"], color=color, linestyle="--",
                label="Val Loss", linewidth=2, alpha=0.8)

        best_epoch = int(np.argmin(h["val_losses"])) + 1
        best_val = min(h["val_losses"])
        ax.axvline(best_epoch, color="grey", linestyle=":", linewidth=1.5,
                   label=f"Best epoch ({best_epoch})")
        ax.scatter([best_epoch], [best_val], color=color, zorder=5, s=60)

        label = "Transformer Autoencoder" if model_name == "transformer" else "LSTM Autoencoder (Baseline)"
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.legend()

    plt.tight_layout()
    plt.savefig("plot_1_training_curves.png", bbox_inches="tight")
    plt.show()
    print("  Saved: plot_1_training_curves.png")


# plot 2
def plot_error_distributions(results: dict):
    t_errors = np.array(results["transformer_errors"])
    l_errors = np.array(results["lstm_errors"])
    ground_truth = np.array(results["ground_truth"])
    t_threshold = results["transformer_threshold"]
    l_threshold = results["lstm_threshold"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Reconstruction Error Distribution: Normal vs Anomalous",
                 fontsize=15, fontweight="bold")

    for ax, errors, threshold, label, color in zip(
        axes,
        [t_errors, l_errors],
        [t_threshold, l_threshold],
        ["Transformer Autoencoder", "LSTM Autoencoder (Baseline)"],
        [TRANSFORMER_COLOR, LSTM_COLOR],
    ):
        normal_errors = errors[ground_truth == 0]
        anomalous_errors = errors[ground_truth == 1]

        ax.hist(normal_errors,   bins=50, alpha=0.6, color=NORMAL_COLOR,
                label="Normal (LOS)",   density=True)
        ax.hist(anomalous_errors, bins=50, alpha=0.6, color=ANOMALY_COLOR,
                label="Anomalous (NLOS)", density=True)
        ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5,
                   label=f"Threshold ({threshold:.4f})")

        ax.set_title(label)
        ax.set_xlabel("Reconstruction Error (MSE)")
        ax.set_ylabel("Density")
        ax.legend()

    plt.tight_layout()
    plt.savefig("plot_2_error_distributions.png", bbox_inches="tight")
    plt.show()
    print("  Saved: plot_2_error_distributions.png")


# plot 3
def plot_anomaly_scatter(results: dict):
    t_errors = np.array(results["transformer_errors"])
    l_errors = np.array(results["lstm_errors"])
    t_threshold = results["transformer_threshold"]
    l_threshold = results["lstm_threshold"]

    t_preds = (t_errors > t_threshold).astype(int)
    l_preds = (l_errors > l_threshold).astype(int)

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    fig.suptitle("Per-Packet Reconstruction Error with Detected Anomalies",
                 fontsize=15, fontweight="bold")

    idx = np.arange(len(t_errors))

    for ax, errors, preds, threshold, label, color in zip(
        axes,
        [t_errors, l_errors],
        [t_preds, l_preds],
        [t_threshold, l_threshold],
        ["Transformer Autoencoder", "LSTM Autoencoder (Baseline)"],
        [TRANSFORMER_COLOR, LSTM_COLOR],
    ):
        normal_idx = idx[preds == 0]
        anomaly_idx = idx[preds == 1]

        ax.scatter(normal_idx,  errors[preds == 0], s=6,
                   color=NORMAL_COLOR,  alpha=0.5, label="Normal")
        ax.scatter(anomaly_idx, errors[preds == 1], s=20,
                   color=ANOMALY_COLOR, alpha=0.9, label="Anomaly", zorder=5)
        ax.axhline(threshold, color="black", linestyle="--", linewidth=1.5,
                   label=f"Threshold ({threshold:.4f})")

        ax.set_title(label)
        ax.set_ylabel("Reconstruction Error")
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Packet Index")
    plt.tight_layout()
    plt.savefig("plot_3_anomaly_scatter.png", bbox_inches="tight")
    plt.show()
    print("  Saved: plot_3_anomaly_scatter.png")


# plot 4
def plot_roc_curves(results: dict):
    t_errors = np.array(results["transformer_errors"])
    l_errors = np.array(results["lstm_errors"])
    ground_truth = np.array(results["ground_truth"])

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle("ROC Curves — Transformer vs LSTM", fontsize=15, fontweight="bold")

    for errors, label, color in zip(
        [t_errors, l_errors],
        ["Transformer Autoencoder", "LSTM Autoencoder (Baseline)"],
        [TRANSFORMER_COLOR, LSTM_COLOR],
    ):
        fpr, tpr, _ = roc_curve(ground_truth, errors)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{label} (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    plt.savefig("plot_4_roc_curves.png", bbox_inches="tight")
    plt.show()
    print("  Saved: plot_4_roc_curves.png")


# plot 5
def plot_scenario_errors(results: dict):
    scenario_results = results["scenario_results"]
    scenarios = list(scenario_results.keys())

    t_means = [scenario_results[s]["transformer_mean_error"] for s in scenarios]
    l_means = [scenario_results[s]["lstm_mean_error"] for s in scenarios]
    t_stds = [scenario_results[s]["transformer_std_error"] for s in scenarios]
    l_stds = [scenario_results[s]["lstm_std_error"] for s in scenarios]

    x = np.arange(len(scenarios))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Mean Reconstruction Error per Scenario",
                 fontsize=15, fontweight="bold")

    bars_t = ax.bar(x - width/2, t_means, width, yerr=t_stds, capsize=4,
                    color=TRANSFORMER_COLOR, alpha=0.85, label="Transformer")
    bars_l = ax.bar(x + width/2, l_means, width, yerr=l_stds, capsize=4,
                    color=LSTM_COLOR, alpha=0.85, label="LSTM (Baseline)")

    # shades NLOS bars to indicate anomalous scenarios
    for i, scenario in enumerate(scenarios):
        if "NLOS" in scenario:
            ax.get_children()   # force draw
            ax.axvspan(i - 0.45, i + 0.45, alpha=0.07, color=ANOMALY_COLOR,
                       zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=15)
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Mean Reconstruction Error (MSE)")
    ax.legend()
    ax.text(0.98, 0.98, "Shaded = anomalous (NLOS) scenarios",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color="grey")

    plt.tight_layout()
    plt.savefig("plot_5_scenario_errors.png", bbox_inches="tight")
    plt.show()
    print("  Saved: plot_5_scenario_errors.png")


# plot 6
def plot_feature_errors(results: dict):
    feature_errors = results["feature_errors"]
    features = list(feature_errors.keys())
    errors = list(feature_errors.values())

    # Colour bars by error magnitude
    norm_errors = np.array(errors) / max(errors)
    colors = plt.cm.RdYlGn_r(norm_errors)

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("Per-Feature Reconstruction Error — Transformer Autoencoder",
                 fontsize=15, fontweight="bold")

    bars = ax.bar(features, errors, color=colors, edgecolor="white", linewidth=0.8)

    for bar, val in zip(bars, errors):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.000005,
                f"{val:.5f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Feature")
    ax.set_ylabel("Mean Reconstruction Error (MSE)")
    ax.set_title("Higher error = harder to reconstruct = more informative for anomaly detection")

    plt.tight_layout()
    plt.savefig("plot_6_feature_errors.png", bbox_inches="tight")
    plt.show()
    print("  Saved: plot_6_feature_errors.png")


# plot 7
def plot_metrics_comparison(results: dict):
    t_metrics = results["transformer_metrics"]
    l_metrics = results["lstm_metrics"]

    metrics = ["precision", "recall", "f1_score", "roc_auc"]
    labels = ["Precision", "Recall", "F1 Score", "ROC-AUC"]

    t_vals = [t_metrics[m] for m in metrics]
    l_vals = [l_metrics[m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Detection Performance: Transformer vs LSTM",
                 fontsize=15, fontweight="bold")

    bars_t = ax.bar(x - width/2, t_vals, width, color=TRANSFORMER_COLOR,
                    alpha=0.85, label="Transformer Autoencoder")
    bars_l = ax.bar(x + width/2, l_vals, width, color=LSTM_COLOR,
                    alpha=0.85, label="LSTM Autoencoder (Baseline)")

    for bars in [bars_t, bars_l]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}",
                    ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.legend()
    ax.axhline(0.5, color="grey", linestyle=":", linewidth=1, alpha=0.5)

    plt.tight_layout()
    plt.savefig("plot_7_metrics_comparison.png", bbox_inches="tight")
    plt.show()
    print("  Saved: plot_7_metrics_comparison.png")


# plot 8
def plot_latent_space(transformer, lstm, scenario_tensors):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("PCA of Latent Space — Scenario Separation",
                 fontsize=15, fontweight="bold")

    models = [transformer, lstm]
    model_names = ["Transformer Autoencoder", "LSTM Autoencoder (Baseline)"]

    for ax, model, name in zip(axes, models, model_names):
        model.eval()
        all_latents = []
        all_scenario_labels = []

        with torch.no_grad():
            for scenario, tensor in scenario_tensors.items():
                latent = model.get_latent(tensor.to(device))
                # flatten to 2D: (N, anything) for PCA
                latent_np = latent.cpu().numpy().reshape(len(tensor), -1)
                all_latents.append(latent_np)
                all_scenario_labels.extend([scenario] * len(tensor))

        all_latents = np.vstack(all_latents)
        all_scenario_labels = np.array(all_scenario_labels)

        # reduces to 2 dimensions with PCA
        pca = PCA(n_components=2)
        latent_2d = pca.fit_transform(all_latents)
        var_explained = pca.explained_variance_ratio_

        for scenario, color in SCENARIO_COLORS.items():
            mask = all_scenario_labels == scenario
            marker = "o" if "LOS" in scenario and "NLOS" not in scenario else "X"
            ax.scatter(
                latent_2d[mask, 0], latent_2d[mask, 1],
                c=color, label=scenario, alpha=0.5, s=18, marker=marker
            )

        ax.set_title(name)
        ax.set_xlabel(f"PC1 ({var_explained[0]*100:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({var_explained[1]*100:.1f}% variance)")
        ax.legend(title="Scenario", fontsize=9)

    plt.tight_layout()
    plt.savefig("plot_8_latent_space.png", bbox_inches="tight")
    plt.show()
    print("  Saved: plot_8_latent_space.png")


if __name__ == "__main__":

    # loads data and models
    X_train, X_val, scaler, train_labels, val_labels = get_data()
    scenario_tensors, _ = get_scenario_tensors()

    transformer = TransformerAutoencoder().to(device)
    transformer.load_state_dict(
        torch.load("transformer_autoencoder.pth", map_location=device)
    )

    lstm = LSTMAutoencoder().to(device)
    lstm.load_state_dict(
        torch.load("lstm_autoencoder.pth", map_location=device)
    )

    # loads saved results and history
    results = load_results()
    history = load_history()

    print("Generating plots...\n")

    # generates all plots
    plot_training_curves(history)
    plot_error_distributions(results)
    plot_anomaly_scatter(results)
    plot_roc_curves(results)
    plot_scenario_errors(results)
    plot_feature_errors(results)
    plot_metrics_comparison(results)
    plot_latent_space(transformer, lstm, scenario_tensors)

    print("\nAll plots saved successfully.")
