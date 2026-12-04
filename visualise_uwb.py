import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.decomposition import PCA
import json

from model import TransformerAutoencoder, LSTMAutoencoder
from main_uwb import get_data, get_location_tensors, FEATURE_COLS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


NUM_FEATURES = len(FEATURE_COLS)

plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


TRANSFORMER_COLOR = "#2196F3"  # blue for transformer
LSTM_COLOR = "#FF5722"  # orange for lstm
NORMAL_COLOR = "#4CAF50"  # green for los
ANOMALY_COLOR = "#F44336"  # red for nlos
LOCATION_COLORS = {
    "office1": "#1976D2",  # dark blue
    "office2": "#42A5F5",  # light blue
    "apartment": "#E53935",  # red
    "workshop": "#43A047",  # green
    "kitchen": "#FB8C00",  # orange
    "bedroom": "#8E24AA",  # purple
    "boiler_room": "#6D4C41",  # brown
}


def load_results():
    # loads detection results saved by detect_uwb.py
    with open("uwb_detection_results.json", "r") as f:
        return json.load(f)  # parses and returns json as python dictionary


def load_history():
    # loads training history saved by train_uwb.py
    with open("uwb_training_history.json", "r") as f:
        return json.load(f)  # parses and returns json as python dictionary


def compute_errors(model, data):
    # passes data through trained model and returns per-sample mse errors
    model.eval()
    with torch.no_grad():
        recon = model(data.to(device))  # forward pass
        errors = torch.mean((data.to(device) - recon) ** 2, dim=1)
        # mean squared error per sample across all 14 features
    return errors.cpu().numpy()  # convert to numpy for plotting


# plot 1
def plot_training_curves(history: dict):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("UWB Dataset — Training & Validation Loss Curves",
                 fontsize=15, fontweight="bold")

    for ax, (model_name, color) in zip(
        axes, [("transformer", TRANSFORMER_COLOR), ("lstm", LSTM_COLOR)]
    ):
        h = history[model_name]  # extracts loss history for this model
        epochs = range(1, len(h["train_losses"]) + 1)  # epoch index from 1

        ax.plot(epochs, h["train_losses"], color=color,
                label="Train Loss", linewidth=2)
        ax.plot(epochs, h["val_losses"], color=color, linestyle="--",
                label="Val Loss", linewidth=2, alpha=0.8)

        best_epoch = int(np.argmin(h["val_losses"])) + 1
        best_val = min(h["val_losses"])
        ax.axvline(best_epoch, color="grey", linestyle=":", linewidth=1.5,
                   label=f"Best epoch ({best_epoch})")
        ax.scatter([best_epoch], [best_val], color=color, zorder=5, s=60)

        label = "Transformer Autoencoder" if model_name == "transformer" \
                else "LSTM Autoencoder (Baseline)"
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.legend()

    plt.tight_layout()
    plt.savefig("uwb_plot_1_training_curves.png", bbox_inches="tight")
    plt.show()
    print("  Saved: uwb_plot_1_training_curves.png")


# plot 2
def plot_error_distributions(results: dict):

    t_errors = np.array(results["transformer_errors"])
    l_errors = np.array(results["lstm_errors"])
    ground_truth = np.array(results["ground_truth"])
    t_threshold = results["transformer_threshold"]
    l_threshold = results["lstm_threshold"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("UWB Dataset — Reconstruction Error: LOS vs NLOS",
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

        clip_max = threshold * 5
        normal_clipped = normal_errors[normal_errors <= clip_max]
        anomalous_clipped = anomalous_errors[anomalous_errors <= clip_max]

        ax.hist(normal_clipped,    bins=60, alpha=0.6, color=NORMAL_COLOR,
                label="Normal (LOS)", density=True)
        ax.hist(anomalous_clipped, bins=60, alpha=0.6, color=ANOMALY_COLOR,
                label="Anomalous (NLOS)", density=True)
        ax.axvline(threshold, color="black", linestyle="--",
                   linewidth=1.5, label=f"Threshold ({threshold:.5f})")
        ax.set_xlim(0, clip_max)
        # fixes x-axis to threshold*5 range so the detection region is clearly visible

        ax.set_title(label)
        ax.set_xlabel("Reconstruction Error (MSE, showing detection region)")
        ax.set_ylabel("Density")
        ax.legend()

    plt.tight_layout()
    plt.savefig("uwb_plot_2_error_distributions.png", bbox_inches="tight")
    plt.show()
    print("  Saved: uwb_plot_2_error_distributions.png")


# plot 3
def plot_roc_curves(results: dict):

    t_errors = np.array(results["transformer_errors"])
    l_errors = np.array(results["lstm_errors"])
    ground_truth = np.array(results["ground_truth"])

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle("UWB Dataset — ROC Curves", fontsize=15, fontweight="bold")

    for errors, label, color in zip(
        [t_errors, l_errors],
        ["Transformer Autoencoder", "LSTM Autoencoder (Baseline)"],
        [TRANSFORMER_COLOR, LSTM_COLOR],
    ):
        fpr, tpr, _ = roc_curve(ground_truth, errors)
        # computes false positive rate and true positive rate at all thresholds
        roc_auc = auc(fpr, tpr)  #area under the roc curve
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{label} (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1,
            label="Random Classifier (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    plt.savefig("uwb_plot_3_roc_curves.png", bbox_inches="tight")
    plt.show()
    print("  Saved: uwb_plot_3_roc_curves.png")


# plot 4
def plot_location_errors(results: dict):

    loc_results = results["location_results"]
    locations = list(loc_results.keys())

    t_means = [loc_results[l]["transformer_mean_error"] for l in locations]
    l_means = [loc_results[l]["lstm_mean_error"] for l in locations]
    t_stds = [loc_results[l]["transformer_std_error"] for l in locations]
    l_stds = [loc_results[l]["lstm_std_error"] for l in locations]

    x = np.arange(len(locations))
    width = 0.35  #bar width

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("UWB Dataset — Mean Reconstruction Error per Location",
                 fontsize=15, fontweight="bold")

    ax.bar(x - width/2, t_means, width,
           color=TRANSFORMER_COLOR, alpha=0.85, label="Transformer")
    ax.bar(x + width/2, l_means, width,
           color=LSTM_COLOR, alpha=0.85, label="LSTM (Baseline)")
    # error bars omitted: lstm outlier std values would collapse the y-axis scale

    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("_", "\n") for l in locations], fontsize=10)
    ax.set_xlabel("Indoor Location")
    ax.set_ylabel("Mean Reconstruction Error (MSE)")
    ax.set_ylim(0, max(max(l_means), max(t_means)) * 1.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig("uwb_plot_4_location_errors.png", bbox_inches="tight")
    plt.show()
    print("  Saved: uwb_plot_4_location_errors.png")


# plot 5
def plot_location_auc(results: dict):

    loc_results = results["location_results"]
    locations = list(loc_results.keys())

    t_aucs = [loc_results[l]["transformer_roc_auc"] or 0.5 for l in locations]
    # transformer auc per location defaults to 0.5 if none
    l_aucs = [loc_results[l]["lstm_roc_auc"] or 0.5 for l in locations]
    # lstm auc per location

    x = np.arange(len(locations))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("UWB Dataset — Per-Location ROC-AUC",
                 fontsize=15, fontweight="bold")

    bars_t = ax.bar(x - width/2, t_aucs, width,
                    color=TRANSFORMER_COLOR, alpha=0.85, label="Transformer")
    bars_l = ax.bar(x + width/2, l_aucs, width,
                    color=LSTM_COLOR, alpha=0.85, label="LSTM (Baseline)")

    for bars in [bars_t, bars_l]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}",
                    ha="center", va="bottom", fontsize=8)

    ax.axhline(0.5, color="grey", linestyle=":", linewidth=1.5,
               label="Random baseline (AUC=0.5)")

    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("_", "\n") for l in locations], fontsize=10)
    ax.set_xlabel("Indoor Location")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0, 1.15)
    ax.legend()

    plt.tight_layout()
    plt.savefig("uwb_plot_5_location_auc.png", bbox_inches="tight")
    plt.show()
    print("  Saved: uwb_plot_5_location_auc.png")


# plot 6
def plot_feature_errors(results: dict):

    feature_errors = results["feature_errors"]
    features = list(feature_errors.keys())
    errors = list(feature_errors.values())

    norm_errors = np.array(errors) / max(errors)
    colors = plt.cm.RdYlGn_r(norm_errors)

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.suptitle("UWB Dataset — Per-Feature Reconstruction Error (Transformer)",
                 fontsize=15, fontweight="bold")

    bars = ax.bar(features, errors, color=colors, edgecolor="white", linewidth=0.8)

    for bar, val in zip(bars, errors):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(errors) * 0.01,
                f"{val:.5f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Feature")
    ax.set_ylabel("Mean Reconstruction Error (MSE)")
    ax.set_title("Higher error = more anomaly-discriminating signal property")
    plt.xticks(rotation=30, ha="right")
    # rotates feature names for readability

    plt.tight_layout()
    plt.savefig("uwb_plot_6_feature_errors.png", bbox_inches="tight")
    plt.show()
    print("  Saved: uwb_plot_6_feature_errors.png")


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
    fig.suptitle("UWB Dataset — Detection Performance: Transformer vs LSTM",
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
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.legend()
    ax.axhline(0.5, color="grey", linestyle=":", linewidth=1, alpha=0.5)
    # reference line at 0.5

    plt.tight_layout()
    plt.savefig("uwb_plot_7_metrics_comparison.png", bbox_inches="tight")
    plt.show()
    print("  Saved: uwb_plot_7_metrics_comparison.png")


# plot 8
def plot_latent_space(transformer, lstm, location_tensors):

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("UWB Dataset — PCA of Latent Space",
                 fontsize=15, fontweight="bold")

    models = [transformer, lstm]
    model_names = ["Transformer Autoencoder", "LSTM Autoencoder (Baseline)"]

    for ax, model, name in zip(axes, models, model_names):
        model.eval()
        all_latents = []
        all_labels = []

        with torch.no_grad():
            for location, tensor in location_tensors.items():
                latent = model.get_latent(tensor.to(device))
                # extracts bottleneck latent representation for this location
                latent_np = latent.cpu().numpy().reshape(len(tensor), -1)
                # flattens to 2d for pca
                all_latents.append(latent_np)
                all_labels.extend([location] * len(tensor))

        all_latents = np.vstack(all_latents)  # stacks all into single array
        all_labels = np.array(all_labels)  # converts to numpy

        pca = PCA(n_components=2)  # reduce to 2 dimensions
        latent_2d = pca.fit_transform(all_latents)
        var_exp = pca.explained_variance_ratio_
        # variance explained by each principal component

        for location, color in LOCATION_COLORS.items():
            mask = all_labels == location  # selects samples for this location
            ax.scatter(
                latent_2d[mask, 0], latent_2d[mask, 1],
                c=color, label=location, alpha=0.4, s=10
            )

        ax.set_title(name)
        ax.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({var_exp[1]*100:.1f}% variance)")
        ax.legend(title="Location", fontsize=8, markerscale=2)

    plt.tight_layout()
    plt.savefig("uwb_plot_8_latent_space.png", bbox_inches="tight")
    plt.show()
    print("  Saved: uwb_plot_8_latent_space.png")


if __name__ == "__main__":

    # loads data and models
    X_train, X_val, scaler, train_labels, val_labels, train_locs, val_locs = get_data()
    location_tensors, location_labels, _ = get_location_tensors()
    # loads all location tensors for latent space plot

    transformer = TransformerAutoencoder(num_features=NUM_FEATURES).to(device)
    transformer.load_state_dict(
        torch.load("uwb_transformer_autoencoder.pth", map_location=device)
    )  # loads uwb-trained transformer weights

    lstm = LSTMAutoencoder(num_features=NUM_FEATURES).to(device)
    lstm.load_state_dict(
        torch.load("uwb_lstm_autoencoder.pth", map_location=device)
    )  # loads uwb-trained lstm weights

    results = load_results()  # loads detection results from uwb_detection_results.json
    history = load_history()  # loads training history from uwb_training_history.json

    print("Generating UWB plots...\n")

    plot_training_curves(history)
    plot_error_distributions(results)
    plot_roc_curves(results)
    plot_location_errors(results)
    plot_location_auc(results)
    plot_feature_errors(results)
    plot_metrics_comparison(results)
    plot_latent_space(transformer, lstm, location_tensors)

    print("\nAll UWB plots saved successfully.")
