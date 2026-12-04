import torch
import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import json

from model import TransformerAutoencoder, LSTMAutoencoder
from main import get_data, get_scenario_tensors

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_reconstruction_errors(model: torch.nn.Module, data: torch.Tensor) -> np.ndarray:
    # passes data through the trained model and returns per-sample mse reconstruction error
    model.eval()
    with torch.no_grad():  # disables gradient computation
        reconstructed = model(data.to(device))  # passes all data through the model
        errors = torch.mean((data.to(device) - reconstructed) ** 2, dim=1)
        # squared diff between original and reconstructed features
        # takes the mean across the 7 features to get one error value per sample
    return errors.cpu().numpy()


def compute_threshold(errors: np.ndarray, method: str = "3sigma") -> float:
    # computes the anomaly detection threshold from reconstruction errors on training data
    if method == "3sigma":
        return float(errors.mean() + 3 * errors.std())
    # 3sigma flags samples more than 3 standard deviations above the mean error
    elif method == "percentile":
        return float(np.percentile(errors, 99))
    # 99th percentile flags the top 1% of errors as anomalous
    else:
        raise ValueError(f"Unknown threshold method: {method}")  # unrecognised methods


def detect_anomalies(errors: np.ndarray, threshold: float):
    # applies the threshold label each sample as normal/anomalous 0/1
    return (errors > threshold).astype(int)
    # compares each error value to the threshold converts boolean result to int labels


def evaluate_predictions(true_labels: np.ndarray, pred_labels: np.ndarray, errors: np.ndarray) -> dict:
    # full set of evaluation metrics given ground truth and predicted labels
    # nlos = anomaly = 1    los = normal = 0
    tn, fp, fn, tp = confusion_matrix(true_labels, pred_labels, labels=[0, 1]).ravel()
    # 2x2 confusion matrix

    metrics = {
        "precision": float(precision_score(true_labels, pred_labels, zero_division=0)),
        # flagged samples that are anomalous
        "recall": float(recall_score(true_labels, pred_labels, zero_division=0)),
        # actual anomalies that were successfully detected
        "f1_score": float(f1_score(true_labels, pred_labels, zero_division=0)),
        # harmonic mean of precision and recall
        "roc_auc": float(roc_auc_score(true_labels, errors)),
        # area under the roc curve
        "true_positives": int(tp),
        # anomalous samples correctly flagged as anomalous
        "true_negatives": int(tn),
        # normal samples correctly classified as normal
        "false_positives": int(fp),
        # normal samples incorrectly flagged as anomalous
        "false_negatives": int(fn),
        # anomalous samples incorrectly classified as normal
        "total_anomalies": int(pred_labels.sum()),
        "anomaly_rate_pct": float(pred_labels.mean() * 100),
    }
    return metrics


def build_ground_truth(labels: np.ndarray) -> np.ndarray:
    # converts scenario string labels into binary ground truth values
    return np.array([1 if "NLOS" in s else 0 for s in labels])
    # loops through each label 1 if nlos is in the scenario name else 0


def print_metrics(name: str, metrics: dict):
    print(f"\n  ── {name} ──")
    print(f"    Precision      : {metrics['precision']:.4f}")
    print(f"    Recall         : {metrics['recall']:.4f}")
    print(f"    F1 Score       : {metrics['f1_score']:.4f}")
    print(f"    ROC-AUC        : {metrics['roc_auc']:.4f}")
    print(f"    True Positives : {metrics['true_positives']}")
    print(f"    True Negatives : {metrics['true_negatives']}")
    print(f"    False Positives: {metrics['false_positives']}")
    print(f"    False Negatives: {metrics['false_negatives']}")
    print(f"    Anomaly Rate   : {metrics['anomaly_rate_pct']:.2f}%")


if __name__ == "__main__":

    # loads data
    X_train, X_val, scaler, train_labels, val_labels = get_data()
    # calls the preprocessing pipeline
    all_data = torch.cat([X_train, X_val], dim=0)
    # concatenates trn and val tensors
    all_labels = np.concatenate([train_labels, val_labels])
    # concatenates the scenario label arrays

    # ground truth nlos = anomaly (1), los = normal (0)
    ground_truth = build_ground_truth(all_labels)

    scenario_tensors, _ = get_scenario_tensors()
    # loads each scenario

    # loads models
    transformer = TransformerAutoencoder().to(device)
    transformer.load_state_dict(torch.load("transformer_autoencoder.pth", map_location=device))

    lstm = LSTMAutoencoder().to(device)
    lstm.load_state_dict(torch.load("lstm_autoencoder.pth", map_location=device))

    print("Models loaded successfully.")

    # computes reconstruction errors
    t_errors = compute_reconstruction_errors(transformer, all_data)
    l_errors = compute_reconstruction_errors(lstm, all_data)

    # computes thresholds
    # uses training errors only to set the threshold
    t_train_errors = compute_reconstruction_errors(transformer, X_train)
    l_train_errors = compute_reconstruction_errors(lstm, X_train)

    t_threshold = compute_threshold(t_train_errors, method="3sigma")
    l_threshold = compute_threshold(l_train_errors, method="3sigma")

    print(f"\n  Transformer threshold : {t_threshold:.6f}")
    print(f"  LSTM threshold        : {l_threshold:.6f}")

    # detects anomalies
    t_preds = detect_anomalies(t_errors, t_threshold)
    l_preds = detect_anomalies(l_errors, l_threshold)

    # overall metrics
    print(f"\n{'='*60}")
    print("  OVERALL DETECTION METRICS")
    print(f"{'='*60}")

    t_metrics = evaluate_predictions(ground_truth, t_preds, t_errors)
    l_metrics = evaluate_predictions(ground_truth, l_preds, l_errors)

    print_metrics("Transformer Autoencoder", t_metrics)
    print_metrics("LSTM Autoencoder (Baseline)", l_metrics)

    # per-scenario breakdown
    print(f"\n{'='*60}")
    print("  PER-SCENARIO BREAKDOWN")
    print(f"{'='*60}")

    scenario_results = {}  # empty dictionary to store results

    for scenario, tensor in scenario_tensors.items():
        # loops through each scenario and its feature tensor
        # computes reconstruction error
        t_errs = compute_reconstruction_errors(transformer, tensor)
        l_errs = compute_reconstruction_errors(lstm, tensor)

        # applies the threshold to get anomaly predictions
        t_scenario_preds = detect_anomalies(t_errs, t_threshold)
        l_scenario_preds = detect_anomalies(l_errs, l_threshold)

        is_anomaly_scenario = "NLOS" in scenario
        # determines if this scenario is considered anomalous based on its name

        print(f"\n  Scenario: {scenario}  "
              f"({'anomalous' if is_anomaly_scenario else 'normal'})")
        print(f"    Mean recon error — Transformer : {t_errs.mean():.6f}  "
              f"± {t_errs.std():.6f}")
        print(f"    Mean recon error — LSTM        : {l_errs.mean():.6f}  "
              f"± {l_errs.std():.6f}")
        print(f"    Flagged as anomaly — Transformer : "
              f"{t_scenario_preds.sum()} / {len(t_scenario_preds)} packets "
              f"({t_scenario_preds.mean()*100:.1f}%)")
        print(f"    Flagged as anomaly — LSTM        : "
              f"{l_scenario_preds.sum()} / {len(l_scenario_preds)} packets "
              f"({l_scenario_preds.mean()*100:.1f}%)")

        scenario_results[scenario] = {
            "is_anomaly_scenario": is_anomaly_scenario,
            "transformer_mean_error": float(t_errs.mean()),
            "transformer_std_error": float(t_errs.std()),
            "transformer_flagged": int(t_scenario_preds.sum()),
            "transformer_flagged_pct": float(t_scenario_preds.mean() * 100),
            "lstm_mean_error": float(l_errs.mean()),
            "lstm_std_error": float(l_errs.std()),
            "lstm_flagged": int(l_scenario_preds.sum()),
            "lstm_flagged_pct": float(l_scenario_preds.mean() * 100),
        }

    # per-feature contribution
    print(f"\n{'='*60}")
    print("  PER-FEATURE RECONSTRUCTION ERROR (Transformer)")
    print(f"{'='*60}")

    transformer.eval()
    with torch.no_grad():
        all_reconstructed = transformer(all_data.to(device))
        # reconstructs all samples using the transformer
        feature_errors = ((all_data.to(device) - all_reconstructed) ** 2).cpu().numpy()
        # computes squared error for each feature of each sample

    feature_names = [f"feature_{i+1}" for i in range(7)]
    # creates a list of feature names for display
    for i, fname in enumerate(feature_names):  # loops through each feature
        print(f"    {fname}: mean error = {feature_errors[:, i].mean():.6f}")

    # saves results
    results = {
        "transformer_threshold": t_threshold,
        "lstm_threshold": l_threshold,
        "transformer_metrics": t_metrics,
        "lstm_metrics": l_metrics,
        "scenario_results": scenario_results,
        "feature_errors": {
            feature_names[i]: float(feature_errors[:, i].mean())
            for i in range(7)
        },  # mean reconstruction error per feature stored as a dictionary
        "transformer_errors": t_errors.tolist(),
        "lstm_errors": l_errors.tolist(),
        "ground_truth": ground_truth.tolist(),
    }

    with open("detection_results.json", "w") as f:  # opens the output file
        json.dump(results, f, indent=2)  # writes all results as formatted json

    print(f"\n  Results saved to detection_results.json")

    # h2h summary
    print(f"\n{'='*60}")
    print("  HEAD-TO-HEAD SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Metric':<20} {'Transformer':>15} {'LSTM':>15}")
    print(f"  {'-'*50}")
    for key in ["precision", "recall", "f1_score", "roc_auc"]:
        print(f"  {key:<20} {t_metrics[key]:>15.4f} {l_metrics[key]:>15.4f}")
    print(f"  {'anomaly_rate_pct':<20} {t_metrics['anomaly_rate_pct']:>14.2f}% "
          f"{l_metrics['anomaly_rate_pct']:>14.2f}%")
