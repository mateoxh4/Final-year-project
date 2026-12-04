import torch
import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
import json

from model import TransformerAutoencoder, LSTMAutoencoder
from main_uwb import get_data, get_location_tensors, FEATURE_COLS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_FEATURES = len(FEATURE_COLS)


def compute_reconstruction_errors(model: torch.nn.Module, data: torch.Tensor) -> np.ndarray:
    # passes data through the trained model and returns per-sample mse reconstruction error

    model.eval()  # sets model to evaluation mode disables dropout
    with torch.no_grad():  # disables gradient computation
        reconstructed = model(data.to(device))  # reconstructs input using trained model
        errors = torch.mean((data.to(device) - reconstructed) ** 2, dim=1)
        # squared difference per feature averaged
    return errors.cpu().numpy()


def compute_threshold(errors: np.ndarray, method: str = "3sigma") -> float:
    # computes the anomaly detection threshold from training reconstruction errors
    # only training (los) errors are used to avoid data leakage from validation set

    if method == "3sigma":
        return float(errors.mean() + 3 * errors.std())
        # 3-sigma rule: flags samples more than 3 standard deviations above the mean
    elif method == "percentile":
        return float(np.percentile(errors, 99))
        # 99th percentile: flags the top 1% of errors as anomalous
    else:
        raise ValueError(f"Unknown threshold method: {method}")


def detect_anomalies(errors: np.ndarray, threshold: float) -> np.ndarray:
    # applies threshold to label each sample as normal (0) or anomalous (1)
    return (errors > threshold).astype(int)
    # returns integer array matching ground truth label format


def evaluate_predictions(true_labels: np.ndarray, pred_labels: np.ndarray, errors: np.ndarray) -> dict:
    # computes full evaluation metrics given ground truth and predicted labels

    tn, fp, fn, tp = confusion_matrix(true_labels, pred_labels, labels=[0, 1]).ravel()
    # unpacks the 2x2 confusion matrix into its four cells

    metrics = {
        "precision": float(precision_score(true_labels, pred_labels, zero_division=0)),
        # fraction of flagged packets that are genuinely nlos anomalies
        "recall": float(recall_score(true_labels, pred_labels, zero_division=0)),
        # fraction of actual nlos anomalies successfully detected
        "f1_score": float(f1_score(true_labels, pred_labels, zero_division=0)),
        # harmonic mean of precision and recall
        "roc_auc": float(roc_auc_score(true_labels, errors)),
        # area under roc curve
        "true_positives": int(tp),  # nlos samples correctly flagged
        "true_negatives": int(tn),  # los samples correctly classified
        "false_positives": int(fp),  # los samples incorrectly flagged
        "false_negatives": int(fn),  # nlos samples missed
        "total_anomalies": int(pred_labels.sum()),  # total flagged as anomalous
        "anomaly_rate_pct": float(pred_labels.mean() * 100),  #percentage flagged
    }
    return metrics


def print_metrics(name: str, metrics: dict):
    # prints a formatted summary of evaluation metrics for a given model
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
    X_train, X_val, scaler, train_labels, val_labels, train_locs, val_locs = get_data()
    # loads preprocessed uwb data with explicit binary labels and location strings

    # filters training data to los samples only for threshold computation
    los_mask = train_labels == 0  # boolean mask for los training samples
    X_train_los = X_train[los_mask]  # los-only training features for threshold

    all_data = torch.cat([X_train, X_val], dim=0)
    # concatenates all data for full-dataset error computation
    all_labels = np.concatenate([train_labels, val_labels])
    # concatenates binary ground truth labels for full dataset evaluation

    location_tensors, location_labels, _ = get_location_tensors()
    # loads each location as a separate tensor for per-location analysis

    # loads models
    transformer = TransformerAutoencoder(num_features=NUM_FEATURES).to(device)
    # creates transformer with 14 features to match uwb training configuration
    transformer.load_state_dict(
        torch.load("uwb_transformer_autoencoder.pth", map_location=device)
    )  # loads uwb-trained transformer weights

    lstm = LSTMAutoencoder(num_features=NUM_FEATURES).to(device)
    # creates lstm with 14 features to match uwb training configuration
    lstm.load_state_dict(
        torch.load("uwb_lstm_autoencoder.pth", map_location=device)
    )  # loads uwb-trained lstm weights

    print("UWB models loaded successfully.")

    # computes reconstruction errors
    t_errors = compute_reconstruction_errors(transformer, all_data)
    # transformer reconstruction errors
    l_errors = compute_reconstruction_errors(lstm, all_data)
    # lstm reconstruction errors

    # computes thresholds from los training errors only
    t_train_errors = compute_reconstruction_errors(transformer, X_train_los)
    # transformer errors on los-only training samples
    l_train_errors = compute_reconstruction_errors(lstm, X_train_los)
    # lstm errors on los-only training samples

    t_threshold = compute_threshold(t_train_errors, method="3sigma")
    # 3-sigma threshold derived from normal training errors only
    l_threshold = compute_threshold(l_train_errors, method="3sigma")

    print(f"\n  Transformer threshold : {t_threshold:.6f}")
    print(f"  LSTM threshold        : {l_threshold:.6f}")

    # detects anomalies
    t_preds = detect_anomalies(t_errors, t_threshold)
    # binary anomaly predictions from transformer
    l_preds = detect_anomalies(l_errors, l_threshold)
    # binary anomaly predictions from lstm

    # overall metrics
    print(f"\n{'='*60}")
    print("  OVERALL DETECTION METRICS — UWB DATASET")
    print(f"{'='*60}")

    t_metrics = evaluate_predictions(all_labels, t_preds, t_errors)
    # full evaluation metrics for transformer using explicit ground truth labels
    l_metrics = evaluate_predictions(all_labels, l_preds, l_errors)
    # full evaluation metrics for lstm

    print_metrics("Transformer Autoencoder", t_metrics)
    print_metrics("LSTM Autoencoder (Baseline)", l_metrics)

    # per-location breakdown
    print(f"\n{'='*60}")
    print("  PER-LOCATION BREAKDOWN")
    print(f"{'='*60}")

    location_results = {}  # empty dictionary to store per-location results

    for location, tensor in location_tensors.items():  # loops through each location
        t_errs = compute_reconstruction_errors(transformer, tensor)
        # transformer errors for this location only
        l_errs = compute_reconstruction_errors(lstm, tensor)
        # lstm errors for this location only

        t_loc_preds = detect_anomalies(t_errs, t_threshold)
        # anomaly predictions for this location using transformer
        l_loc_preds = detect_anomalies(l_errs, l_threshold)
        # anomaly predictions for this location using lstm

        loc_true = location_labels[location]
        # explicit ground truth labels for this location (0=los, 1=nlos)

        nlos_count = loc_true.sum()   # nr of nlos samples in this location
        los_count = len(loc_true) - nlos_count  # nr of los samples

        print(f"\n  Location: {location}")
        print(f"    LOS samples: {los_count}  |  NLOS samples: {nlos_count}")
        print(f"    Mean recon error — Transformer : {t_errs.mean():.6f} ± {t_errs.std():.6f}")
        print(f"    Mean recon error — LSTM        : {l_errs.mean():.6f} ± {l_errs.std():.6f}")

        # computes per-location metrics only if both classes are present
        if nlos_count > 0 and los_count > 0:  # checks both classes exist for metrics
            t_loc_auc = roc_auc_score(loc_true, t_errs)  # transformer roc-auc
            l_loc_auc = roc_auc_score(loc_true, l_errs)  # lstm roc-auc
            print(f"    ROC-AUC — Transformer : {t_loc_auc:.4f}")
            print(f"    ROC-AUC — LSTM        : {l_loc_auc:.4f}")
        else:
            t_loc_auc = None  # cannot compute roc-auc with single class
            l_loc_auc = None

        print(f"    Flagged — Transformer : {t_loc_preds.sum()} / {len(t_loc_preds)} "
              f"({t_loc_preds.mean()*100:.1f}%)")
        print(f"    Flagged — LSTM        : {l_loc_preds.sum()} / {len(l_loc_preds)} "
              f"({l_loc_preds.mean()*100:.1f}%)")

        location_results[location] = {
            "los_count": int(los_count),  # number of los samples
            "nlos_count": int(nlos_count),  # number of nlos samples
            "transformer_mean_error": float(t_errs.mean()),  # mean transformer error
            "transformer_std_error": float(t_errs.std()),  # std transformer error
            "transformer_roc_auc": float(t_loc_auc) if t_loc_auc else None,
            "transformer_flagged": int(t_loc_preds.sum()),  # packets flagged by transformer
            "transformer_flagged_pct": float(t_loc_preds.mean() * 100),
            "lstm_mean_error": float(l_errs.mean()),  # mean lstm error
            "lstm_std_error": float(l_errs.std()),  # std lstm error
            "lstm_roc_auc": float(l_loc_auc) if l_loc_auc else None,
            "lstm_flagged": int(l_loc_preds.sum()),  # packets flagged by lstm
            "lstm_flagged_pct": float(l_loc_preds.mean() * 100),
        }

    # per-feature reconstruction error
    print(f"\n{'='*60}")
    print("  PER-FEATURE RECONSTRUCTION ERROR (Transformer)")
    print(f"{'='*60}")

    transformer.eval()  # sets transformer to evaluation mode
    with torch.no_grad():  # disables gradient computation
        all_reconstructed = transformer(all_data.to(device))  # reconstructs all samples
        feature_errors = ((all_data.to(device) - all_reconstructed) ** 2).cpu().numpy()
        # computes squared error per feature for all samples

    for i, fname in enumerate(FEATURE_COLS):  # loops through each of the 14 features
        print(f"    {fname:15s}: mean error = {feature_errors[:, i].mean():.6f}")
        # prints the real feature name and its mean error

    # saves results
    results = {
        "dataset": "UWB LOS/NLOS",  # identifies which dataset these results are for
        "num_features": NUM_FEATURES,  # 14 features used
        "total_samples": len(all_labels),  # total samples evaluated
        "transformer_threshold": t_threshold,  # transformer detection threshold
        "lstm_threshold": l_threshold,  # lstm detection threshold
        "transformer_metrics": t_metrics,  # full transformer metrics
        "lstm_metrics": l_metrics,  # full lstm metrics
        "location_results": location_results,  # per-location breakdown
        "feature_errors": {
            FEATURE_COLS[i]: float(feature_errors[:, i].mean())
            for i in range(NUM_FEATURES)
        },  # per-feature mean reconstruction error with real feature names
        "transformer_errors": t_errors.tolist(),  # all transformer errors
        "lstm_errors": l_errors.tolist(),  # all lstm errors
        "ground_truth": all_labels.tolist(),  # explicit binary ground truth
    }

    with open("uwb_detection_results.json", "w") as f:  # opens output file
        json.dump(results, f, indent=2)  # saves as formatted json

    print(f"\n  Results saved to uwb_detection_results.json")

    # h2h summary
    print(f"\n{'='*60}")
    print("  HEAD-TO-HEAD SUMMARY — UWB DATASET")
    print(f"{'='*60}")
    print(f"  {'Metric':<20} {'Transformer':>15} {'LSTM':>15}")
    print(f"  {'-'*50}")
    for key in ["precision", "recall", "f1_score", "roc_auc"]:
        print(f"  {key:<20} {t_metrics[key]:>15.4f} {l_metrics[key]:>15.4f}")
        # prints each metric for both models side by side
    print(f"  {'anomaly_rate_pct':<20} {t_metrics['anomaly_rate_pct']:>14.2f}% "
          f"{l_metrics['anomaly_rate_pct']:>14.2f}%")

# fix missing import
from sklearn.metrics import roc_auc_score  #imported again at bottom for use inside the loop
