import matplotlib
matplotlib.use("Agg")  # Save plots without opening GUI windows

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
    auc,
)


# =========================
# Paths
# =========================
DATA_PATH = Path("data/processed/spotify_cleaned.csv")
MODEL_PATH = Path("models/hit_song_prediction_model.pkl")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"

MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# Load Data and Model
# =========================
print("Loading cleaned dataset...")
df = pd.read_csv(DATA_PATH)

print("Loading trained model...")
model = joblib.load(MODEL_PATH)

print("Dataset shape:", df.shape)


# =========================
# Features and Target
# =========================
target = "is_hit"

features = [
    "duration_min",
    "explicit",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature",
    "track_genre",
]

X = df[features]
y = df[target]

print("\nTarget distribution:")
print(y.value_counts())

print("\nTarget percentage:")
print(y.value_counts(normalize=True) * 100)


# =========================
# Recreate Same Train / Validation / Test Split
# =========================
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nSplit sizes:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# =========================
# Get Probabilities
# =========================
print("\nGetting prediction probabilities...")

val_proba = model.predict_proba(X_val)[:, 1]
test_proba = model.predict_proba(X_test)[:, 1]

print("Validation probability sample:")
print(val_proba[:10])


# =========================
# Threshold Search on Validation Set
# =========================
thresholds = np.arange(0.01, 0.99, 0.01)

threshold_results = []

for threshold in thresholds:
    val_pred = (val_proba >= threshold).astype(int)

    accuracy = accuracy_score(y_val, val_pred)
    precision = precision_score(y_val, val_pred, zero_division=0)
    recall = recall_score(y_val, val_pred, zero_division=0)
    f1 = f1_score(y_val, val_pred, zero_division=0)

    threshold_results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })

threshold_results_df = pd.DataFrame(threshold_results)

threshold_results_path = REPORTS_DIR / "threshold_tuning_results.csv"
threshold_results_df.to_csv(threshold_results_path, index=False)

print("\nThreshold tuning results saved to:")
print(threshold_results_path)


# =========================
# Best Threshold by F1
# =========================
best_row = threshold_results_df.sort_values(by="f1", ascending=False).iloc[0]

best_threshold = float(best_row["threshold"])

print("\nBest threshold based on validation F1:")
print(best_row)


# =========================
# Optional Business Threshold
# =========================
# Sometimes we want a more balanced threshold with better precision.
# This selects the best F1 among thresholds where precision >= 0.20 if possible.
business_candidates = threshold_results_df[threshold_results_df["precision"] >= 0.20]

if len(business_candidates) > 0:
    business_best_row = business_candidates.sort_values(by="f1", ascending=False).iloc[0]
    business_threshold = float(business_best_row["threshold"])

    print("\nBest business threshold with precision >= 0.20:")
    print(business_best_row)
else:
    business_threshold = best_threshold
    business_best_row = best_row

    print("\nNo threshold found with precision >= 0.20")
    print("Using best F1 threshold instead.")


# =========================
# Evaluate Final Threshold on Test Set
# =========================
selected_threshold = business_threshold

print("\nSelected threshold for final test:")
print(selected_threshold)

test_pred = (test_proba >= selected_threshold).astype(int)

test_metrics = {
    "threshold": selected_threshold,
    "accuracy": accuracy_score(y_test, test_pred),
    "precision": precision_score(y_test, test_pred, zero_division=0),
    "recall": recall_score(y_test, test_pred, zero_division=0),
    "f1": f1_score(y_test, test_pred, zero_division=0),
    "roc_auc": roc_auc_score(y_test, test_proba),
}

print("\nFinal Test Metrics After Threshold Tuning:")
for key, value in test_metrics.items():
    print(f"{key}: {value}")

print("\nFinal Test Classification Report:")
test_report = classification_report(y_test, test_pred, zero_division=0)
print(test_report)


# =========================
# Save Final Threshold
# =========================
threshold_path = MODELS_DIR / "hit_prediction_threshold.pkl"
joblib.dump(selected_threshold, threshold_path)

print("\nSelected threshold saved to:")
print(threshold_path)


# =========================
# Save Final Report
# =========================
final_report_path = REPORTS_DIR / "final_threshold_tuned_test_report.txt"

with open(final_report_path, "w", encoding="utf-8") as f:
    f.write("Spotify Hit Song Prediction - Threshold Tuned Final Report\n")
    f.write("=" * 70 + "\n\n")

    f.write("Best threshold based on validation F1:\n")
    f.write(str(best_row))
    f.write("\n\n")

    f.write("Selected business threshold:\n")
    f.write(str(business_best_row))
    f.write("\n\n")

    f.write("Final Test Metrics:\n")
    for key, value in test_metrics.items():
        f.write(f"{key}: {value}\n")

    f.write("\nClassification Report:\n")
    f.write(test_report)

print("\nFinal threshold tuned report saved to:")
print(final_report_path)


# =========================
# Plot Threshold vs Metrics
# =========================
plt.figure(figsize=(10, 6))
plt.plot(threshold_results_df["threshold"], threshold_results_df["precision"], label="Precision")
plt.plot(threshold_results_df["threshold"], threshold_results_df["recall"], label="Recall")
plt.plot(threshold_results_df["threshold"], threshold_results_df["f1"], label="F1")
plt.axvline(selected_threshold, linestyle="--", label=f"Selected threshold = {selected_threshold:.2f}")
plt.title("Threshold Tuning: Precision, Recall, F1")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.legend()
plt.tight_layout()

threshold_plot_path = FIGURES_DIR / "14_threshold_tuning_metrics.png"
plt.savefig(threshold_plot_path, dpi=300)
plt.close()

print("\nThreshold tuning plot saved to:")
print(threshold_plot_path)


# =========================
# Confusion Matrix After Threshold Tuning
# =========================
cm = confusion_matrix(y_test, test_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Hit", "Hit"]
)

disp.plot(values_format="d")
plt.title(f"Confusion Matrix After Threshold Tuning - Threshold {selected_threshold:.2f}")
plt.tight_layout()

cm_path = FIGURES_DIR / "15_threshold_tuned_confusion_matrix.png"
plt.savefig(cm_path, dpi=300)
plt.close()

print("\nThreshold tuned confusion matrix saved to:")
print(cm_path)


# =========================
# Precision-Recall Curve
# =========================
precision_values, recall_values, pr_thresholds = precision_recall_curve(y_test, test_proba)
pr_auc = auc(recall_values, precision_values)

plt.figure(figsize=(8, 6))
plt.plot(recall_values, precision_values, label=f"PR AUC = {pr_auc:.3f}")
plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.tight_layout()

pr_curve_path = FIGURES_DIR / "16_precision_recall_curve.png"
plt.savefig(pr_curve_path, dpi=300)
plt.close()

print("\nPrecision-Recall curve saved to:")
print(pr_curve_path)


# =========================
# ROC Curve
# =========================
fpr, tpr, roc_thresholds = roc_curve(y_test, test_proba)
roc_auc = roc_auc_score(y_test, test_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guess")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()

roc_curve_path = FIGURES_DIR / "17_roc_curve.png"
plt.savefig(roc_curve_path, dpi=300)
plt.close()

print("\nROC curve saved to:")
print(roc_curve_path)


print("\nThreshold tuning completed successfully.")