import matplotlib
matplotlib.use("Agg")  # Save plots without opening GUI windows

import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# =========================
# Paths
# =========================
DATA_PATH = Path("data/processed/spotify_cleaned.csv")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"

MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# Load Data
# =========================
print("Loading cleaned dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# =========================
# Select Features and Target
# =========================
target = "is_hit"

# Important:
# We do NOT use popularity or popularity_level as features
# because is_hit was created from popularity.
# Using them would cause data leakage.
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
# Train / Validation / Test Split
# =========================
# First split:
# 70% train
# 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second split:
# 15% validation
# 15% test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nSplit sizes:")
print("Train:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

print("\nTrain target distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nValidation target distribution:")
print(y_val.value_counts(normalize=True) * 100)

print("\nTest target distribution:")
print(y_test.value_counts(normalize=True) * 100)


# =========================
# Preprocessing
# =========================
numeric_features = [
    "duration_min",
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
]

categorical_features = [
    "explicit",
    "track_genre",
]

numeric_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)


# =========================
# Models
# =========================
models = {
    "logistic_regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


# =========================
# Evaluation Function
# =========================
def evaluate_model(model_name, pipeline, X_data, y_data, dataset_name):
    y_pred = pipeline.predict(X_data)

    if hasattr(pipeline.named_steps["model"], "predict_proba"):
        y_proba = pipeline.predict_proba(X_data)[:, 1]
        roc_auc = roc_auc_score(y_data, y_proba)
    else:
        roc_auc = None

    metrics = {
        "model": model_name,
        "dataset": dataset_name,
        "accuracy": accuracy_score(y_data, y_pred),
        "precision": precision_score(y_data, y_pred, zero_division=0),
        "recall": recall_score(y_data, y_pred, zero_division=0),
        "f1": f1_score(y_data, y_pred, zero_division=0),
        "roc_auc": roc_auc,
    }

    return metrics, y_pred


# =========================
# Train Models
# =========================
results = []
trained_pipelines = {}

for model_name, model in models.items():
    print("\n" + "=" * 60)
    print(f"Training model: {model_name}")
    print("=" * 60)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    trained_pipelines[model_name] = pipeline

    train_metrics, _ = evaluate_model(
        model_name,
        pipeline,
        X_train,
        y_train,
        "train"
    )

    val_metrics, val_pred = evaluate_model(
        model_name,
        pipeline,
        X_val,
        y_val,
        "validation"
    )

    results.append(train_metrics)
    results.append(val_metrics)

    print("\nValidation Metrics:")
    for key, value in val_metrics.items():
        print(f"{key}: {value}")

    print("\nValidation Classification Report:")
    print(classification_report(y_val, val_pred, zero_division=0))


# =========================
# Save Results
# =========================
results_df = pd.DataFrame(results)
results_path = REPORTS_DIR / "hit_prediction_model_results.csv"
results_df.to_csv(results_path, index=False)

print("\nModel results saved to:")
print(results_path)

print("\nResults:")
print(results_df)


# =========================
# Select Best Model Based on Validation F1
# =========================
validation_results = results_df[results_df["dataset"] == "validation"]
best_row = validation_results.sort_values(by="f1", ascending=False).iloc[0]

best_model_name = best_row["model"]
best_pipeline = trained_pipelines[best_model_name]

print("\nBest model based on validation F1:")
print(best_model_name)
print(best_row)


# =========================
# Final Test Evaluation
# =========================
test_metrics, test_pred = evaluate_model(
    best_model_name,
    best_pipeline,
    X_test,
    y_test,
    "test"
)

print("\nFinal Test Metrics:")
for key, value in test_metrics.items():
    print(f"{key}: {value}")

print("\nTest Classification Report:")
test_report = classification_report(y_test, test_pred, zero_division=0)
print(test_report)


# =========================
# Save Test Report
# =========================
test_report_path = REPORTS_DIR / "final_test_classification_report.txt"

with open(test_report_path, "w", encoding="utf-8") as f:
    f.write("Spotify Hit Song Prediction - Final Test Report\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Best model: {best_model_name}\n\n")
    f.write("Final Test Metrics:\n")
    for key, value in test_metrics.items():
        f.write(f"{key}: {value}\n")
    f.write("\nClassification Report:\n")
    f.write(test_report)

print("\nFinal test report saved to:")
print(test_report_path)


# =========================
# Confusion Matrix
# =========================
cm = confusion_matrix(y_test, test_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Hit", "Hit"]
)

disp.plot(values_format="d")
plt.title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()

confusion_matrix_path = FIGURES_DIR / "13_hit_prediction_confusion_matrix.png"
plt.savefig(confusion_matrix_path, dpi=300)
plt.close()

print("\nConfusion matrix saved to:")
print(confusion_matrix_path)


# =========================
# Save Best Model
# =========================
best_model_path = MODELS_DIR / "hit_song_prediction_model.pkl"

joblib.dump(best_pipeline, best_model_path)

print("\nBest model saved to:")
print(best_model_path)


# =========================
# Save Feature List
# =========================
feature_list_path = MODELS_DIR / "hit_prediction_features.pkl"

joblib.dump(features, feature_list_path)

print("\nFeature list saved to:")
print(feature_list_path)

print("\nTraining completed successfully.")