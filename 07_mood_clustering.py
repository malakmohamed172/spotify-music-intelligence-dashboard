import matplotlib
matplotlib.use("Agg")  # Save plots without opening GUI windows

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# =========================
# Paths
# =========================
DATA_PATH = Path("data/processed/spotify_cleaned.csv")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"
PROCESSED_DIR = Path("data/processed")

MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# Load Data
# =========================
print("Loading cleaned dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# =========================
# Mood Features
# =========================
# We use only audio features because mood should be based on sound characteristics.
mood_features = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_min",
]

X = df[mood_features].copy()

print("\nMood features:")
print(mood_features)

print("\nMissing values in mood features:")
print(X.isnull().sum())


# =========================
# Scale Features
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nScaled feature matrix shape:", X_scaled.shape)


# =========================
# Elbow Method
# =========================
print("\nRunning Elbow Method...")

k_values = range(2, 11)
inertias = []

for k in k_values:
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    print(f"k={k}, inertia={kmeans.inertia_:.2f}")

plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertias, marker="o")
plt.title("Elbow Method for Mood Clustering")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.tight_layout()

elbow_path = FIGURES_DIR / "18_mood_clustering_elbow.png"
plt.savefig(elbow_path, dpi=300)
plt.close()

print("\nElbow plot saved to:")
print(elbow_path)


# =========================
# Silhouette Scores
# =========================
# Silhouette can be slow on large data, so we use a sample.
print("\nCalculating silhouette scores on a sample...")

sample_size = min(3000, len(df))
sample_indices = np.random.RandomState(42).choice(
    len(df),
    size=sample_size,
    replace=False
)

X_sample_scaled = X_scaled[sample_indices]

silhouette_results = []

for k in k_values:
    kmeans_sample = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    sample_labels = kmeans_sample.fit_predict(X_sample_scaled)
    score = silhouette_score(X_sample_scaled, sample_labels)

    silhouette_results.append({
        "k": k,
        "silhouette_score": score
    })

    print(f"k={k}, silhouette_score={score:.4f}")

silhouette_df = pd.DataFrame(silhouette_results)

silhouette_results_path = REPORTS_DIR / "mood_clustering_silhouette_scores.csv"
silhouette_df.to_csv(silhouette_results_path, index=False)

plt.figure(figsize=(8, 5))
plt.plot(silhouette_df["k"], silhouette_df["silhouette_score"], marker="o")
plt.title("Silhouette Scores for Mood Clustering")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.tight_layout()

silhouette_plot_path = FIGURES_DIR / "19_mood_clustering_silhouette.png"
plt.savefig(silhouette_plot_path, dpi=300)
plt.close()

print("\nSilhouette scores saved to:")
print(silhouette_results_path)

print("\nSilhouette plot saved to:")
print(silhouette_plot_path)


# =========================
# Train Final KMeans Model
# =========================
# We choose 5 clusters for clear dashboard mood categories.
N_CLUSTERS = 5

print(f"\nTraining final KMeans model with k={N_CLUSTERS}...")

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=42,
    n_init=10
)

df["mood_cluster"] = kmeans.fit_predict(X_scaled)

print("KMeans model trained successfully.")


# =========================
# Cluster Centers in Original Scale
# =========================
centers_scaled = kmeans.cluster_centers_
centers_original = scaler.inverse_transform(centers_scaled)

centers_df = pd.DataFrame(
    centers_original,
    columns=mood_features
)

centers_df["mood_cluster"] = centers_df.index

print("\nCluster centers:")
print(centers_df)


# =========================
# Assign Human-Readable Mood Labels
# =========================
# We create mood labels based on cluster center characteristics.
# This is a heuristic for dashboard interpretation.

centers_for_labeling = centers_df.copy()

# Normalize selected values to 0-1 to create comparable mood scores
score_features = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "tempo",
    "loudness",
]

minmax = MinMaxScaler()
normalized_scores = pd.DataFrame(
    minmax.fit_transform(centers_for_labeling[score_features]),
    columns=score_features
)

normalized_scores["mood_cluster"] = centers_for_labeling["mood_cluster"]

# Create custom mood scores
normalized_scores["happy_dance_score"] = (
    normalized_scores["danceability"]
    + normalized_scores["energy"]
    + normalized_scores["valence"]
)

normalized_scores["chill_acoustic_score"] = (
    normalized_scores["acousticness"]
    + normalized_scores["valence"]
    + (1 - normalized_scores["energy"])
)

normalized_scores["sad_melancholic_score"] = (
    normalized_scores["acousticness"]
    + (1 - normalized_scores["valence"])
    + (1 - normalized_scores["energy"])
)

normalized_scores["energetic_party_score"] = (
    normalized_scores["energy"]
    + normalized_scores["danceability"]
    + normalized_scores["tempo"]
)

normalized_scores["dark_intense_score"] = (
    normalized_scores["energy"]
    + (1 - normalized_scores["valence"])
    + (1 - normalized_scores["acousticness"])
)

label_priority = [
    ("Happy / Dance", "happy_dance_score"),
    ("Chill / Acoustic", "chill_acoustic_score"),
    ("Sad / Melancholic", "sad_melancholic_score"),
    ("Energetic / Party", "energetic_party_score"),
    ("Dark / Intense", "dark_intense_score"),
]

available_clusters = set(normalized_scores["mood_cluster"].tolist())
cluster_to_mood = {}

for mood_label, score_col in label_priority:
    candidates = normalized_scores[
        normalized_scores["mood_cluster"].isin(available_clusters)
    ]

    best_cluster = int(
        candidates.sort_values(by=score_col, ascending=False).iloc[0]["mood_cluster"]
    )

    cluster_to_mood[best_cluster] = mood_label
    available_clusters.remove(best_cluster)

df["mood_label"] = df["mood_cluster"].map(cluster_to_mood)
centers_df["mood_label"] = centers_df["mood_cluster"].map(cluster_to_mood)

print("\nCluster to mood mapping:")
for cluster_id, mood_label in cluster_to_mood.items():
    print(f"Cluster {cluster_id}: {mood_label}")


# =========================
# Mood Distribution
# =========================
print("\nMood distribution:")
print(df["mood_label"].value_counts())

mood_distribution_path = REPORTS_DIR / "mood_distribution.csv"
df["mood_label"].value_counts().to_csv(mood_distribution_path)

print("\nMood distribution saved to:")
print(mood_distribution_path)


# =========================
# Save Cluster Centers
# =========================
cluster_centers_path = REPORTS_DIR / "mood_cluster_centers.csv"
centers_df.to_csv(cluster_centers_path, index=False)

print("\nMood cluster centers saved to:")
print(cluster_centers_path)


# =========================
# Plot Mood Distribution
# =========================
plt.figure(figsize=(10, 6))
sns.countplot(
    data=df,
    y="mood_label",
    order=df["mood_label"].value_counts().index
)
plt.title("Mood Cluster Distribution")
plt.xlabel("Number of Songs")
plt.ylabel("Mood")
plt.tight_layout()

mood_dist_plot_path = FIGURES_DIR / "20_mood_distribution.png"
plt.savefig(mood_dist_plot_path, dpi=300)
plt.close()

print("\nMood distribution plot saved to:")
print(mood_dist_plot_path)


# =========================
# Energy vs Valence Mood Scatter
# =========================
sample_df = df.sample(n=min(10000, len(df)), random_state=42)

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=sample_df,
    x="energy",
    y="valence",
    hue="mood_label",
    alpha=0.6
)
plt.title("Mood Clusters: Energy vs Valence")
plt.xlabel("Energy")
plt.ylabel("Valence")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()

scatter_path = FIGURES_DIR / "21_mood_energy_vs_valence.png"
plt.savefig(scatter_path, dpi=300)
plt.close()

print("\nMood scatter plot saved to:")
print(scatter_path)


# =========================
# Danceability vs Energy Mood Scatter
# =========================
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=sample_df,
    x="danceability",
    y="energy",
    hue="mood_label",
    alpha=0.6
)
plt.title("Mood Clusters: Danceability vs Energy")
plt.xlabel("Danceability")
plt.ylabel("Energy")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()

dance_energy_path = FIGURES_DIR / "22_mood_danceability_vs_energy.png"
plt.savefig(dance_energy_path, dpi=300)
plt.close()

print("\nMood danceability vs energy plot saved to:")
print(dance_energy_path)


# =========================
# Average Audio Features by Mood
# =========================
avg_features_by_mood = df.groupby("mood_label")[
    [
        "danceability",
        "energy",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
    ]
].mean()

avg_features_path = REPORTS_DIR / "average_audio_features_by_mood.csv"
avg_features_by_mood.to_csv(avg_features_path)

print("\nAverage audio features by mood saved to:")
print(avg_features_path)

avg_features_by_mood.T.plot(kind="bar", figsize=(12, 6))
plt.title("Average Audio Features by Mood")
plt.xlabel("Audio Feature")
plt.ylabel("Average Value")
plt.xticks(rotation=45)
plt.legend(title="Mood", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()

avg_features_plot_path = FIGURES_DIR / "23_average_audio_features_by_mood.png"
plt.savefig(avg_features_plot_path, dpi=300)
plt.close()

print("\nAverage audio features by mood plot saved to:")
print(avg_features_plot_path)


# =========================
# Save Clustered Dataset
# =========================
clustered_data_path = PROCESSED_DIR / "spotify_with_moods.csv"
df.to_csv(clustered_data_path, index=False)

print("\nClustered dataset saved to:")
print(clustered_data_path)


# =========================
# Save Model Artifacts
# =========================
mood_artifacts = {
    "scaler": scaler,
    "kmeans": kmeans,
    "mood_features": mood_features,
    "cluster_to_mood": cluster_to_mood,
    "cluster_centers": centers_df,
}

mood_artifacts_path = MODELS_DIR / "mood_clustering_artifacts.pkl"
joblib.dump(mood_artifacts, mood_artifacts_path)

print("\nMood clustering artifacts saved to:")
print(mood_artifacts_path)


# =========================
# Print Sample
# =========================
print("\nSample songs with mood labels:")
print(
    df[
        [
            "track_name",
            "artists",
            "track_genre",
            "popularity",
            "danceability",
            "energy",
            "valence",
            "mood_cluster",
            "mood_label",
        ]
    ].head(20)
)


print("\nMood clustering completed successfully.")