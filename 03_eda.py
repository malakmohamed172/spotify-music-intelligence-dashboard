import matplotlib
matplotlib.use("Agg")  # Fix Tcl/Tk error on Windows by saving plots without opening windows

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# =========================
# Paths
# =========================
DATA_PATH = Path("data/processed/spotify_cleaned.csv")

REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"

REPORTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# Load Data
# =========================
print("Loading cleaned dataset...")

df = pd.read_csv(DATA_PATH)

print("\nDataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())


# =========================
# EDA Summary Text File
# =========================
summary_path = REPORTS_DIR / "eda_summary.txt"

with open(summary_path, "w", encoding="utf-8") as f:
    f.write("Spotify Music Intelligence - EDA Summary\n")
    f.write("=" * 50 + "\n\n")

    f.write(f"Dataset shape: {df.shape}\n\n")

    f.write("Columns:\n")
    f.write(str(df.columns.tolist()))
    f.write("\n\n")

    f.write("Missing values:\n")
    f.write(str(df.isnull().sum()))
    f.write("\n\n")

    f.write("Hit song distribution:\n")
    f.write(str(df["is_hit"].value_counts()))
    f.write("\n\n")

    f.write("Hit song percentage:\n")
    f.write(str(df["is_hit"].value_counts(normalize=True) * 100))
    f.write("\n\n")

    f.write("Popularity level distribution:\n")
    f.write(str(df["popularity_level"].value_counts()))
    f.write("\n\n")

    f.write("Top 20 genres by count:\n")
    f.write(str(df["track_genre"].value_counts().head(20)))
    f.write("\n\n")

    f.write("Top 20 genres by average popularity:\n")
    f.write(str(df.groupby("track_genre")["popularity"].mean().sort_values(ascending=False).head(20)))
    f.write("\n\n")

print(f"\nEDA summary saved to: {summary_path}")


# =========================
# Plot Settings
# =========================
sns.set_theme(style="whitegrid")


# =========================
# 1. Popularity Distribution
# =========================
plt.figure(figsize=(10, 6))
sns.histplot(df["popularity"], bins=30, kde=True)
plt.title("Popularity Distribution")
plt.xlabel("Popularity")
plt.ylabel("Number of Songs")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "01_popularity_distribution.png", dpi=300)
plt.close()


# =========================
# 2. Hit vs Not Hit Distribution
# =========================
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="is_hit")
plt.title("Hit vs Not Hit Songs")
plt.xlabel("Is Hit Song")
plt.ylabel("Count")
plt.xticks([0, 1], ["Not Hit", "Hit"])
plt.tight_layout()
plt.savefig(FIGURES_DIR / "02_hit_distribution.png", dpi=300)
plt.close()


# =========================
# 3. Popularity Level Distribution
# =========================
plt.figure(figsize=(7, 5))
popularity_order = ["Low", "Medium", "High"]
sns.countplot(data=df, x="popularity_level", order=popularity_order)
plt.title("Popularity Level Distribution")
plt.xlabel("Popularity Level")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "03_popularity_level_distribution.png", dpi=300)
plt.close()


# =========================
# 4. Top 20 Genres by Count
# =========================
top_genres = df["track_genre"].value_counts().head(20)

plt.figure(figsize=(12, 7))
sns.barplot(x=top_genres.values, y=top_genres.index)
plt.title("Top 20 Genres by Number of Songs")
plt.xlabel("Number of Songs")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "04_top_20_genres_count.png", dpi=300)
plt.close()


# =========================
# 5. Top 20 Genres by Average Popularity
# =========================
genre_popularity = (
    df.groupby("track_genre")["popularity"]
    .mean()
    .sort_values(ascending=False)
    .head(20)
)

plt.figure(figsize=(12, 7))
sns.barplot(x=genre_popularity.values, y=genre_popularity.index)
plt.title("Top 20 Genres by Average Popularity")
plt.xlabel("Average Popularity")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "05_top_20_genres_avg_popularity.png", dpi=300)
plt.close()


# =========================
# 6. Explicit vs Popularity
# =========================
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="explicit", y="popularity")
plt.title("Popularity by Explicit Content")
plt.xlabel("Explicit")
plt.ylabel("Popularity")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "06_explicit_vs_popularity.png", dpi=300)
plt.close()


# =========================
# 7. Audio Feature Correlation Heatmap
# =========================
audio_features = [
    "popularity",
    "duration_min",
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

corr = df[audio_features].corr()

plt.figure(figsize=(12, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap of Audio Features")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "07_audio_features_correlation.png", dpi=300)
plt.close()


# =========================
# 8. Energy vs Valence
# =========================
sample_size = min(10000, len(df))
sample_df = df.sample(n=sample_size, random_state=42)

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=sample_df,
    x="energy",
    y="valence",
    hue="popularity_level",
    alpha=0.6
)
plt.title("Energy vs Valence by Popularity Level")
plt.xlabel("Energy")
plt.ylabel("Valence")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "08_energy_vs_valence.png", dpi=300)
plt.close()


# =========================
# 9. Danceability vs Energy by Hit Status
# =========================
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=sample_df,
    x="danceability",
    y="energy",
    hue="is_hit",
    alpha=0.6
)
plt.title("Danceability vs Energy by Hit Status")
plt.xlabel("Danceability")
plt.ylabel("Energy")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "09_danceability_vs_energy_hit.png", dpi=300)
plt.close()


# =========================
# 10. Average Audio Features by Hit Status
# =========================
hit_audio_means = df.groupby("is_hit")[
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

hit_audio_means.T.plot(kind="bar", figsize=(12, 6))
plt.title("Average Audio Features: Hit vs Not Hit")
plt.xlabel("Audio Feature")
plt.ylabel("Average Value")
plt.xticks(rotation=45)
plt.legend(["Not Hit", "Hit"])
plt.tight_layout()
plt.savefig(FIGURES_DIR / "10_audio_features_hit_vs_not_hit.png", dpi=300)
plt.close()


# =========================
# 11. Duration Distribution
# =========================
plt.figure(figsize=(10, 6))
sns.histplot(df["duration_min"], bins=50, kde=True)
plt.title("Song Duration Distribution")
plt.xlabel("Duration in Minutes")
plt.ylabel("Number of Songs")
plt.xlim(0, 10)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "11_duration_distribution.png", dpi=300)
plt.close()


# =========================
# 12. Top 20 Artists by Number of Songs
# =========================
top_artists = df["artists"].value_counts().head(20)

plt.figure(figsize=(12, 7))
sns.barplot(x=top_artists.values, y=top_artists.index)
plt.title("Top 20 Artists by Number of Songs")
plt.xlabel("Number of Songs")
plt.ylabel("Artist")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "12_top_20_artists_count.png", dpi=300)
plt.close()


# =========================
# Done
# =========================
print("\nEDA plots saved successfully in:")
print(FIGURES_DIR)

print("\nGenerated files:")
for file in sorted(FIGURES_DIR.iterdir()):
    print("-", file)

print("\nEDA completed successfully.")