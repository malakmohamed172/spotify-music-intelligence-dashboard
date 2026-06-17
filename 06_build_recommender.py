import pandas as pd
import joblib
from pathlib import Path

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors


# =========================
# Paths
# =========================
DATA_PATH = Path("data/processed/spotify_cleaned.csv")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)


# =========================
# Load Data
# =========================
print("Loading cleaned dataset...")

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)


# =========================
# Remove Duplicate Songs by Name + Artist
# =========================
# We already removed duplicate track_id before.
# But the same song can still appear multiple times with different track_id.
# For recommendation, repeated same songs make the output look bad.
df["track_name_clean"] = df["track_name"].str.lower().str.strip()
df["artists_clean"] = df["artists"].str.lower().str.strip()

before_dedup = df.shape[0]

df = (
    df.sort_values(by="popularity", ascending=False)
    .drop_duplicates(subset=["track_name_clean", "artists_clean"], keep="first")
    .reset_index(drop=True)
)

after_dedup = df.shape[0]

print("Removed duplicate song-name + artist rows:", before_dedup - after_dedup)
print("Dataset shape after recommender deduplication:", df.shape)


# =========================
# Select Recommendation Features
# =========================
numeric_features = [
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

categorical_features = [
    "explicit",
    "track_genre",
]

recommendation_features = numeric_features + categorical_features

metadata_columns = [
    "track_id",
    "track_name",
    "artists",
    "album_name",
    "track_genre",
    "popularity",
    "popularity_level",
    "is_hit",
    "duration_min",
    "explicit",
    "danceability",
    "energy",
    "valence",
    "tempo",
]


# =========================
# Prepare Data
# =========================
print("\nPreparing recommendation data...")

recommendation_df = df[recommendation_features].copy()
metadata_df = df[metadata_columns].copy()

print("Recommendation features:")
print(recommendation_features)

print("\nMetadata columns:")
print(metadata_columns)


# =========================
# Preprocessing
# =========================
numeric_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)


# =========================
# Build Feature Matrix
# =========================
print("\nBuilding recommendation feature matrix...")

feature_matrix = preprocessor.fit_transform(recommendation_df)

print("Feature matrix shape:", feature_matrix.shape)


# =========================
# Train Nearest Neighbors Model
# =========================
print("\nTraining Nearest Neighbors recommender...")

recommender_model = NearestNeighbors(
    n_neighbors=11,
    metric="cosine",
    algorithm="brute",
    n_jobs=-1
)

recommender_model.fit(feature_matrix)

print("Recommender model trained successfully.")


# =========================
# Save Artifacts
# =========================
recommender_artifacts = {
    "preprocessor": preprocessor,
    "model": recommender_model,
    "metadata": metadata_df,
    "recommendation_features": recommendation_features,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
}

artifact_path = MODELS_DIR / "song_recommender_artifacts.pkl"

joblib.dump(recommender_artifacts, artifact_path)

print("\nRecommender artifacts saved to:")
print(artifact_path)


# =========================
# Recommendation Function for Testing
# =========================
def recommend_songs_by_index(song_index, top_n=10):
    """
    Recommend songs similar to a selected song by dataframe index.
    """

    song_features = recommendation_df.iloc[[song_index]]
    song_vector = preprocessor.transform(song_features)

    distances, indices = recommender_model.kneighbors(
        song_vector,
        n_neighbors=top_n + 1
    )

    recommended_indices = indices[0][1:]
    recommended_distances = distances[0][1:]

    recommendations = metadata_df.iloc[recommended_indices].copy()
    recommendations["similarity_score"] = 1 - recommended_distances

    return recommendations


def search_song(song_name, max_results=10):
    """
    Search for songs by name.
    """

    results = metadata_df[
        metadata_df["track_name"].str.contains(song_name, case=False, na=False)
    ]

    return results.head(max_results)


# =========================
# Test Search
# =========================
print("\nTesting song search...")

test_search = search_song("love", max_results=5)

print("\nSearch results for 'love':")
print(test_search[["track_name", "artists", "track_genre", "popularity"]])


# =========================
# Test Recommendation
# =========================
if len(test_search) > 0:
    test_index = test_search.index[0]

    selected_song = metadata_df.loc[test_index]

    print("\nSelected song:")
    print("Track:", selected_song["track_name"])
    print("Artist:", selected_song["artists"])
    print("Genre:", selected_song["track_genre"])
    print("Popularity:", selected_song["popularity"])

    recommendations = recommend_songs_by_index(test_index, top_n=10)

    print("\nRecommended songs:")
    print(
        recommendations[
            [
                "track_name",
                "artists",
                "track_genre",
                "popularity",
                "similarity_score",
            ]
        ]
    )

    sample_report_path = REPORTS_DIR / "sample_song_recommendations.csv"
    recommendations.to_csv(sample_report_path, index=False)

    print("\nSample recommendations saved to:")
    print(sample_report_path)


print("\nSong recommender build completed successfully.")