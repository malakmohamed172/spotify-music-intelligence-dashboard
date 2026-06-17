import pandas as pd
from pathlib import Path

# Paths
RAW_DATA_PATH = Path("data/raw/spotify_tracks.csv")
PROCESSED_DATA_DIR = Path("data/processed")
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "spotify_cleaned.csv"

# Create processed folder if not exists
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Loading raw dataset...")
df = pd.read_csv(RAW_DATA_PATH, low_memory=False)

print("\nOriginal shape:", df.shape)
print("\nOriginal columns:")
print(df.columns.tolist())

# 1. Drop useless index columns
columns_to_drop = ["Unnamed: 0.1", "Unnamed: 0"]
df = df.drop(columns=columns_to_drop, errors="ignore")

print("\nAfter dropping useless columns:", df.shape)

# 2. Drop rows with missing important text fields
important_text_columns = ["artists", "album_name", "track_name"]
df = df.dropna(subset=important_text_columns)

print("After dropping missing text rows:", df.shape)

# 3. Drop duplicated tracks by track_id
# Important: duplicate tracks can cause data leakage between train and test
before_duplicates = df.shape[0]
df = df.drop_duplicates(subset=["track_id"], keep="first")
after_duplicates = df.shape[0]

print("Removed duplicate tracks:", before_duplicates - after_duplicates)
print("After dropping duplicates:", df.shape)

# 4. Create duration in minutes
df["duration_min"] = df["duration_ms"] / 60000

# 5. Create hit song target
# popularity >= 70 means Hit Song
df["is_hit"] = (df["popularity"] >= 70).astype(int)

# 6. Create popularity level for dashboard
def popularity_level(score):
    if score >= 70:
        return "High"
    elif score >= 40:
        return "Medium"
    else:
        return "Low"

df["popularity_level"] = df["popularity"].apply(popularity_level)

# 7. Reorder columns
columns_order = [
    "track_id",
    "artists",
    "album_name",
    "track_name",
    "track_genre",
    "popularity",
    "popularity_level",
    "is_hit",
    "duration_ms",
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
]

df = df[columns_order]

# 8. Final checks
print("\nFinal shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nHit song distribution:")
print(df["is_hit"].value_counts())
print("\nHit song percentage:")
print(df["is_hit"].value_counts(normalize=True) * 100)

print("\nPopularity level distribution:")
print(df["popularity_level"].value_counts())

print("\nSample cleaned data:")
print(df.head())

# 9. Save cleaned dataset
df.to_csv(PROCESSED_DATA_PATH, index=False)

print(f"\nCleaned dataset saved to: {PROCESSED_DATA_PATH}")