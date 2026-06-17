import pandas as pd
from pathlib import Path

# Project root هو المكان اللي فيه الملف ده
DATA_PATH = Path("data/raw/spotify_tracks.csv")

print("Checking dataset path...")
print("Path:", DATA_PATH)
print("File exists:", DATA_PATH.exists())

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")

print("Loading sample first...")

df_sample = pd.read_csv(DATA_PATH, nrows=5)

print("\nFirst 5 rows:")
print(df_sample)

print("\nColumns:")
print(df_sample.columns.tolist())

print("\nNow loading full dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)

print("\nDataset loaded successfully")
print("Shape:", df.shape)

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())