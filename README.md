# 🎵 Spotify Music Intelligence Dashboard

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge\&logo=python\&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge\&logo=scikitlearn\&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge\&logo=pandas\&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?style=for-the-badge\&logo=plotly\&logoColor=white)

### An end-to-end Machine Learning dashboard for Spotify track analysis, hit song prediction, mood clustering, and music recommendation.

</div>

---

## 🚀 Project Overview

**Spotify Music Intelligence Dashboard** is a complete machine learning project that analyzes Spotify tracks and builds an interactive dashboard for music intelligence.

The system can:

* Analyze Spotify tracks and genres.
* Predict whether a song is likely to become a **Hit Song**.
* Tune prediction thresholds for imbalanced classification.
* Recommend similar songs using audio features.
* Cluster songs into mood categories using unsupervised learning.
* Visualize model performance, audio features, and music trends in a Streamlit dashboard.

This project demonstrates a full ML pipeline starting from raw Kaggle data and ending with a professional interactive dashboard.

---

## 📸 Dashboard Preview

### 🏠 Home Page

![Home Dashboard](assets/home.png)

---

### 📊 Exploratory Data Analysis

![EDA Dashboard](assets/eda.png)

---

### 🔥 Hit Song Prediction

![Hit Prediction](assets/hit_prediction.png)

---

### 🎧 Song Recommendation System

![Song Recommender](assets/recommender.png)

---

### 🎭 Mood Clustering

![Mood Clustering](assets/mood_clustering.png)

---

### 📈 Model Performance

![Model Performance](assets/model_performance.png)

---

## 🧠 Machine Learning Modules

| Module              | Description                                                       | Technique                            |
| ------------------- | ----------------------------------------------------------------- | ------------------------------------ |
| Data Cleaning       | Removed useless columns, missing values, and duplicate tracks     | Pandas                               |
| EDA                 | Analyzed popularity, genres, audio features, and hit distribution | Matplotlib, Seaborn, Plotly          |
| Hit Song Prediction | Predicted whether a song is likely to be a hit                    | Logistic Regression, Random Forest   |
| Threshold Tuning    | Improved classification behavior on imbalanced data               | Precision, Recall, F1 optimization   |
| Song Recommender    | Recommended similar songs based on audio features and genre       | Nearest Neighbors, Cosine Similarity |
| Mood Clustering     | Clustered songs into mood categories                              | KMeans Clustering                    |
| Dashboard           | Built an interactive ML dashboard                                 | Streamlit                            |

---

## 🎯 Problem Statement

Spotify tracks contain rich audio features such as:

* Danceability
* Energy
* Loudness
* Speechiness
* Acousticness
* Instrumentalness
* Liveness
* Valence
* Tempo
* Duration
* Genre

The goal of this project is to use these features to build a music intelligence system that answers questions such as:

* What makes a song popular?
* Can we predict if a song is likely to become a hit?
* Which songs are musically similar?
* Can songs be grouped by mood?
* How can music data be explored interactively?

---

## 📁 Project Structure

```text
spotify-music-intelligence-dashboard/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── spotify_tracks.csv
│   └── processed/
│       ├── spotify_cleaned.csv
│       └── spotify_with_moods.csv
│
├── models/
│   ├── hit_song_prediction_model.pkl
│   ├── hit_prediction_features.pkl
│   ├── hit_prediction_threshold.pkl
│   ├── song_recommender_artifacts.pkl
│   └── mood_clustering_artifacts.pkl
│
├── reports/
│   ├── eda_summary.txt
│   ├── hit_prediction_model_results.csv
│   ├── threshold_tuning_results.csv
│   ├── final_test_classification_report.txt
│   ├── final_threshold_tuned_test_report.txt
│   ├── mood_distribution.csv
│   ├── mood_cluster_centers.csv
│   └── figures/
│
├── assets/
│   ├── home.png
│   ├── eda.png
│   ├── hit_prediction.png
│   ├── recommender.png
│   ├── mood_clustering.png
│   └── model_performance.png
│
├── 01_test_data.py
├── 02_data_cleaning.py
├── 03_eda.py
├── 04_train_hit_prediction.py
├── 05_threshold_tuning.py
├── 06_build_recommender.py
├── 07_mood_clustering.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Dataset

The project uses a Spotify Tracks dataset containing approximately **114,000 tracks** with audio features and genre labels.

### Main Columns

| Column             | Description                                |
| ------------------ | ------------------------------------------ |
| `track_name`       | Song name                                  |
| `artists`          | Artist name                                |
| `album_name`       | Album name                                 |
| `track_genre`      | Genre of the track                         |
| `popularity`       | Popularity score from 0 to 100             |
| `duration_ms`      | Track duration in milliseconds             |
| `explicit`         | Whether the song contains explicit content |
| `danceability`     | How suitable a track is for dancing        |
| `energy`           | Perceptual intensity and activity          |
| `loudness`         | Overall loudness in decibels               |
| `speechiness`      | Presence of spoken words                   |
| `acousticness`     | Confidence that the track is acoustic      |
| `instrumentalness` | Likelihood that the track is instrumental  |
| `liveness`         | Presence of live audience                  |
| `valence`          | Musical positivity                         |
| `tempo`            | Estimated tempo in BPM                     |

---

## 🧹 Data Cleaning

The cleaning pipeline includes:

* Removed useless index columns.
* Removed rows with missing track, album, or artist names.
* Removed duplicate tracks using `track_id`.
* Created `duration_min`.
* Created a binary target column called `is_hit`.
* Created `popularity_level` for dashboard analysis.

### Hit Song Definition

```python
is_hit = 1 if popularity >= 70 else 0
```

| Class | Meaning  |
| ----- | -------- |
| `0`   | Not Hit  |
| `1`   | Hit Song |

---

## ⚠️ Class Imbalance

The hit song prediction problem is highly imbalanced.

| Class   |  Count | Percentage |
| ------- | -----: | ---------: |
| Not Hit | 86,614 |     96.52% |
| Hit     |  3,126 |      3.48% |

Because of this, the project does not rely on accuracy alone.
Instead, it uses:

* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix
* Threshold tuning

---

## 🔥 Hit Song Prediction

The classification model predicts whether a song is likely to become a hit based on audio features and genre.

### Features Used

```text
duration_min
explicit
danceability
energy
key
loudness
mode
speechiness
acousticness
instrumentalness
liveness
valence
tempo
time_signature
track_genre
```

### Important Note

The model does **not** use `popularity` as an input feature because `is_hit` is created from `popularity`.

Using `popularity` would cause **data leakage**.

---

## 📈 Model Results

### Before Threshold Tuning

| Metric    | Value |
| --------- | ----: |
| Accuracy  | 0.763 |
| Precision | 0.115 |
| Recall    | 0.866 |
| F1-score  | 0.203 |
| ROC-AUC   | 0.890 |

### After Threshold Tuning

The selected threshold was:

```text
0.80
```

| Metric    | Value |
| --------- | ----: |
| Accuracy  | 0.913 |
| Precision | 0.203 |
| Recall    | 0.507 |
| F1-score  | 0.290 |
| ROC-AUC   | 0.890 |

Threshold tuning improved the model by reducing false positives and making predictions more practical for dashboard use.

---

## 🎧 Song Recommendation System

The recommendation system suggests similar songs based on audio similarity.

### Technique Used

```text
Nearest Neighbors + Cosine Similarity
```

### Recommendation Features

```text
duration_min
danceability
energy
loudness
speechiness
acousticness
instrumentalness
liveness
valence
tempo
explicit
track_genre
```

### Example

Selected Song:

```text
Another Love — Tom Odell
```

Recommended songs included similar chill tracks such as:

```text
LIMBO — keshi
atlas — keshi
Moonboy — Bennett Coast
Grow Old with Me — Tom Odell
Hometown Glory — Adele
```

---

## 🎭 Mood Clustering

Songs are clustered into mood categories using KMeans clustering.

### Mood Features

```text
danceability
energy
loudness
speechiness
acousticness
instrumentalness
liveness
valence
tempo
duration_min
```

### Mood Labels

| Cluster | Mood Label        |
| ------- | ----------------- |
| 0       | Happy / Dance     |
| 1       | Chill / Acoustic  |
| 2       | Sad / Melancholic |
| 3       | Energetic / Party |
| 4       | Dark / Intense    |

### Mood Distribution

| Mood              |  Count |
| ----------------- | -----: |
| Happy / Dance     | 34,237 |
| Energetic / Party | 26,496 |
| Sad / Melancholic | 20,700 |
| Chill / Acoustic  |  7,203 |
| Dark / Intense    |  1,104 |

---

## 🖥️ Streamlit Dashboard

The dashboard contains six main pages:

| Page                | Description                                                   |
| ------------------- | ------------------------------------------------------------- |
| Home                | Project overview and dataset preview                          |
| EDA                 | Interactive charts for popularity, genres, and audio features |
| Hit Song Prediction | User input form for hit song prediction                       |
| Song Recommender    | Search a song and get similar recommendations                 |
| Mood Clustering     | Explore songs by mood and cluster behavior                    |
| Model Performance   | View evaluation metrics, threshold tuning, and model plots    |

---

## 🛠️ Tech Stack

| Category          | Tools                       |
| ----------------- | --------------------------- |
| Programming       | Python                      |
| Data Analysis     | Pandas, NumPy               |
| Visualization     | Matplotlib, Seaborn, Plotly |
| Machine Learning  | Scikit-learn                |
| Dashboard         | Streamlit                   |
| Model Persistence | Joblib                      |
| Version Control   | Git, GitHub                 |

---

## 🚀 How to Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/spotify-music-intelligence-dashboard.git
cd spotify-music-intelligence-dashboard
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate Virtual Environment

#### Windows PowerShell

```bash
.venv\Scripts\activate
```

#### Windows CMD

```bash
.venv\Scripts\activate.bat
```

### 4. Install Requirements

```bash
pip install -r requirements.txt
```

### 5. Run the Dashboard

```bash
streamlit run dashboard/app.py
```

Then open:

```text
http://localhost:8501
```

---

## 🔄 Full Pipeline Reproduction

To rebuild everything from scratch, run the scripts in this order:

```bash
python 01_test_data.py
python 02_data_cleaning.py
python 03_eda.py
python 04_train_hit_prediction.py
python 05_threshold_tuning.py
python 06_build_recommender.py
python 07_mood_clustering.py
streamlit run dashboard/app.py
```

---

## 📌 Key Results

* Cleaned Spotify dataset from 114,000 rows to 89,740 unique tracks.
* Built a hit song prediction model with ROC-AUC around 0.89.
* Applied threshold tuning to improve practical classification behavior.
* Built a cosine similarity song recommendation engine.
* Clustered tracks into 5 interpretable mood categories.
* Created an interactive Streamlit dashboard for end-to-end exploration.

---

## 🔮 Future Improvements

Potential future enhancements:

* Add Spotify API integration.
* Add album cover images.
* Add artist-level analytics.
* Add playlist recommendation.
* Add user-based collaborative filtering.
* Add deep learning recommendation model.
* Deploy the dashboard publicly using Streamlit Cloud.
* Add Docker support.
* Add automated model retraining pipeline.

---

## 👨‍💻 Author

**Duo**

Machine Learning, Data Science, and Dashboard Development Project.

---

## ⭐ Project Summary

This project is a complete machine learning product that combines data cleaning, exploratory data analysis, classification, threshold optimization, recommendation systems, clustering, and interactive visualization into one professional dashboard.

It is designed to be suitable for:

* GitHub portfolio
* LinkedIn project showcase
* Machine Learning interviews
* Data Science practice
* End-to-end ML project demonstration

<div align="center">

### If you like this project, give it a ⭐ on GitHub.

</div>