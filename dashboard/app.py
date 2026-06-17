import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path


# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="Spotify Music Intelligence",
    page_icon="🎵",
    layout="wide"
)


# =========================
# Paths
# =========================
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "processed" / "spotify_with_moods.csv"
CLEAN_DATA_PATH = ROOT_DIR / "data" / "processed" / "spotify_cleaned.csv"

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

HIT_MODEL_PATH = MODELS_DIR / "hit_song_prediction_model.pkl"
THRESHOLD_PATH = MODELS_DIR / "hit_prediction_threshold.pkl"
RECOMMENDER_PATH = MODELS_DIR / "song_recommender_artifacts.pkl"
MOOD_ARTIFACTS_PATH = MODELS_DIR / "mood_clustering_artifacts.pkl"


# =========================
# Loaders
# =========================
@st.cache_data
def load_dataset():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return pd.read_csv(CLEAN_DATA_PATH)


@st.cache_resource
def load_hit_model():
    model = joblib.load(HIT_MODEL_PATH)
    threshold = joblib.load(THRESHOLD_PATH)
    return model, threshold


@st.cache_resource
def load_recommender_artifacts():
    return joblib.load(RECOMMENDER_PATH)


@st.cache_resource
def load_mood_artifacts():
    return joblib.load(MOOD_ARTIFACTS_PATH)


# =========================
# Helper Functions
# =========================
def prepare_recommender_dataframe(df):
    """
    Recreate the same deduplicated dataframe used when building the recommender.
    This is important because NearestNeighbors indices depend on row order.
    """
    rec_df = df.copy()

    rec_df["track_name_clean"] = rec_df["track_name"].str.lower().str.strip()
    rec_df["artists_clean"] = rec_df["artists"].str.lower().str.strip()

    rec_df = (
        rec_df.sort_values(by="popularity", ascending=False)
        .drop_duplicates(subset=["track_name_clean", "artists_clean"], keep="first")
        .reset_index(drop=True)
    )

    return rec_df


def show_image_if_exists(image_path, caption=None):
    if image_path.exists():
        st.image(str(image_path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Image not found: {image_path}")


def recommend_songs(selected_index, rec_df, artifacts, top_n=10):
    preprocessor = artifacts["preprocessor"]
    recommender_model = artifacts["model"]
    recommendation_features = artifacts["recommendation_features"]

    song_features = rec_df.loc[[selected_index], recommendation_features]
    song_vector = preprocessor.transform(song_features)

    n_neighbors = min(top_n + 1, len(rec_df))

    distances, indices = recommender_model.kneighbors(
        song_vector,
        n_neighbors=n_neighbors
    )

    recommended_indices = indices[0][1:]
    recommended_distances = distances[0][1:]

    recommendations = rec_df.iloc[recommended_indices].copy()
    recommendations["similarity_score"] = 1 - recommended_distances

    return recommendations


# =========================
# Load Data
# =========================
df = load_dataset()


# =========================
# Sidebar
# =========================
st.sidebar.title("🎵 Spotify ML Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "EDA",
        "Hit Song Prediction",
        "Song Recommender",
        "Mood Clustering",
        "Model Performance",
    ]
)

st.sidebar.markdown("---")
st.sidebar.write("Project:")
st.sidebar.write("Spotify Music Intelligence Dashboard")


# =========================
# Home Page
# =========================
if page == "Home":
    st.title("🎵 Spotify Music Intelligence Dashboard")

    st.markdown(
        """
        This project analyzes Spotify tracks, predicts whether a song can become a hit,
        recommends similar songs, and clusters tracks into mood categories using machine learning.
        """
    )

    col1, col2, col3, col4 = st.columns(4)

    total_tracks = len(df)
    total_genres = df["track_genre"].nunique()
    total_artists = df["artists"].nunique()
    avg_popularity = df["popularity"].mean()

    col1.metric("Total Tracks", f"{total_tracks:,}")
    col2.metric("Genres", f"{total_genres:,}")
    col3.metric("Artists", f"{total_artists:,}")
    col4.metric("Avg Popularity", f"{avg_popularity:.2f}")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Project Modules")
        st.write(
            """
            - Data Cleaning and Preprocessing
            - Exploratory Data Analysis
            - Hit Song Classification
            - Threshold Tuning
            - Song Recommendation System
            - Mood Clustering
            - Interactive Dashboard
            """
        )

    with col_b:
        st.subheader("Main ML Techniques")
        st.write(
            """
            - Logistic Regression
            - Random Forest
            - StandardScaler
            - OneHotEncoder
            - Nearest Neighbors
            - Cosine Similarity
            - KMeans Clustering
            """
        )

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)


# =========================
# EDA Page
# =========================
elif page == "EDA":
    st.title("📊 Exploratory Data Analysis")

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", f"{df.shape[1]:,}")
    col3.metric("Missing Values", f"{df.isnull().sum().sum():,}")

    st.markdown("---")

    st.subheader("Popularity Distribution")
    fig_pop = px.histogram(
        df,
        x="popularity",
        nbins=30,
        title="Popularity Distribution"
    )
    st.plotly_chart(fig_pop, use_container_width=True)

    st.subheader("Hit vs Not Hit Songs")
    hit_counts = df["is_hit"].value_counts().reset_index()
    hit_counts.columns = ["is_hit", "count"]
    hit_counts["label"] = hit_counts["is_hit"].map({0: "Not Hit", 1: "Hit"})

    fig_hit = px.bar(
        hit_counts,
        x="label",
        y="count",
        title="Hit vs Not Hit Distribution",
        text="count"
    )
    st.plotly_chart(fig_hit, use_container_width=True)

    st.subheader("Top 20 Genres by Number of Songs")
    top_genres = df["track_genre"].value_counts().head(20).reset_index()
    top_genres.columns = ["genre", "count"]

    fig_genres = px.bar(
        top_genres,
        x="count",
        y="genre",
        orientation="h",
        title="Top 20 Genres by Count"
    )
    fig_genres.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_genres, use_container_width=True)

    st.subheader("Top 20 Genres by Average Popularity")
    genre_pop = (
        df.groupby("track_genre")["popularity"]
        .mean()
        .sort_values(ascending=False)
        .head(20)
        .reset_index()
    )
    genre_pop.columns = ["genre", "avg_popularity"]

    fig_genre_pop = px.bar(
        genre_pop,
        x="avg_popularity",
        y="genre",
        orientation="h",
        title="Top 20 Genres by Average Popularity"
    )
    fig_genre_pop.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_genre_pop, use_container_width=True)

    st.subheader("Energy vs Valence")
    sample_df = df.sample(n=min(10000, len(df)), random_state=42)

    color_column = "mood_label" if "mood_label" in sample_df.columns else "popularity_level"

    fig_scatter = px.scatter(
        sample_df,
        x="energy",
        y="valence",
        color=color_column,
        hover_data=["track_name", "artists", "track_genre", "popularity"],
        title="Energy vs Valence"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)


# =========================
# Hit Song Prediction Page
# =========================
elif page == "Hit Song Prediction":
    st.title("🔥 Hit Song Prediction")

    st.markdown(
        """
        Enter audio features for a song and the model will predict whether it is likely to be a hit.
        The model uses a tuned threshold instead of the default 0.50 threshold because the dataset is highly imbalanced.
        """
    )

    model, threshold = load_hit_model()

    st.info(f"Current selected threshold: {threshold:.2f}")

    genres = sorted(df["track_genre"].unique().tolist())

    col1, col2, col3 = st.columns(3)

    with col1:
        duration_min = st.slider(
            "Duration in Minutes",
            min_value=0.5,
            max_value=10.0,
            value=3.5,
            step=0.1
        )

        danceability = st.slider(
            "Danceability",
            min_value=0.0,
            max_value=1.0,
            value=0.6,
            step=0.01
        )

        energy = st.slider(
            "Energy",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.01
        )

        loudness = st.slider(
            "Loudness",
            min_value=-40.0,
            max_value=5.0,
            value=-7.0,
            step=0.1
        )

        speechiness = st.slider(
            "Speechiness",
            min_value=0.0,
            max_value=1.0,
            value=0.08,
            step=0.01
        )

    with col2:
        acousticness = st.slider(
            "Acousticness",
            min_value=0.0,
            max_value=1.0,
            value=0.2,
            step=0.01
        )

        instrumentalness = st.slider(
            "Instrumentalness",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.01
        )

        liveness = st.slider(
            "Liveness",
            min_value=0.0,
            max_value=1.0,
            value=0.15,
            step=0.01
        )

        valence = st.slider(
            "Valence / Positivity",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )

        tempo = st.slider(
            "Tempo",
            min_value=40.0,
            max_value=220.0,
            value=120.0,
            step=1.0
        )

    with col3:
        key = st.selectbox(
            "Musical Key",
            options=list(range(0, 12)),
            index=0
        )

        mode = st.selectbox(
            "Mode",
            options=[0, 1],
            format_func=lambda x: "Minor" if x == 0 else "Major"
        )

        time_signature = st.selectbox(
            "Time Signature",
            options=sorted(df["time_signature"].unique().tolist()),
            index=0
        )

        explicit = st.selectbox(
            "Explicit",
            options=[False, True],
            format_func=lambda x: "Yes" if x else "No"
        )

        track_genre = st.selectbox(
            "Genre",
            options=genres
        )

    input_df = pd.DataFrame(
        [
            {
                "duration_min": duration_min,
                "explicit": explicit,
                "danceability": danceability,
                "energy": energy,
                "key": key,
                "loudness": loudness,
                "mode": mode,
                "speechiness": speechiness,
                "acousticness": acousticness,
                "instrumentalness": instrumentalness,
                "liveness": liveness,
                "valence": valence,
                "tempo": tempo,
                "time_signature": time_signature,
                "track_genre": track_genre,
            }
        ]
    )

    st.subheader("Input Data")
    st.dataframe(input_df, use_container_width=True)

    if st.button("Predict Hit Song"):
        hit_probability = model.predict_proba(input_df)[:, 1][0]
        prediction = int(hit_probability >= threshold)

        st.subheader("Prediction Result")

        col_a, col_b, col_c = st.columns(3)

        col_a.metric("Hit Probability", f"{hit_probability * 100:.2f}%")
        col_b.metric("Threshold", f"{threshold:.2f}")
        col_c.metric("Prediction", "Hit" if prediction == 1 else "Not Hit")

        st.progress(float(hit_probability))

        if prediction == 1:
            st.success("This song is predicted to be a potential Hit Song.")
        else:
            st.warning("This song is predicted to be Not Hit based on the current threshold.")


# =========================
# Song Recommender Page
# =========================
elif page == "Song Recommender":
    st.title("🎧 Song Recommendation System")

    st.markdown(
        """
        Search for a song, select it, and get similar songs based on audio features and genre.
        The recommender uses Nearest Neighbors with cosine similarity.
        """
    )

    artifacts = load_recommender_artifacts()
    rec_df = prepare_recommender_dataframe(df)

    search_query = st.text_input("Search song name", value="love")

    if search_query.strip():
        search_results = rec_df[
            rec_df["track_name"].str.contains(search_query, case=False, na=False, regex=False)
        ].head(50)
    else:
        search_results = rec_df.sort_values(by="popularity", ascending=False).head(50)

    if len(search_results) == 0:
        st.warning("No songs found. Try another search term.")
    else:
        search_results = search_results.copy()
        search_results["display_name"] = (
            search_results["track_name"].astype(str)
            + " — "
            + search_results["artists"].astype(str)
            + " | "
            + search_results["track_genre"].astype(str)
            + " | Popularity: "
            + search_results["popularity"].astype(str)
        )

        options = search_results["display_name"].tolist()
        selected_display = st.selectbox("Select a song", options=options)

        selected_index = int(
            search_results[search_results["display_name"] == selected_display].index[0]
        )

        selected_song = rec_df.loc[selected_index]

        st.subheader("Selected Song")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Track", selected_song["track_name"])
        col2.metric("Artist", selected_song["artists"])
        col3.metric("Genre", selected_song["track_genre"])
        col4.metric("Popularity", int(selected_song["popularity"]))

        top_n = st.slider("Number of recommendations", 5, 20, 10)

        if st.button("Recommend Similar Songs"):
            recommendations = recommend_songs(
                selected_index=selected_index,
                rec_df=rec_df,
                artifacts=artifacts,
                top_n=top_n
            )

            display_columns = [
                "track_name",
                "artists",
                "track_genre",
                "popularity",
                "similarity_score",
            ]

            if "mood_label" in recommendations.columns:
                display_columns.insert(4, "mood_label")

            st.subheader("Recommended Songs")
            st.dataframe(
                recommendations[display_columns].reset_index(drop=True),
                use_container_width=True
            )

            fig_rec = px.bar(
                recommendations.head(top_n),
                x="similarity_score",
                y="track_name",
                orientation="h",
                hover_data=["artists", "track_genre", "popularity"],
                title="Recommendation Similarity Scores"
            )
            fig_rec.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_rec, use_container_width=True)


# =========================
# Mood Clustering Page
# =========================
elif page == "Mood Clustering":
    st.title("🎭 Mood Clustering")

    if "mood_label" not in df.columns:
        st.error("Mood labels not found. Run 07_mood_clustering.py first.")
    else:
        st.markdown(
            """
            Songs are clustered into mood categories using KMeans on audio features such as
            danceability, energy, acousticness, valence, tempo, and loudness.
            """
        )

        mood_counts = df["mood_label"].value_counts().reset_index()
        mood_counts.columns = ["mood", "count"]

        fig_mood = px.bar(
            mood_counts,
            x="count",
            y="mood",
            orientation="h",
            title="Mood Distribution"
        )
        fig_mood.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_mood, use_container_width=True)

        st.subheader("Energy vs Valence by Mood")

        sample_df = df.sample(n=min(10000, len(df)), random_state=42)

        fig_mood_scatter = px.scatter(
            sample_df,
            x="energy",
            y="valence",
            color="mood_label",
            hover_data=["track_name", "artists", "track_genre", "popularity"],
            title="Mood Clusters: Energy vs Valence"
        )
        st.plotly_chart(fig_mood_scatter, use_container_width=True)

        st.subheader("Explore Songs by Mood")

        selected_mood = st.selectbox(
            "Select Mood",
            options=sorted(df["mood_label"].unique().tolist())
        )

        mood_songs = (
            df[df["mood_label"] == selected_mood]
            .sort_values(by="popularity", ascending=False)
            .head(50)
        )

        st.dataframe(
            mood_songs[
                [
                    "track_name",
                    "artists",
                    "track_genre",
                    "popularity",
                    "danceability",
                    "energy",
                    "valence",
                    "tempo",
                ]
            ],
            use_container_width=True
        )

        st.subheader("Average Audio Features by Mood")

        avg_features = df.groupby("mood_label")[
            [
                "danceability",
                "energy",
                "speechiness",
                "acousticness",
                "instrumentalness",
                "liveness",
                "valence",
            ]
        ].mean().reset_index()

        avg_long = avg_features.melt(
            id_vars="mood_label",
            var_name="audio_feature",
            value_name="average_value"
        )

        fig_avg = px.bar(
            avg_long,
            x="audio_feature",
            y="average_value",
            color="mood_label",
            barmode="group",
            title="Average Audio Features by Mood"
        )
        st.plotly_chart(fig_avg, use_container_width=True)


# =========================
# Model Performance Page
# =========================
elif page == "Model Performance":
    st.title("📈 Model Performance")

    st.subheader("Hit Prediction Model")

    results_path = REPORTS_DIR / "hit_prediction_model_results.csv"

    if results_path.exists():
        results_df = pd.read_csv(results_path)
        st.dataframe(results_df, use_container_width=True)
    else:
        st.warning("Model results CSV not found.")

    st.subheader("Threshold Tuning Results")

    threshold_results_path = REPORTS_DIR / "threshold_tuning_results.csv"

    if threshold_results_path.exists():
        threshold_df = pd.read_csv(threshold_results_path)

        best_f1_row = threshold_df.sort_values(by="f1", ascending=False).iloc[0]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Best Threshold", f"{best_f1_row['threshold']:.2f}")
        col2.metric("Precision", f"{best_f1_row['precision']:.3f}")
        col3.metric("Recall", f"{best_f1_row['recall']:.3f}")
        col4.metric("F1 Score", f"{best_f1_row['f1']:.3f}")

        fig_threshold = px.line(
            threshold_df,
            x="threshold",
            y=["precision", "recall", "f1"],
            title="Threshold Tuning: Precision, Recall, F1"
        )
        st.plotly_chart(fig_threshold, use_container_width=True)

        st.dataframe(threshold_df, use_container_width=True)
    else:
        st.warning("Threshold tuning results not found.")

    st.subheader("Saved Evaluation Figures")

    col_a, col_b = st.columns(2)

    with col_a:
        show_image_if_exists(
            FIGURES_DIR / "15_threshold_tuned_confusion_matrix.png",
            "Threshold Tuned Confusion Matrix"
        )

        show_image_if_exists(
            FIGURES_DIR / "16_precision_recall_curve.png",
            "Precision-Recall Curve"
        )

    with col_b:
        show_image_if_exists(
            FIGURES_DIR / "17_roc_curve.png",
            "ROC Curve"
        )

        show_image_if_exists(
            FIGURES_DIR / "14_threshold_tuning_metrics.png",
            "Threshold Tuning Metrics"
        )

    st.subheader("Mood Clustering Figures")

    col_c, col_d = st.columns(2)

    with col_c:
        show_image_if_exists(
            FIGURES_DIR / "18_mood_clustering_elbow.png",
            "Elbow Method"
        )

        show_image_if_exists(
            FIGURES_DIR / "20_mood_distribution.png",
            "Mood Distribution"
        )

    with col_d:
        show_image_if_exists(
            FIGURES_DIR / "19_mood_clustering_silhouette.png",
            "Silhouette Scores"
        )

        show_image_if_exists(
            FIGURES_DIR / "21_mood_energy_vs_valence.png",
            "Mood Energy vs Valence"
        )