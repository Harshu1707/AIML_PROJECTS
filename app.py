import streamlit as st
import joblib
import numpy as np
import os

ART_DIR = "movie_artifacts"

# Load artifacts
movies_df = joblib.load(os.path.join(ART_DIR, "movies_df.pkl"))
movie_to_index = joblib.load(os.path.join(ART_DIR, "movie_to_index.pkl"))
index_to_movie = joblib.load(os.path.join(ART_DIR, "index_to_movie.pkl"))

tfidf = joblib.load(os.path.join(ART_DIR, "tfidf_genre.pkl"))
tfidf_matrix = joblib.load(os.path.join(ART_DIR, "tfidf_matrix.pkl"))

rating_matrix = joblib.load(os.path.join(ART_DIR, "rating_matrix.pkl"))
knn = joblib.load(os.path.join(ART_DIR, "knn_model.pkl"))

# -----------------------------
# GENRE RECOMMENDATION (CONTENT-BASED)
# -----------------------------
def recommend_by_genre(input_genre, top_n=5):
    query = tfidf.transform([input_genre])
    scores = (tfidf_matrix * query.T).toarray().ravel()
    top_idx = scores.argsort()[::-1][:top_n]
    return movies_df.iloc[top_idx][["title", "genres"]]

# -----------------------------
# COLLAB BASED USING KNN
# -----------------------------
def get_knn_recommendations(movie_title, top_n=5):
    if movie_title not in list(movies_df["title"]):
        return None

    movie_id = movies_df[movies_df["title"] == movie_title]["movieId"].values[0]
    movie_idx = movie_to_index[movie_id]

    distances, indices = knn.kneighbors(
        rating_matrix.T[movie_idx],
        n_neighbors=top_n + 1
    )

    neighbors = indices[0][1:]   # skip itself
    scores = 1 - distances[0][1:]

    results = []
    for idx, score in zip(neighbors, scores):
        mid = index_to_movie[idx]
        row = movies_df[movies_df["movieId"] == mid]
        results.append((row.iloc[0]["title"], float(score)))

    return results

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("🎬 Movie Recommendation System")

choice = st.radio("Choose method:", ["Genre-based", "Movie-based (Collaborative Filtering)"])

if choice == "Genre-based":
    genre_input = st.text_input("Enter a genre (e.g., Action, Comedy):")
    if st.button("Recommend"):
        res = recommend_by_genre(genre_input)
        st.write(res)

else:
    movie_title = st.selectbox("Select a movie:", movies_df["title"].tolist())
    
    if st.button("Recommend"):
        res = get_knn_recommendations(movie_title)
        st.write("Top Similar Movies:")
        for title, score in res:
            st.write(f"⭐ {title} — Similarity: {score:.2f}")
