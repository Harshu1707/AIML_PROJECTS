import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import joblib
import os

ART_DIR = "movie_artifacts"
os.makedirs(ART_DIR, exist_ok=True)

# -----------------------------
# 1. LOAD DATA
# -----------------------------
print("Loading datasets...")

ratings = pd.read_csv("rating.csv")  # userId, movieId, rating
movies = pd.read_csv("movie.csv")    # movieId, title, genres

# -----------------------------
# 2. FILTER RARE MOVIES
# -----------------------------
print("Filtering movies with at least 50 ratings...")

movie_counts = ratings["movieId"].value_counts()
popular_movies = movie_counts[movie_counts >= 50].index
ratings = ratings[ratings["movieId"].isin(popular_movies)]
movies = movies[movies["movieId"].isin(popular_movies)]

movies = movies.reset_index(drop=True)
movies["genres"] = movies["genres"].fillna("")

# Save movies
joblib.dump(movies, os.path.join(ART_DIR, "movies_df.pkl"))

# -----------------------------
# 3. CREATE INDEX MAPPINGS
# -----------------------------
movie_to_index = {m: i for i, m in enumerate(movies["movieId"])}
index_to_movie = {i: m for m, i in movie_to_index.items()}

joblib.dump(movie_to_index, os.path.join(ART_DIR, "movie_to_index.pkl"))
joblib.dump(index_to_movie, os.path.join(ART_DIR, "index_to_movie.pkl"))

# -----------------------------
# 4. BUILD USER–ITEM MATRIX
# -----------------------------
print("Building rating matrix...")

ratings["movie_index"] = ratings["movieId"].map(movie_to_index)
ratings["user_index"] = ratings["userId"].astype("category").cat.codes

num_users = ratings["user_index"].max() + 1
num_movies = len(movies)

rating_matrix = sp.csr_matrix(
    (ratings["rating"], (ratings["user_index"], ratings["movie_index"])),
    shape=(num_users, num_movies)
)

joblib.dump(rating_matrix, os.path.join(ART_DIR, "rating_matrix.pkl"))

# -----------------------------
# 5. BUILD GENRE CONTENT MATRIX
# -----------------------------
print("Building TF-IDF genre matrix...")

tfidf = TfidfVectorizer(token_pattern=r"[\w\-]+")
tfidf_matrix = tfidf.fit_transform(movies["genres"])

joblib.dump(tfidf, os.path.join(ART_DIR, "tfidf_genre.pkl"))
joblib.dump(tfidf_matrix, os.path.join(ART_DIR, "tfidf_matrix.pkl"))

# -----------------------------
# 6. TRAIN MEMORY-SAFE KNN MODEL
# -----------------------------
print("Training KNN model (cosine similarity)...")

knn = NearestNeighbors(metric="cosine", algorithm="brute")
knn.fit(rating_matrix.T)

joblib.dump(knn, os.path.join(ART_DIR, "knn_model.pkl"))

print("\nDONE! Artifacts saved in movie_artifacts/")
