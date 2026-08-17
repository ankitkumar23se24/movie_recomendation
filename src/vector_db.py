"""
vector_db.py

ChromaDB wrapper for storing and querying movie embeddings, following
the same indexing and query logic as the notebook (movie_recommendation.ipynb).
This is the whole recommendation engine: content-based, movie -> similar movies.
"""

import os
import chromadb
import pandas as pd

from embedding import get_model, add_movie_text_column, embed_texts

CHROMA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")
COLLECTION_NAME = "movies"

METADATA_COLUMNS = ["movie_name", "year", "genre", "director", "cast"]


def get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=CHROMA_DIR)


def get_or_create_collection(client=None):
    client = client or get_client()
    return client.get_or_create_collection(name=COLLECTION_NAME)


def build_index(movies_df: pd.DataFrame, collection=None) -> pd.DataFrame:
    """
    Full indexing pipeline: adds movie_text, embeds it, and upserts into
    ChromaDB. Returns the df with movie_text added (kept in memory so
    recommend_similar_movies can reuse it without re-querying Chroma for
    the source movie's own text).
    """
    collection = collection or get_or_create_collection()

    df = add_movie_text_column(movies_df)
    embeddings = embed_texts(df["movie_text"].tolist())

    collection.upsert(
        ids=df["movie_id"].astype(str).tolist(),
        embeddings=embeddings.tolist(),
        documents=df["movie_text"].tolist(),
        metadatas=df[METADATA_COLUMNS].to_dict(orient="records"),
    )
    return df


def recommend_similar_movies(movie_name: str, df: pd.DataFrame, n: int = 10, collection=None) -> pd.DataFrame:
    """
    Content-based recommendation: given a movie's name, find the n most
    similar movies by embedding distance. Mirrors recommend_movies() from
    the notebook.
    """
    collection = collection or get_or_create_collection()
    model = get_model()

    movie_rows = df[df["movie_name"].str.lower() == movie_name.lower()]
    if movie_rows.empty:
        return pd.DataFrame()

    movie = movie_rows.iloc[0]
    query_embedding = model.encode(movie["movie_text"]).tolist()

    results = collection.query(query_embeddings=[query_embedding], n_results=n + 1)

    recommendations = []
    for metadata, distance in zip(results["metadatas"][0], results["distances"][0]):
        result_name = metadata.get("movie_name") or ""
        if result_name.lower() == movie_name.lower():
            continue
        recommendations.append({
            "movie_name": metadata.get("movie_name") or "Not available",
            "year": metadata.get("year") or "Not available",
            "genre": metadata.get("genre") or "Not available",
            "director": metadata.get("director") or "Not available",
            "cast": metadata.get("cast") or "Not available",
            "distance": distance,
        })
        if len(recommendations) == n:
            break

    return pd.DataFrame(recommendations)


def search_by_text(query: str, n_results: int = 10, collection=None) -> pd.DataFrame:
    """
    Free-text semantic search (e.g. "witty heist movie") rather than
    similar-to-a-known-movie. Handy for a search box in the app.
    """
    collection = collection or get_or_create_collection()
    model = get_model()
    query_embedding = model.encode(query).tolist()

    results = collection.query(query_embeddings=[query_embedding], n_results=n_results)

    rows = []
    for metadata, distance in zip(results["metadatas"][0], results["distances"][0]):
        rows.append({**metadata, "distance": distance})
    return pd.DataFrame(rows)