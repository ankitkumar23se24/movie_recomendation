"""
embedding.py

Builds the text representation of each movie and turns it into an
embedding vector, exactly matching the format used in the notebook
(movie_recommendation.ipynb) so results stay consistent with what you
already validated there.
"""

from sentence_transformers import SentenceTransformer
import pandas as pd

_MODEL_NAME = "all-MiniLM-L6-v2"
_model = None


def get_model() -> SentenceTransformer:
    """Lazy-load the embedding model (avoids reloading on every import)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def create_movie_text(row: pd.Series) -> str:
    """Same structured text format used in the notebook's create_movie_text()."""
    return f"""
    Movie: {row['movie_name']}
    Genre: {row['genre']}
    Overview: {row['overview']}
    Director: {row['director']}
    Cast: {row['cast']}
    """


def add_movie_text_column(df: pd.DataFrame) -> pd.DataFrame:
    """Adds a 'movie_text' column, same as df["movie_text"] = df.apply(...) in the notebook."""
    df = df.copy()
    df["movie_text"] = df.apply(create_movie_text, axis=1)
    return df


def embed_texts(texts):
    """Embed a list of movie_text strings. Returns a numpy array."""
    model = get_model()
    return model.encode(texts, show_progress_bar=True)


def embed_query(text: str):
    """Embed a single string (used for querying, e.g. a movie's own movie_text)."""
    model = get_model()
    return model.encode(text).tolist()