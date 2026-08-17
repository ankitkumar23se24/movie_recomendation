"""
preprocessing.py

Loads and cleans movies.csv, following the same steps used in the
original notebook (movie_recommendation.ipynb):
  1. Drop the stray index column pandas saves as "Unnamed: 0"
  2. Fill missing text fields so embeddings don't choke on NaN
  3. Coerce year to numeric
  4. Drop movies with no overview (there's nothing meaningful to embed)
"""

import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
MOVIES_PATH = os.path.join(DATA_DIR, "movies.csv")

TEXT_COLUMNS = ["movie_name", "genre", "overview", "director", "cast"]


def load_movies(path: str = MOVIES_PATH) -> pd.DataFrame:
    """Load and clean movie metadata (mirrors the notebook's preprocessing cells)."""
    df = pd.read_csv(path)

    if "Unnamed: 0" in df.columns:
        df = df.drop("Unnamed: 0", axis=1)

    expected = {"movie_id", "movie_name", "year", "genre", "overview", "director", "cast"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"movies.csv is missing expected columns: {missing}")

    for col in TEXT_COLUMNS:
        df[col] = df[col].fillna("").astype(str)

    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    # Movies with no overview have nothing meaningful to embed — drop them,
    # same as the notebook.
    df = df[df["overview"].str.strip() != ""].reset_index(drop=True)

    return df


if __name__ == "__main__":
    df = load_movies()
    print(f"Movies after cleaning: {len(df)}")
    print(df.isnull().sum())