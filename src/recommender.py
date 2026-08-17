"""
recommender.py

Content-based recommender: wraps preprocessing + embedding + vector_db
into one object so app.py has a single thing to load and query.
Indexing (embedding all movies into ChromaDB) only needs to run once
per dataset version — subsequent app runs reuse the persisted chroma_db.
"""

import pandas as pd

from preprocessing import load_movies
from embedding import add_movie_text_column
from vector_db import get_or_create_collection, build_index, recommend_similar_movies, search_by_text


class ContentBasedRecommender:
    def __init__(self, movies_df: pd.DataFrame, reindex: bool = False):
        self.collection = get_or_create_collection()

        needs_index = reindex or self.collection.count() == 0
        if needs_index:
            self.df = build_index(movies_df, collection=self.collection)
        else:
            # Collection already populated from a previous run — just need
            # movie_text in memory so recommend_similar_movies can embed
            # the query movie without re-hitting Chroma.
            self.df = add_movie_text_column(movies_df)

    def recommend(self, movie_name: str, n: int = 10) -> pd.DataFrame:
        return recommend_similar_movies(movie_name, self.df, n=n, collection=self.collection)

    def search(self, query: str, n: int = 10) -> pd.DataFrame:
        return search_by_text(query, n_results=n, collection=self.collection)

    @property
    def movie_names(self):
        return sorted(self.df["movie_name"].unique().tolist())
