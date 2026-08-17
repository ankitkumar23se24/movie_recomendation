"""
app.py

Streamlit UI for the content-based movie recommendation system
(matches movie_recommendation.ipynb: embeddings on movie_name + genre +
overview + director + cast, stored in ChromaDB, queried by movie similarity).

Run with: streamlit run app.py
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
from preprocessing import load_movies
from recommender import ContentBasedRecommender

st.set_page_config(page_title="Movie Recommender", layout="wide")


@st.cache_resource
def load_recommender():
    movies_df = load_movies()
    return ContentBasedRecommender(movies_df)


with st.spinner("Loading movie index... (first run embeds everything, may take a bit)"):
    recommender = load_recommender()

st.title("🎬 Movie Recommendation System")
st.caption("Content-based: finds movies with similar genre, plot, director, and cast.")

tab1, tab2 = st.tabs(["Similar Movies", "Search by Description"])

with tab1:
    st.subheader("Find Movies Similar To...")
    col1, col2 = st.columns([3, 1])
    with col1:
        movie_name = st.selectbox("Pick a movie", options=recommender.movie_names)
    with col2:
        n_recs = st.slider("How many", 5, 20, 10)

    if st.button("Recommend", type="primary"):
        with st.spinner("Finding similar movies..."):
            recs = recommender.recommend(movie_name, n=n_recs)
        if recs.empty:
            st.warning("No recommendations found for that movie.")
        else:
            st.dataframe(
                recs[["movie_name", "year", "genre", "director", "cast", "distance"]],
                width='stretch',
                hide_index=True,
            )

with tab2:
    st.subheader("Search by Description")
    st.caption('e.g. "witty heist movie" or "emotional father-daughter drama"')
    query = st.text_input("Describe what you're in the mood for")
    n_search = st.slider("Number of results", 5, 20, 10, key="search_n")

    if query:
        with st.spinner("Searching..."):
            results = recommender.search(query, n=n_search)
        if results.empty:
            st.warning("No matches found.")
        else:
            st.dataframe(
                results[["movie_name", "year", "genre", "director", "cast", "distance"]],
                width='stretch',
                hide_index=True,
            )