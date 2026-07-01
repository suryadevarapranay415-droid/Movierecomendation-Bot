import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Movie Dataset
# -----------------------------

movies = pd.DataFrame({
    "Title": [
        "Inception",
        "Interstellar",
        "The Dark Knight",
        "Avengers Endgame",
        "Iron Man",
        "Spider-Man: Homecoming",
        "Doctor Strange",
        "The Matrix",
        "John Wick",
        "Titanic"
    ],

    "Description": [
        "A thief enters dreams to steal valuable secrets.",
        "Astronauts travel through a wormhole to save humanity.",
        "Batman battles the Joker to protect Gotham City.",
        "The Avengers unite to defeat Thanos and restore the universe.",
        "A billionaire builds a powerful armored suit to become Iron Man.",
        "Peter Parker balances school life with superhero responsibilities.",
        "A surgeon learns magical powers to protect Earth.",
        "A hacker discovers reality is a computer simulation.",
        "A retired assassin seeks revenge after losing his dog.",
        "A romantic love story aboard a sinking ship."
    ]
})

# -----------------------------
# Load Embedding Model
# -----------------------------

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# -----------------------------
# Create Embeddings
# -----------------------------

embeddings = model.encode(movies["Description"].tolist())

# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")

st.title("🎬 Movie Recommender Bot")

st.write("Select a movie and get similar movie recommendations.")

selected_movie = st.selectbox(
    "Choose a Movie",
    movies["Title"]
)

if st.button("Recommend Movies"):

    movie_index = movies[movies["Title"] == selected_movie].index[0]

    similarity = cosine_similarity(
        [embeddings[movie_index]],
        embeddings
    )[0]

    recommended = similarity.argsort()[::-1][1:6]

    st.success("Top 5 Recommended Movies")

    for i in recommended:

        st.subheader(movies.iloc[i]["Title"])

        st.write(movies.iloc[i]["Description"])

        st.write(f"Similarity Score: {similarity[i]:.2f}")

        st.markdown("---")
