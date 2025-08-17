%pip install pd
%pip install kagglehub
%pip install streamlit

#train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

import kagglehub
from kagglehub import KaggleDatasetAdapter

path = kagglehub.dataset_download("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")

print("Path to dataset files:", path)


# train_model.py

#1
df = pd.read_csv('IMDB Dataset.csv')
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

#2
X_train, X_test, y_train, y_test = train_test_split(
    df['review'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

#3
pipeline = make_pipeline(
    TfidfVectorizer(max_features=20000, ngram_range=(1,2)),
    LogisticRegression(max_iter=1200)
)

print("Treinando modelo...")
pipeline.fit(X_train, y_train)

#4
pred = pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

#5
joblib.dump(pipeline, 'sentiment_model.joblib')
print("Modelo salvo em sentiment_model.joblib")

import streamlit as st
import joblib
import os
import requests

#configuração da API TMDB

TMDB_API_KEY = ("SUA CHAVE AQUI")
if not TMDB_API_KEY:
  raise ValueError("Defina a TMDB_API_KEY antes de buscar reviews")

#funções para buscar filmes e reviews

def search_movie(query):
  url = "https://api.themoviedb.org/3/search/movie"
  params = {"api_key": TMDB_API_KEY, "query": query, "language": "pt-BR"}
  r = requests.get(url, params=params)
  data = r.json()
  results = data.get("results",[])
  return results[0] if results else None

def get_reviews(movie_id, max_reviews=50):
  #busca críticas de um filme pelo ID na API TMDB

  reviews = []
  page = 1
  while len(reviews) < max_reviews:
    url = f"https://api.themoviedb.org/3/search/movie/{movie_id}/reviews"
    params = {"api_key": TMDB_API_KEY, "page": page}
    r = requests.get(url, params=params)
    data = r.json()
    results = data.get("results", [])
    if not results:
      break
    for item in results:
      content = item.get("content","")
      if content:
        reviews.append(content)
        if len(reviews) >= max_reviews:
          break

    if page >= data.get("total_pages", 1):
      break
    page += 1

  return reviews

#carregar modelo treinado

try:
  model = joblib.load('sentiment_model.joblib')
except:
  st.error("Não foi possível carregar 'sentiment_model.joblib'.Treine o modelo primeiro.")
  st.stop()

#interface streamlit

st.set_page_config(page_title="Classificador de Sentimentos - Filmes")
st.title("Classificador de Sentimentos de Avaliações de Filmes")

movie_name = st.text_input("Digite o nome do filme")

if st.button("Analisar"):
  if not TMDB_API_KEY:
    st.error("É necessário definir TMDB_API_KEY para buscar críticas automaticamente")
  else:
    with st.spinner("Buscando filme..."):
      movie = search_movie(movie_name)

    if not movie:
      st.error("Filme não encontrado no TMDB")
    else:
      st.subheader(f"{movie.get('title')} ({movie.get('release_date', '')[:4]})")
      poster_path = movie.get('poster_path')
      if poster_path:
        st.image("https://image.tmdb.org/t/p/w300" + poster_path, width=200)

      with st.spinner("Buscando reviews..."):
        reviews = get_reviews(movie['id'], max_reviews=40)

      if not reviews:
        st.info("Não foram encontradas reviews para este filme.")

      else:
        probs = model.predict_proba(reviews)
        pos_probs = probs[:, 1]
        is_positive = pos_probs >= 0.5
        pct_positive = float(is_positive.mean() * 100)

        st.metric("Percentual de avaliações positivas", f"{pct_positive:1f}%")
        st.progress(int(pct_positive))

        if pct_positive >= 60:
          verdict = "Avaliação geral: Positiva"
        elif pct_positive >= 40:
          verdict = "Avaliação mista: Mista"
        else:
          verdict = "Avaliação geral: Negativa"

        st.write(f"**{verdict}**")
        st.markdown("---")

        st.write("Exemplos de reviews(com probabilidade positiva):")
        for i, rev in enumerate(reviews[:6]):
          st.write(f"**{i + 1} - {pos_probs[i]:.2}**")
          st.write(rev)
          st.write("---")
