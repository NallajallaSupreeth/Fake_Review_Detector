# backend/tools/features.py
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

def load_tfidf_vectorizer(path: str):
    return joblib.load(path)

def tfidf_transform(vectorizer, texts):
    return vectorizer.transform(texts)

def load_sbert(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    return SentenceTransformer(model_name)

def sbert_encode(sbert_model, texts):
    return np.array(sbert_model.encode(texts, show_progress_bar=False))
