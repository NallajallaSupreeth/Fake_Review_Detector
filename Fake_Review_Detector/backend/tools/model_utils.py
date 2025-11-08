# backend/tools/model_utils.py
import os
import joblib
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from .preprocess import clean_text
from .ensemble import weighted_ensemble

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"

# Lazy caches
_cache = {}

def load_tfidf_pipeline():
    path = MODELS_DIR / "text_classifier.pkl"
    if "tfidf" not in _cache:
        _cache["tfidf"] = joblib.load(path)
    return _cache["tfidf"]

def load_xgb_sbert():
    if "xgb" in _cache and "sbert" in _cache:
        return _cache["xgb"], _cache["sbert"]

    xgb_path = MODELS_DIR / "xgb_fake_review_model.pkl"
    sbert_name_path = MODELS_DIR / "sbert_model_name.txt"

    if not xgb_path.exists() or not sbert_name_path.exists():
        raise FileNotFoundError("SBERT or XGBoost model not found. Train first.")

    xgb = joblib.load(xgb_path)
    with open(sbert_name_path, "r") as f:
        model_name = f.read().strip()
    sbert = SentenceTransformer(model_name)

    _cache["xgb"] = xgb
    _cache["sbert"] = sbert
    return xgb, sbert

def predict_tfidf(text: str) -> float:
    pipe = load_tfidf_pipeline()
    cleaned = clean_text(text)
    prob = float(pipe.predict_proba([cleaned])[0][1])
    return round(prob, 4)

def predict_xgb_sbert(text: str) -> float:
    xgb, sbert = load_xgb_sbert()
    emb = sbert.encode([clean_text(text)], show_progress_bar=False)
    prob = float(xgb.predict_proba(emb)[0][1])
    return round(prob, 4)

def predict_ensemble(text: str, w_tfidf=0.4, w_xgb=0.6):
    p1 = predict_tfidf(text)
    p2 = predict_xgb_sbert(text)
    result = weighted_ensemble(p1, p2, w_tfidf, w_xgb)
    return {
        "tfidf_prob": p1,
        "xgb_prob": p2,
        "ensemble_prob": result["ensemble_prob"],
        "label": result["label"]
    }
