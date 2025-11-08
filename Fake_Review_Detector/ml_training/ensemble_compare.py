# ml_training/ensemble_compare.py
import os
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score
import json
import re

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "cleaned_data.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

ENSEMBLE_WEIGHTS = {"tfidf": 0.4, "xgb": 0.6}  # default; override by models/ensemble_weights.json if exists

# try to import centralized cleaning
try:
    from backend.tools.preprocess import clean_text as clean_text_imported
except Exception:
    clean_text_imported = None

def fallback_clean(text):
    if not isinstance(text, str):
        return ""
    import re
    s = text.lower()
    s = re.sub(r"<.*?>", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def clean_text(text):
    if clean_text_imported is not None:
        try:
            return clean_text_imported(text)
        except Exception:
            return fallback_clean(text)
    return fallback_clean(text)

def load_labeled():
    import pandas as pd
    if not DATA_PATH.exists():
        raise FileNotFoundError("cleaned_data.csv missing; run prepare_dataset.py")
    df = pd.read_csv(DATA_PATH)
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    df["clean_text"] = df["review_text"].astype(str).apply(clean_text)
    return df

def load_weights():
    ew = ENSEMBLE_WEIGHTS
    weights_path = MODELS_DIR / "ensemble_weights.json"
    if weights_path.exists():
        try:
            with open(weights_path, "r") as f:
                data = json.load(f)
                ew.update(data)
        except Exception:
            pass
    return ew

def main(sample_n=None):
    df = load_labeled()
    if sample_n:
        df = df.sample(sample_n, random_state=42)
    texts = df["clean_text"].tolist()
    y = df["label"].values

    # Load tfidf pipeline
    tfidf_path = MODELS_DIR / "text_classifier.pkl"
    pipeline = joblib.load(tfidf_path) if tfidf_path.exists() else None

    # Load xgb & sbert
    xgb_path = MODELS_DIR / "xgb_fake_review_model.pkl"
    sbert_name_path = MODELS_DIR / "sbert_model_name.txt"
    xgb = None
    sbert = None
    if xgb_path.exists() and sbert_name_path.exists():
        xgb = joblib.load(xgb_path)
        with open(sbert_name_path, "r") as f:
            sbert_name = f.read().strip()
        from sentence_transformers import SentenceTransformer
        sbert = SentenceTransformer(sbert_name)

    # Predictions
    print("Running TF-IDF pipeline predictions...")
    tfidf_proba = pipeline.predict_proba(texts)[:, 1] if pipeline is not None else np.zeros(len(texts))
    tfidf_pred = (tfidf_proba >= 0.5).astype(int)

    if xgb is not None and sbert is not None:
        print("Encoding texts for SBERT (this may take a while)...")
        emb = sbert.encode(texts, show_progress_bar=False)
        xgb_proba = xgb.predict_proba(emb)[:, 1]
        xgb_pred = (xgb_proba >= 0.5).astype(int)
    else:
        xgb_proba = np.zeros(len(texts))
        xgb_pred = np.zeros(len(texts))

    # Ensemble
    weights = load_weights()
    w_tfidf = float(weights.get("tfidf", 0.5))
    w_xgb = float(weights.get("xgb", 0.5))
    ensemble_proba = (tfidf_proba * w_tfidf) + (xgb_proba * w_xgb)
    ensemble_pred = (ensemble_proba >= 0.5).astype(int)

    # Metrics
    def metrics(y_true, y_pred, proba):
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred)),
            "recall": float(recall_score(y_true, y_pred))
        }

    rows = []
    if pipeline is not None:
        rows.append({"model": "tfidf_logreg", **metrics(y, tfidf_pred, tfidf_proba)})
    if xgb is not None:
        rows.append({"model": "xgb_sbert", **metrics(y, xgb_pred, xgb_proba)})
    rows.append({"model": "ensemble", **metrics(y, ensemble_pred, ensemble_proba), "weights": f"tfidf:{w_tfidf},xgb:{w_xgb}"})

    out_df = pd.DataFrame(rows)
    out_path = REPORTS_DIR / "ensemble_comparison.csv"
    out_df.to_csv(out_path, index=False)
    print(f"✅ Ensemble comparison saved to: {out_path}")
    print(out_df.to_string(index=False))

if __name__ == "__main__":
    main()
