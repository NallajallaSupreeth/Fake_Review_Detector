# ml_training/train_tfidf_logreg.py
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
import re
import nltk

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "cleaned_data.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# try to use centralized preprocess if available
try:
    from backend.tools.preprocess import clean_text as clean_text_imported
except Exception:
    clean_text_imported = None

# fallback simple cleaner
def fallback_clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = text.lower()
    s = re.sub(r"<.*?>", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def clean_text(text: str) -> str:
    if clean_text_imported is not None:
        try:
            return clean_text_imported(text)
        except Exception:
            return fallback_clean(text)
    else:
        return fallback_clean(text)

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run prepare_dataset.py first.")
    df = pd.read_csv(DATA_PATH)
    # Keep only labeled rows for supervised training
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    df["clean_text"] = df["review_text"].astype(str).apply(clean_text)
    X = df["clean_text"].tolist()
    y = df["label"].values
    return X, y

def main():
    print("Loading data...")
    X, y = load_data()
    print(f"Loaded {len(X)} labeled examples.")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Pipeline
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ("clf", LogisticRegression(solver="liblinear", random_state=42))
    ])

    print("Training TF-IDF + LogisticRegression...")
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    print("Evaluation:")
    print(classification_report(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))

    # Save pipeline
    OUT_PATH = MODELS_DIR / "text_classifier.pkl"
    joblib.dump(pipeline, OUT_PATH)
    print(f"✅ Saved TF-IDF+LogReg pipeline to: {OUT_PATH}")

if __name__ == "__main__":
    main()
