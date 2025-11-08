# ml_training/eval_metrics.py
import os
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import re

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "cleaned_data.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# try to import centralized cleaning
try:
    from backend.tools.preprocess import clean_text as clean_text_imported
except Exception:
    clean_text_imported = None

def fallback_clean(text):
    if not isinstance(text, str):
        return ""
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
    if not DATA_PATH.exists():
        raise FileNotFoundError("cleaned_data.csv missing; run prepare_dataset.py")
    df = pd.read_csv(DATA_PATH)
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    df["clean_text"] = df["review_text"].astype(str).apply(clean_text)
    return df

def evaluate_tfidf_model(pipeline, X_texts, y_true):
    y_pred = pipeline.predict(X_texts)
    y_proba = pipeline.predict_proba(X_texts)[:, 1]
    return y_pred, y_proba

def evaluate_xgb_model(xgb, sbert, texts, y_true, batch_size=256):
    # encode texts
    emb_batches = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        emb = sbert.encode(batch, show_progress_bar=False)
        emb_batches.append(emb)
    X_emb = np.vstack(emb_batches)
    y_pred = xgb.predict(X_emb)
    y_proba = xgb.predict_proba(X_emb)[:, 1]
    return y_pred, y_proba

def main():
    df = load_labeled()
    texts = df["clean_text"].tolist()
    y = df["label"].values
    print(f"Loaded {len(df)} labeled examples for evaluation.")

    results = []

    # TF-IDF model
    tfidf_path = MODELS_DIR / "text_classifier.pkl"
    if tfidf_path.exists():
        print("Evaluating TF-IDF + LogReg model...")
        pipeline = joblib.load(tfidf_path)
        y_pred, y_proba = evaluate_tfidf_model(pipeline, texts, y)
        results.append(("tfidf_logreg", y, y_pred, y_proba))
    else:
        print("[WARN] TF-IDF model not found.")

    # XGBoost + SBERT
    xgb_path = MODELS_DIR / "xgb_fake_review_model.pkl"
    sbert_name_path = MODELS_DIR / "sbert_model_name.txt"
    if xgb_path.exists() and sbert_name_path.exists():
        print("Evaluating XGBoost + SBERT model...")
        xgb = joblib.load(xgb_path)
        with open(sbert_name_path, "r") as f:
            sbert_name = f.read().strip()
        from sentence_transformers import SentenceTransformer
        sbert = SentenceTransformer(sbert_name)
        y_pred_xgb, y_proba_xgb = evaluate_xgb_model(xgb, sbert, texts, y)
        results.append(("xgb_sbert", y, y_pred_xgb, y_proba_xgb))
    else:
        print("[WARN] XGBoost or SBERT info not found.")

    # Create report
    report_rows = []
    for model_name, y_true, y_pred, y_proba in results:
        report = classification_report(y_true, y_pred, output_dict=True)
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred)
        rec = recall_score(y_true, y_pred)
        report_rows.append({
            "model": model_name,
            "accuracy": acc,
            "f1": f1,
            "precision": prec,
            "recall": rec,
            "details": str(report)[:1000]
        })

    report_df = pd.DataFrame(report_rows)
    out_csv = REPORTS_DIR / "model_evaluation_summary.csv"
    report_df.to_csv(out_csv, index=False)
    print(f"✅ Evaluation summary saved to: {out_csv}")
    print(report_df.to_string(index=False))

if __name__ == "__main__":
    main()
