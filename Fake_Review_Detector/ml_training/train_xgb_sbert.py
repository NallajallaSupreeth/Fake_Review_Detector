# ml_training/train_xgb_sbert.py
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score
from tqdm.auto import tqdm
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

def load_labeled_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run prepare_dataset.py first.")
    df = pd.read_csv(DATA_PATH)
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    df["clean_text"] = df["review_text"].astype(str).apply(clean_text)
    return df

def main(sbert_model_name="all-MiniLM-L6-v2", test_size=0.2, random_state=42):
    print("Loading labeled dataset...")
    df = load_labeled_data()
    print(f"Examples: {len(df)}")

    X_texts = df["clean_text"].tolist()
    y = df["label"].values

    print(f"Loading SBERT model '{sbert_model_name}' (this may download weights)...")
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer(sbert_model_name)

    # Encode in batches to avoid memory blowup
    batch_size = 256
    embeddings = []
    for i in tqdm(range(0, len(X_texts), batch_size), desc="Encoding"):
        batch = X_texts[i:i+batch_size]
        emb = sbert.encode(batch, show_progress_bar=False)
        embeddings.append(emb)
    embeddings = np.vstack(embeddings)
    print("Embeddings shape:", embeddings.shape)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print("Training XGBoost classifier...")
    try:
        from xgboost import XGBClassifier
    except Exception as e:
        raise ImportError("xgboost is required. Install with `pip install xgboost`") from e

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        use_label_encoder=False,
        verbosity=1,
        random_state=random_state
    )

    xgb.fit(X_train, y_train)

    y_pred = xgb.predict(X_test)
    y_proba = xgb.predict_proba(X_test)[:, 1]

    print("Evaluation (XGBoost + SBERT):")
    print(classification_report(y_test, y_pred))
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))

    # Save model(s)
    xgb_path = MODELS_DIR / "xgb_fake_review_model.pkl"
    joblib.dump(xgb, xgb_path)
    print(f"✅ Saved XGBoost model to: {xgb_path}")

    # Save SBERT model name (so inference code knows which S-BERT to load)
    sbert_name_path = MODELS_DIR / "sbert_model_name.txt"
    with open(sbert_name_path, "w") as f:
        f.write(sbert_model_name)
    print(f"✅ Saved SBERT model name to: {sbert_name_path}")

if __name__ == "__main__":
    main()
