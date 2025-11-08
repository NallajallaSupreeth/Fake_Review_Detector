"""
ml_training/train_shap_explainer.py

Creates and saves a SHAP explainer to models/shap_explainer.pkl.

Behavior:
 - If models/tfidf_vectorizer.pkl and models/text_classifier.pkl (sklearn linear model)
   are present, it will build a LinearExplainer using TF-IDF feature matrix.
 - Else if models/xgb_fake_review_model.pkl is present, it will build a TreeExplainer for XGBoost.
   If the XGBoost model requires SBERT embeddings, the script will load the SentenceTransformer
   model referenced in models/sbert_embedding_model.txt (if present) to encode text.
 - Uses a small sample from data/cleaned_data.csv (or data/fake_reviews_dataset.csv fallback)
   to initialize the explainer.
 - Saves explainer to models/shap_explainer.pkl (overwrites if exists).
"""

import os
import pickle
import sys
from typing import Optional

import numpy as np
import pandas as pd

# sentence-transformers only needed for SBERT -> embeddings
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None  # type: ignore

CANDIDATE_MODELS = {
    "tfidf_logreg": {
        "vectorizer": "models/tfidf_vectorizer.pkl",
        "model": "models/text_classifier.pkl",
    },
    "xgb_sbert": {
        "model": "models/xgb_fake_review_model.pkl",
        "sbert_name_file": "models/sbert_embedding_model.txt",
    },
}
EXPLAINER_PATH = "models/shap_explainer.pkl"
SAMPLE_SIZE = 500  # modest sample for background data


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def find_data_file() -> Optional[str]:
    candidates = [
        "data/cleaned_data.csv",
        "data/fake_reviews_dataset.csv",
        "data/yelp_reviews_dataset.csv",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def sample_texts(path: str, n: int = SAMPLE_SIZE):
    df = pd.read_csv(path)
    for col in ("review_text", "text", "review"):
        if col in df.columns:
            texts = df[col].dropna().astype(str)
            if len(texts) == 0:
                break
            return texts.sample(min(n, len(texts)), random_state=42).tolist()
    str_cols = df.select_dtypes(include=["object"]).columns
    if len(str_cols) > 0:
        texts = df[str_cols[0]].dropna().astype(str)
        return texts.sample(min(n, len(texts)), random_state=42).tolist()
    return []


def build_explainer_for_tfidf(vectorizer, model, sample_texts):
    """
    Build a SHAP LinearExplainer for TF-IDF + linear model.
    Avoids creating non-picklable lambdas.
    """
    import shap  # lazy import
    X = vectorizer.transform(sample_texts)
    try:
        explainer = shap.LinearExplainer(model, X, feature_dependence="independent")
    except Exception as e:
        # If LinearExplainer fails (rare for linear models), raise and let caller handle.
        raise RuntimeError(f"LinearExplainer failed: {e}")
    return explainer


def build_explainer_for_xgb(xgb_model):
    """
    Build a SHAP TreeExplainer for a tree-based model (XGBoost).
    Do NOT fall back to KernelExplainer (avoids non-picklable closures).
    """
    import shap  # lazy import
    explainer = shap.TreeExplainer(xgb_model)
    return explainer


def try_save_explainer(explainer, path: str):
    """
    Try to pickle the explainer; if pickle fails, try dill as a fallback.
    """
    try:
        with open(path, "wb") as f:
            pickle.dump(explainer, f)
        print(f"✅ Saved SHAP explainer to {path} (pickle).")
        return True
    except Exception as e_pickle:
        print(f"WARNING: pickle.dump failed: {e_pickle}")
        try:
            import dill  # type: ignore
        except Exception:
            print("dill not installed. Install it with `pip install dill` to enable fallback serialization.")
            return False
        try:
            with open(path, "wb") as f:
                dill.dump(explainer, f)
            print(f"✅ Saved SHAP explainer to {path} (dill fallback).")
            return True
        except Exception as e_dill:
            print(f"ERROR: dill.dump also failed: {e_dill}")
            return False


def infer_model_input_dim(xgb_model) -> Optional[int]:
    """Try to infer expected input dimension from the XGBoost model object."""
    try:
        if hasattr(xgb_model, "n_features_in_"):
            return int(xgb_model.n_features_in_)
    except Exception:
        pass
    try:
        if hasattr(xgb_model, "get_booster"):
            booster = xgb_model.get_booster()
            if hasattr(booster, "feature_names") and booster.feature_names is not None:
                return len(booster.feature_names)
            if hasattr(booster, "num_feature"):
                return int(getattr(booster, "num_feature"))
            if hasattr(booster, "num_features"):
                return int(getattr(booster, "num_features"))
    except Exception:
        pass
    try:
        if hasattr(xgb_model, "feature_names") and xgb_model.feature_names is not None:
            return len(xgb_model.feature_names)
    except Exception:
        pass
    return None


def main():
    # Ensure script runs relative to project root (so data/models paths resolve)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, os.pardir))
    os.chdir(project_root)
    print(f"📂 Working directory set to project root: {project_root}")
    print("→ Building SHAP explainer...")

    data_path = find_data_file()
    if data_path is None:
        print("ERROR: No data CSV found in data/*.csv. Please provide data/cleaned_data.csv or similar.")
        sys.exit(1)

    texts = sample_texts(data_path, n=SAMPLE_SIZE)
    if len(texts) == 0:
        print("ERROR: Could not extract text samples from the dataset.")
        sys.exit(1)

    # 1) Prefer TF-IDF + LinearExplainer if present
    tfidf_path = CANDIDATE_MODELS["tfidf_logreg"]["vectorizer"]
    tf_model_path = CANDIDATE_MODELS["tfidf_logreg"]["model"]
    if os.path.exists(tfidf_path) and os.path.exists(tf_model_path):
        print("Detected TF-IDF + Linear model artifacts. Attempting TF-IDF LinearExplainer...")
        try:
            vectorizer = load_pickle(tfidf_path)
            model = load_pickle(tf_model_path)
        except Exception as e:
            print(f"ERROR loading TF-IDF artifacts: {e}")
            vectorizer = None
            model = None

        if vectorizer is not None and model is not None:
            try:
                explainer = build_explainer_for_tfidf(vectorizer, model, texts)
                if try_save_explainer(explainer, EXPLAINER_PATH):
                    return
                else:
                    print("Failed to save TF-IDF explainer.")
            except Exception as e:
                print(f"Failed to build TF-IDF LinearExplainer: {e}")

    # 2) Try XGBoost + SBERT path
    xgb_path = CANDIDATE_MODELS["xgb_sbert"]["model"]
    if os.path.exists(xgb_path):
        print("Detected XGBoost model artifact. Attempting XGBoost TreeExplainer...")
        try:
            xgb_model = load_pickle(xgb_path)
        except Exception as e:
            print(f"ERROR loading XGBoost model: {e}")
            xgb_model = None

        if xgb_model is not None:
            expected_dim = infer_model_input_dim(xgb_model)
            if expected_dim:
                print(f"Model inference: expected input features ≈ {expected_dim}")
            else:
                print("Could not infer model input dimension automatically.")

            # Try to get SBERT model name and produce embeddings if available
            sbert_name_file = CANDIDATE_MODELS["xgb_sbert"].get("sbert_name_file")
            sbert_model_name = None
            if sbert_name_file and os.path.exists(sbert_name_file):
                try:
                    with open(sbert_name_file, "r") as f:
                        sbert_model_name = f.read().strip()
                        print(f"SBERT model name found: {sbert_model_name}")
                except Exception:
                    sbert_model_name = None

            embeddings = None
            if sbert_model_name:
                if SentenceTransformer is None:
                    print("ERROR: sentence-transformers not installed in this environment. Install it and re-run.")
                else:
                    try:
                        encoder = SentenceTransformer(sbert_model_name)
                        embeddings = encoder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
                        print(f"Encoded {len(embeddings)} texts into embeddings of shape {embeddings.shape}.")
                    except Exception as e:
                        print(f"WARNING: SBERT encoding failed: {e}")
                        embeddings = None

            # If embeddings exist and don't match expected dim, warn but continue
            if embeddings is not None and expected_dim is not None and embeddings.shape[1] != expected_dim:
                print(f"WARNING: embeddings dim {embeddings.shape[1]} != model expected {expected_dim}")

            # Build TreeExplainer (no KernelExplainer fallback).
            try:
                explainer = build_explainer_for_xgb(xgb_model)
            except Exception as e:
                print(f"Failed to instantiate TreeExplainer: {e}")
                explainer = None

            if explainer is not None:
                if try_save_explainer(explainer, EXPLAINER_PATH):
                    return
                else:
                    print("Failed to save XGBoost explainer.")
            else:
                print("TreeExplainer could not be created for the XGBoost model.")

    print("ERROR: Could not build a SHAP explainer from available artifacts.")
    print("Make sure one of the following is present:")
    print(" - TF-IDF vectorizer at models/tfidf_vectorizer.pkl and a linear classifier at models/text_classifier.pkl")
    print(" - XGBoost model at models/xgb_fake_review_model.pkl (optional: models/sbert_embedding_model.txt with SBERT name)")
    sys.exit(2)


if __name__ == "__main__":
    main()
