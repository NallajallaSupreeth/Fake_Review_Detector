# ml_training/train_shap_kernel_fallback.py
import os, pickle, sys
import numpy as np, pandas as pd

try:
    import shap
except Exception as e:
    print("Install shap in your venv: pip install shap")
    raise

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

MODEL_PATH = "models/xgb_fake_review_model.pkl"
SBERT_NAME_FILE = "models/sbert_embedding_model.txt"
EXPLAINER_OUT = "models/shap_explainer.pkl"

def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def read_sbert_name():
    if os.path.exists(SBERT_NAME_FILE):
        with open(SBERT_NAME_FILE) as f:
            return f.read().strip()
    return None

def find_data():
    for c in ("data/cleaned_data.csv","data/fake_reviews_dataset.csv","data/yelp_reviews_dataset.csv"):
        if os.path.exists(c):
            return c
    return None

def get_texts(n=200):
    p = find_data()
    if not p:
        raise RuntimeError("No data CSV found")
    df = pd.read_csv(p)
    for col in ("review_text","text","review"):
        if col in df.columns:
            texts = df[col].dropna().astype(str)
            return texts.sample(min(n,len(texts)), random_state=42).tolist()
    # fallback
    return df.select_dtypes(include=["object"]).iloc[:,0].dropna().astype(str).sample(min(n, len(df)), random_state=42).tolist()

# top-level function so pickling works
def predict_proba_fn(model, X):
    # model may be sklearn wrapper or xgboost.Booster
    # try model.predict_proba
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    else:
        try:
            # if it's xgboost.Booster, need DMatrix input
            import xgboost as xgb
            d = xgb.DMatrix(X)
            preds = model.predict(d)  # returns margin or prob depending on booster
            # if single-column, wrap appropriately
            if preds.ndim == 1:
                # treat as probability of positive class
                return np.vstack([1 - preds, preds]).T
            return preds
        except Exception as e:
            raise RuntimeError(f"Model not callable via predict_proba: {e}")

def main():
    if not os.path.exists(MODEL_PATH):
        print("No XGBoost model at", MODEL_PATH); return
    model = load_model(MODEL_PATH)
    sbert_name = read_sbert_name()
    texts = get_texts(200)
    if sbert_name is None or SentenceTransformer is None:
        raise RuntimeError("SBERT name missing or sentence-transformers not installed. Create models/sbert_embedding_model.txt and install sentence-transformers")

    encoder = SentenceTransformer(sbert_name)
    embeddings = encoder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    print("Embeddings shape:", embeddings.shape)

    # background: small subset
    background = embeddings[:25]

    # wrap predict_proba as top-level function with bound model via lambda replacement using functools.partial
    from functools import partial
    model_predict = partial(predict_proba_fn, model)

    # Build KernelExplainer (slow)
    explainer = shap.KernelExplainer(model_predict, background)
    # try saving with dill
    try:
        import dill
        with open(EXPLAINER_OUT, "wb") as f:
            dill.dump(explainer, f)
        print("Saved KernelExplainer via dill to", EXPLAINER_OUT)
    except Exception as e:
        # try pickle
        with open(EXPLAINER_OUT, "wb") as f:
            pickle.dump(explainer, f)
        print("Saved KernelExplainer via pickle to", EXPLAINER_OUT)

if __name__ == "__main__":
    main()
