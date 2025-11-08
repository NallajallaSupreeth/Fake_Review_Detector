# backend/tools/explain.py
import os
import pickle
from typing import Dict, List, Optional

import numpy as np

# NOTE: import shap and sentence-transformers lazily inside functions to avoid import-time cost


def _load_shap_explainer(path: str = "models/shap_explainer.pkl"):
    """Load a pickled SHAP explainer if present, otherwise return None."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            explainer = pickle.load(f)
        return explainer
    except Exception:
        return None


def _get_vectorizer_feature_names(vectorizer) -> Optional[np.ndarray]:
    """Return feature name array from a vectorizer if available."""
    try:
        names = vectorizer.get_feature_names_out()
        return np.array(names)
    except Exception:
        return None


def _compute_shap_values_for_input(
    explainer,
    X,
) -> Optional[np.ndarray]:
    """
    Given a loaded explainer and a feature matrix X (1 x n_features),
    attempt to extract shap values in a consistent numpy array shape (n_features,).
    Returns None on failure.
    """
    if explainer is None:
        return None

    try:
        # Old-style API
        if hasattr(explainer, "shap_values"):
            vals = explainer.shap_values(X)
            # shap_values may return a list (for multiclass) or array
            if isinstance(vals, list):
                vals_arr = vals[1] if len(vals) > 1 else vals[0]
            else:
                vals_arr = vals
            # convert sparse to dense if needed
            if hasattr(vals_arr, "toarray"):
                vals_arr = vals_arr.toarray()
            vals_arr = np.array(vals_arr)
            # normalize shapes
            if vals_arr.ndim == 2 and vals_arr.shape[0] == 1:
                return vals_arr.flatten()
            if vals_arr.ndim == 1:
                return vals_arr
            return vals_arr.flatten()
        # Newer API: explainer(X) -> Explanation object with .values
        elif callable(explainer):
            res = explainer(X)
            if hasattr(res, "values"):
                vals = np.array(res.values)
                if vals.ndim == 2 and vals.shape[0] == 1:
                    return vals.flatten()
                if vals.ndim == 1:
                    return vals
                return vals.flatten()
    except Exception:
        return None


def _top_shap_features_from_values(
    shap_values: np.ndarray,
    feature_names: Optional[np.ndarray],
    top_k: int = 5,
) -> List[str]:
    """
    Convert a shap_values vector and feature_names into a human-readable list:
    e.g. ["excellent (+0.23)", "battery (+0.12)", "short text (-0.09)"]
    If feature_names is None, refer to embedding indices.
    """
    if shap_values is None:
        return []

    shap_values = np.array(shap_values).flatten()
    if shap_values.size == 0:
        return []

    idx_sorted = np.argsort(np.abs(shap_values))[::-1][:top_k]
    out = []
    for idx in idx_sorted:
        val = float(shap_values[idx])
        sign = "+" if val >= 0 else "-"
        if feature_names is not None and idx < len(feature_names):
            name = feature_names[idx]
        else:
            name = f"dim_{idx}"
        out.append(f"{name} ({sign}{abs(val):.3f})")
    return out


def _load_sbert_model_name(path: str = "models/sbert_embedding_model.txt") -> Optional[str]:
    """Read SBERT model name if the file exists."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            name = f.read().strip()
            return name or None
    except Exception:
        return None


def _encode_with_sbert(texts: List[str], sbert_model_name: str):
    """
    Encode texts using sentence-transformers. Returns numpy array of embeddings.
    This function imports SentenceTransformer lazily and raises informative errors.
    """
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "sentence-transformers not available in this environment. "
            "Install it with `pip install sentence-transformers`."
        ) from exc

    if not sbert_model_name:
        raise ValueError("No SBERT model name provided.")
    encoder = SentenceTransformer(sbert_model_name)
    emb = encoder.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return emb


def generate_explanation(
    ml_results: Dict,
    heuristics: Dict,
    behavior: Optional[Dict] = None,
    similarity: Optional[Dict] = None,
    *,
    text: Optional[str] = None,
    model=None,
    vectorizer=None,
    shap_explainer_path: str = "models/shap_explainer.pkl",
    shap_top_k: int = 5,
) -> str:
    """
    Synthesize a textual explanation from multiple signals and — if possible —
    include top SHAP feature contributions.

    Args:
        ml_results: dictionary with model outputs. Expected keys: "ensemble_prob", "fake_prob", etc.
        heuristics: dictionary with heuristic flags, expected key "flags" -> list[str].
        behavior: optional behavior/anomaly dict (key "anomalies").
        similarity: optional similarity/anomaly dict (key "anomalies").
        text: optional single review text to be explained (required for SHAP to run on text).
        model: optional ML model object (not strictly required if SHAP explainer encapsulates model).
        vectorizer: optional TF-IDF vectorizer (needed to map SHAP values to token names).
        shap_explainer_path: path to a pickled SHAP explainer.
        shap_top_k: maximum number of top features to include.

    Returns:
        A human-readable explanation string.
    """

    parts: List[str] = []

    # heuristics
    if heuristics and heuristics.get("flags"):
        parts.append(f"Heuristics: {', '.join(heuristics['flags'])}.")

    # behavior anomalies
    if behavior and behavior.get("anomalies"):
        parts.append(f"Behavioral anomalies: {', '.join(behavior['anomalies'])}.")

    # similarity anomalies
    if similarity and similarity.get("anomalies"):
        parts.append(f"Similarity issues: {', '.join(similarity['anomalies'])}.")

    # label & probability
    prob = float(ml_results.get("ensemble_prob") or ml_results.get("fake_prob") or 0.0)
    if prob > 0.8:
        label = "🚩 FAKE"
    elif prob > 0.5:
        label = "⚠️ SUSPICIOUS"
    else:
        label = "✅ GENUINE"

    # Attempt to compute SHAP-based feature contributions if text + shap explainer exist
    shap_part = ""
    if text is not None:
        explainer = _load_shap_explainer(shap_explainer_path)
        if explainer is not None:
            try:
                # prepare feature matrix X depending on vectorizer or model type
                X = None
                feature_names = None

                # 1) If TF-IDF vectorizer present, use it
                if vectorizer is not None:
                    try:
                        X = vectorizer.transform([text])
                        feature_names = _get_vectorizer_feature_names(vectorizer)
                    except Exception:
                        X = None
                        feature_names = None

                # 2) If model exposes an encoder (e.g., model.encode for SBERT), use it
                if X is None and model is not None:
                    try:
                        if hasattr(model, "encode") and callable(model.encode):
                            X = model.encode([text])
                    except Exception:
                        X = None

                # 3) If still None, try to use saved SBERT model name to encode
                if X is None:
                    sbert_name = _load_sbert_model_name()
                    if sbert_name is not None:
                        try:
                            X = _encode_with_sbert([text], sbert_name)
                        except Exception:
                            X = None

                # 4) If X found, compute shap values
                shap_values = None
                if X is not None:
                    shap_values = _compute_shap_values_for_input(explainer, X)

                # 5) otherwise, try passing raw text array (some explainers wrap encoding logic)
                if shap_values is None:
                    try:
                        shap_values = _compute_shap_values_for_input(explainer, np.array([text]))
                    except Exception:
                        shap_values = None

                # 6) Map shap values to readable features / dimensions
                if shap_values is not None:
                    # If we encoded using SBERT, there are no human-friendly feature names
                    if feature_names is None and X is not None:
                        # If X is an embedding matrix, create generic dim names
                        try:
                            n_feats = int(np.array(shap_values).flatten().shape[0])
                            feature_names = None  # keep None so dims will be named dim_#
                        except Exception:
                            feature_names = None

                    top_feats = _top_shap_features_from_values(shap_values, feature_names, top_k=shap_top_k)
                    if top_feats:
                        shap_part = "Top contributing features: " + ", ".join(top_feats) + "."
            except Exception:
                # On any SHAP error, skip shap details but keep other parts of explanation
                shap_part = ""

    if shap_part:
        parts.append(shap_part)

    # assemble final message
    body = " ".join(parts).strip()
    if body:
        return f"{label} — Probability={prob:.2f}. {body}"
    else:
        return f"{label} — Probability={prob:.2f}."
