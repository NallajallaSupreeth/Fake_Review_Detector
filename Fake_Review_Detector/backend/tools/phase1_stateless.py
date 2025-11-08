# backend/tools/phase1_stateless.py
"""
phase1_stateless.py

Text classifier and heuristic analyzer helpers (Software 2.0 + 1.0).
- Loads a saved text classification pipeline or a (tfidf_vectorizer + classifier) pair.
- Exposes run_text_classifier(text) -> dict
- Exposes run_heuristic_analyzer(text) -> dict

Place this file under: backend/tools/phase1_stateless.py
"""

from __future__ import annotations

import os
import re
import pickle
import joblib
import logging
from functools import lru_cache
from typing import Dict, Optional, List

import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# --- Logging setup ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("phase1_stateless")

# --- NLTK Setup (safe attempt) ---
# Note: if these are missing you'll see guidance in the logs
try:
    _ = word_tokenize("test")
    _ = stopwords.words("english")
except LookupError:
    logger.info("NLTK data missing: attempting to download minimal resources (punkt, stopwords, wordnet, omw-1.4).")
    try:
        nltk.download("punkt")
        nltk.download("stopwords")
        nltk.download("wordnet")
        nltk.download("omw-1.4")
    except Exception as e:
        logger.warning("Automatic NLTK download failed. Please run manually if tokenization/stopwords fail: "
                       "`python -m nltk.downloader punkt stopwords wordnet omw-1.4`. Error: %s", e)

try:
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = set()
    logger.warning("Could not load NLTK stopwords; proceeding with empty stopword set.")

# --- Heuristic config ---
GENERIC_PHRASES = [
    "best product", "great product", "amazing product", "love this",
    "highly recommend", "must buy", "just buy it", "wow", "excellent"
]

# --- Model artifacts (relative to project root) ---
# These should exist in your repo under /models/
TEXT_MODEL_PATH = os.path.join("models", "text_classifier.pkl")     # joblib or pickle
TFIDF_PATH = os.path.join("models", "tfidf_vectorizer.pkl")         # optional separate vectorizer

# Cached loader to avoid repeated IO
@lru_cache(maxsize=1)
def _load_model_and_vectorizer():
    """
    Attempt to load a pipeline or separate vectorizer+model.
    Returns (model_obj_or_pipeline, vectorizer_or_None, source_str).
    """
    model = None
    vectorizer = None
    source = "none"
    # Try joblib first (works for sklearn pipelines and model objects)
    if os.path.exists(TEXT_MODEL_PATH):
        try:
            model = joblib.load(TEXT_MODEL_PATH)
            source = "joblib"
            logger.info("Loaded text classifier via joblib from %s", TEXT_MODEL_PATH)
        except Exception as e_joblib:
            logger.warning("joblib.load failed for %s: %s. Trying pickle...", TEXT_MODEL_PATH, e_joblib)
            try:
                with open(TEXT_MODEL_PATH, "rb") as f:
                    model = pickle.load(f)
                source = "pickle"
                logger.info("Loaded text classifier via pickle from %s", TEXT_MODEL_PATH)
            except Exception as e_pickle:
                logger.error("Failed to load model via pickle: %s", e_pickle)
                model = None

    # If vectorizer exists, try to load it (optional)
    if os.path.exists(TFIDF_PATH):
        try:
            vectorizer = joblib.load(TFIDF_PATH)
            logger.info("Loaded TF-IDF vectorizer from %s", TFIDF_PATH)
        except Exception:
            try:
                with open(TFIDF_PATH, "rb") as f:
                    vectorizer = pickle.load(f)
                logger.info("Loaded TF-IDF vectorizer via pickle from %s", TFIDF_PATH)
            except Exception as e:
                logger.warning("Failed to load TF-IDF vectorizer: %s", e)
                vectorizer = None

    # If model is None but vectorizer exists, keep vectorizer loaded and warn
    if model is None and vectorizer is not None:
        logger.warning("TF-IDF vectorizer loaded but text classifier model not found.")

    if model is None:
        logger.warning("No text classifier model loaded. Please train and save to %s", TEXT_MODEL_PATH)

    return model, vectorizer, source


def _normalize_text(text: str) -> str:
    """
    Basic normalization: lowercasing, remove non-alphanumeric (except spaces),
    collapse whitespace.
    """
    if not isinstance(text, str):
        text = str(text or "")
    txt = text.strip()
    # keep punctuation? remove all non-alphanumeric except spaces
    txt = re.sub(r"[^A-Za-z0-9\s]", " ", txt)
    txt = re.sub(r"\s+", " ", txt)
    return txt.lower()


def run_text_classifier(text: str) -> Dict:
    """
    Run the pre-loaded text classifier on `text` and return a dictionary:
        {
            "fake_probability": float (0.0-1.0) or None,
            "label": "FAKE"/"SUSPICIOUS"/"GENUINE"/"UNKNOWN",
            "source": "joblib"|"pickle"|"pipeline"|"custom"|"none",
            "error": optional error string
        }

    The function is defensive: if the pipeline is a sklearn pipeline it will call
    `predict_proba`. If the loaded artifact is a vectorizer+separate classifier,
    it will vectorize then call predict_proba. If predict_proba is unavailable,
    it will try `predict` and map to 0/1.
    """
    model, vectorizer, source = _load_model_and_vectorizer()

    if model is None:
        return {"fake_probability": None, "label": "UNKNOWN", "source": source, "error": "Model not loaded"}

    text_clean = _normalize_text(text)

    try:
        # If the loaded object is a pipeline (has transform/predict_proba)
        prob = None
        if hasattr(model, "predict_proba"):
            # Model likely expects raw text list if it's a pipeline, otherwise vectorizer may be needed
            try:
                # try passing raw text (pipeline that includes vectorizer)
                prob = model.predict_proba([text_clean])[0][1]
                src = "pipeline"
            except Exception:
                # fallback: if we loaded a separate vectorizer, transform first
                if vectorizer is not None and hasattr(model, "predict_proba"):
                    X = vectorizer.transform([text_clean])
                    prob = model.predict_proba(X)[0][1]
                    src = "vectorizer+model"
                else:
                    # if model has predict_proba but pipeline call failed, try using predict and map to prob 0/1
                    try:
                        pred = model.predict([text_clean])[0]
                        prob = float(pred)
                        src = "predict-as-prob"
                    except Exception:
                        prob = None
                        src = "unknown"
        else:
            # model without predict_proba: perhaps a custom callable that returns probability
            if callable(model):
                try:
                    out = model([text_clean])
                    # attempt to interpret output
                    if isinstance(out, (list, tuple, np.ndarray)):
                        prob = float(out[0])
                    elif isinstance(out, dict) and "probability" in out:
                        prob = float(out["probability"])
                    else:
                        prob = None
                except Exception:
                    prob = None
            else:
                prob = None
                src = source

        if prob is None:
            return {"fake_probability": None, "label": "UNKNOWN", "source": src, "error": "Model did not return a probability"}
        # clamp and round
        prob = max(0.0, min(1.0, float(prob)))
        label = "GENUINE"
        if prob > 0.8:
            label = "FAKE"
        elif prob > 0.5:
            label = "SUSPICIOUS"

        return {"fake_probability": round(prob, 4), "label": label, "source": src}

    except Exception as e:
        logger.exception("Error during classification: %s", e)
        return {"fake_probability": None, "label": "UNKNOWN", "source": source, "error": str(e)}


def run_heuristic_analyzer(text: str) -> Dict:
    """
    Runs simple heuristics on the review text and returns:
        {"flags": [...], "summary": "short textual summary"}
    Flags may include: GENERIC_PRAISE, REPETITIVE_WORDING, EXCESSIVE_CAPITALIZATION
    """
    if not isinstance(text, str) or not text.strip():
        return {"flags": [], "summary": "No text provided"}

    txt = text.strip()
    txt_lower = txt.lower()

    flags: List[str] = []

    # Generic praise
    for phrase in GENERIC_PHRASES:
        if phrase in txt_lower:
            flags.append("GENERIC_PRAISE")
            break

    # Repetition: count non-stopword tokens
    try:
        cleaned = re.sub(r"[^a-z\s]", " ", txt_lower)
        tokens = [w for w in word_tokenize(cleaned) if w and w not in STOP_WORDS and len(w) > 2]
        # count tokens
        from collections import Counter
        counts = Counter(tokens)
        if any(v > 3 for v in counts.values()):
            flags.append("REPETITIVE_WORDING")
    except Exception as e:
        logger.debug("Tokenization/repetition heuristic failed: %s", e)

    # Excessive capitalization: proportion of uppercase letters vs total (only consider if length>10)
    try:
        upper_count = sum(1 for c in txt if c.isupper())
        if len(txt) > 10 and (upper_count / max(len(txt), 1) > 0.3):
            flags.append("EXCESSIVE_CAPITALIZATION")
    except Exception as e:
        logger.debug("Capitalization heuristic failed: %s", e)

    summary_parts = []
    if "GENERIC_PRAISE" in flags:
        summary_parts.append("Contains generic praise phrases.")
    if "REPETITIVE_WORDING" in flags:
        summary_parts.append("Contains repeated non-stopwords.")
    if "EXCESSIVE_CAPITALIZATION" in flags:
        summary_parts.append("Excessive use of capitalization.")

    summary = " ".join(summary_parts) if summary_parts else "No heuristic flags triggered."

    return {"flags": flags, "summary": summary}


# If module imported directly, print brief status (useful during dev)
if __name__ == "__main__":
    m, v, s = _load_model_and_vectorizer()
    logger.info("phase1_stateless module loaded. Model source=%s, vectorizer_loaded=%s", s, bool(v))
