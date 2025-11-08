# backend/tools/phase2_stateless.py
"""
phase2_stateless.py

Behavioral & cross-review similarity helpers (Software 1.0).
- run_behavioral_anomaly_tool(...)
- run_cross_review_similarity_tool(...)

Place this file under: backend/tools/phase2_stateless.py
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import logging

logger = logging.getLogger("phase2_stateless")
logging.basicConfig(level=logging.INFO)

# --- text preprocessing ---
try:
    import nltk
    from nltk.corpus import stopwords
    nltk.data.find("corpora/stopwords")
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    # If NLTK resources aren't available, fall back to a small stopword set
    STOP_WORDS = {
        "the", "and", "is", "in", "it", "this", "that", "a", "an", "of", "to", "for", "on", "with"
    }
    logger.info("NLTK stopwords not available — using small fallback stopword set.")


def _preprocess_text(text: str) -> str:
    """
    Lightweight preprocessing used for similarity:
    - lowercasing
    - remove HTML tags
    - remove non-alpha characters
    - drop stopwords
    - collapse whitespace
    """
    if text is None:
        return ""
    txt = str(text).lower()
    txt = re.sub(r"<.*?>", " ", txt)
    txt = re.sub(r"[^a-z\s]", " ", txt)
    tokens = [w for w in txt.split() if w and w not in STOP_WORDS and len(w) > 1]
    return " ".join(tokens)


def run_behavioral_anomaly_tool(
    db_context: pd.DataFrame,
    product_id: str,
    timestamp_str: str,
    window_minutes: int = 5,
    burst_threshold: int = 3,
    user_id: Optional[str] = None,
) -> Dict:
    """
    Detects timing-based anomalies (review bursts around the given timestamp).

    Args:
        db_context: DataFrame with historical reviews. Expected columns at least:
                    'business_id' (product id) and 'date' (timestamp string).
        product_id: product/business id for which the new review was submitted.
        timestamp_str: ISO-format timestamp for the new review (e.g. "2025-11-07T20:00:00").
        window_minutes: half-window size in minutes to look around the timestamp.
        burst_threshold: minimum number of OTHER reviews in the window to flag a burst.
        user_id: optional user id of the new review (used for user-velocity checks).

    Returns:
        {"anomalies": [...]} or {"error": "..."} on failure.
    """
    anomalies: List[str] = []
    try:
        # defensive copy - don't mutate caller's DataFrame
        df = db_context.copy()

        # parse the incoming timestamp
        try:
            new_time = datetime.fromisoformat(timestamp_str)
        except Exception:
            # try pandas parser as fallback
            new_time = pd.to_datetime(timestamp_str, errors="coerce")
            if pd.isna(new_time):
                raise ValueError(f"Could not parse timestamp: {timestamp_str}")

        start_time = new_time - timedelta(minutes=window_minutes)
        end_time = new_time + timedelta(minutes=window_minutes)

        # ensure date column exists
        if "date" not in df.columns:
            return {"error": "db_context missing required 'date' column."}

        # parse date column safely (non-destructive)
        df["__date_parsed"] = pd.to_datetime(df["date"], errors="coerce")
        # filter for same product
        product_reviews = df[df.get("business_id") == product_id].copy()

        # exclude rows without valid parsed dates
        product_reviews = product_reviews[product_reviews["__date_parsed"].notnull()]

        # count reviews in the time window (these are previous reviews; new review not included)
        in_window = product_reviews[
            (product_reviews["__date_parsed"] >= start_time)
            & (product_reviews["__date_parsed"] <= end_time)
        ]

        burst_count = len(in_window)
        if burst_count >= burst_threshold:
            anomalies.append(f"REVIEW_BURST_DETECTED ({burst_count} other reviews in {window_minutes*2} minutes)")

        # Optional: quick user-velocity check (same user posting many reviews for same product)
        if user_id is not None and "user_id" in product_reviews.columns:
            same_user_recent = product_reviews[
                product_reviews.get("user_id") == user_id
            ]
            # count of same user reviews in +/- 1 day
            day_start = new_time - timedelta(days=1)
            day_end = new_time + timedelta(days=1)
            user_count = same_user_recent[
                (same_user_recent["__date_parsed"] >= day_start) & (same_user_recent["__date_parsed"] <= day_end)
            ].shape[0]
            if user_count >= 3:
                anomalies.append(f"USER_VELOCITY_HIGH ({user_count} reviews by same user in ±1 day)")

        return {"anomalies": anomalies}
    except Exception as e:
        logger.exception("Error in run_behavioral_anomaly_tool: %s", e)
        return {"error": str(e)}


def run_cross_review_similarity_tool(
    db_context: pd.DataFrame,
    product_id: str,
    new_review_text: str,
    similarity_threshold: float = 0.90,
    max_history: int = 500,
    tfidf_max_features: Optional[int] = 5000,
) -> Dict:
    """
    Detects whether the new review is unusually similar (textually) to many existing reviews
    for the same product.

    Args:
        db_context: DataFrame with historical reviews. Expected columns include:
                    'business_id' and a text column (commonly 'text' or 'review').
        product_id: product/business id.
        new_review_text: text of the incoming review.
        similarity_threshold: cosine similarity threshold (0-1) to consider "highly similar".
        max_history: limit to this many past reviews to keep computation lightweight.
        tfidf_max_features: maximum TF-IDF features to use (reduces memory).

    Returns:
        {"anomalies": [...]} or {"error": "..."} on failure.
    """
    anomalies: List[str] = []
    try:
        df = db_context.copy()
        # detect candidate text column
        text_col = None
        for col in ("text", "review", "review_text"):
            if col in df.columns:
                text_col = col
                break
        if text_col is None:
            return {"error": "db_context missing a text column ('text'/'review'/'review_text')"}

        # filter for same product
        product_reviews = df[df.get("business_id") == product_id].copy()
        if product_reviews.empty:
            return {"anomalies": []}  # nothing to compare to

        # optionally limit to most recent `max_history` reviews (by date if present)
        if "date" in product_reviews.columns:
            product_reviews["__date_parsed"] = pd.to_datetime(product_reviews["date"], errors="coerce")
            # sort by recency and drop NA dates to the end
            product_reviews = product_reviews.sort_values("__date_parsed", ascending=False)
        # take top N
        product_reviews = product_reviews.head(max_history)

        # preprocess texts
        other_texts = product_reviews[text_col].fillna("").astype(str).apply(_preprocess_text).tolist()
        new_text_proc = _preprocess_text(new_review_text)

        # build TF-IDF
        vectorizer = TfidfVectorizer(max_features=tfidf_max_features)
        all_texts = other_texts + [new_text_proc]
        if not any(s.strip() for s in all_texts):
            return {"anomalies": []}  # nothing meaningful to compare

        tfidf = vectorizer.fit_transform(all_texts)  # sparse matrix (n_reviews+1, n_features)

        # compute cosine similarity between the last row (new review) and all previous
        sim = cosine_similarity(tfidf[-1], tfidf[:-1]).flatten()  # shape (n_other_reviews,)
        similar_count = int((sim >= similarity_threshold).sum())

        if similar_count > 0:
            anomalies.append(
                f"HIGH_SIMILARITY_CLUSTER ({similar_count} other reviews >= {similarity_threshold:.2f} similarity)"
            )

        # Optionally, include the indices / snippets of top similar reviews (limited to 5)
        if similar_count > 0:
            top_idxs = np.argsort(sim)[::-1][:5]
            snippets = []
            for idx in top_idxs:
                if sim[idx] >= similarity_threshold:
                    original_text = product_reviews.iloc[idx][text_col]
                    snippets.append({
                        "index": int(product_reviews.index[idx]),
                        "similarity": float(sim[idx]),
                        "snippet": (str(original_text)[:200] + ("..." if len(str(original_text)) > 200 else ""))
                    })
            if snippets:
                # include a short human-readable summary (not the full snippets to avoid verbosity)
                anomalies.append(f"SIMILAR_SNIPPETS_PRESENT ({len(snippets)} examples available)")
                # return snippets in a separate key for callers that want details
                return {"anomalies": anomalies, "examples": snippets}

        return {"anomalies": anomalies}
    except Exception as e:
        logger.exception("Error in run_cross_review_similarity_tool: %s", e)
        return {"error": str(e)}
    