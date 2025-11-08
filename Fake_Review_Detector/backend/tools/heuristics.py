# backend/tools/heuristics.py
import re
from collections import Counter
from datetime import datetime, timedelta
from .preprocess import clean_text

GENERIC_PHRASES = [
    "great product", "best product", "amazing", "love this", "highly recommend",
    "must buy", "excellent", "wow", "superb", "value for money"
]

def detect_generic_praise(text: str) -> bool:
    t = clean_text(text)
    return any(phrase in t for phrase in GENERIC_PHRASES)

def detect_repetition(text: str, threshold: int = 3) -> bool:
    """Flag if same word repeats > threshold times."""
    words = clean_text(text).split()
    counts = Counter(words)
    return any(v > threshold for v in counts.values())

def detect_excessive_caps(text: str) -> bool:
    """Detect shouting (CAPS ratio > 30%)."""
    if not text:
        return False
    caps = sum(1 for c in text if c.isupper())
    return (caps / max(len(text), 1)) > 0.3

def heuristic_analysis(text: str) -> dict:
    flags = []
    if detect_generic_praise(text):
        flags.append("GENERIC_PRAISE")
    if detect_repetition(text):
        flags.append("REPETITIVE_WORDING")
    if detect_excessive_caps(text):
        flags.append("EXCESSIVE_CAPS")
    score = round(len(flags) / 3, 2)
    return {"flags": flags, "heuristic_score": score}
