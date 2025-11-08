# backend/tools/preprocess.py
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure resources exist
try:
    _ = stopwords.words('english')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    WordNetLemmatizer()
except LookupError:
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

STOP = set(stopwords.words('english'))
LEMM = WordNetLemmatizer()

def clean_text(text: str) -> str:
    """Normalize, clean, and lemmatize review text."""
    if not isinstance(text, str):
        return ""
    s = text.lower()
    s = re.sub(r'<.*?>', ' ', s)
    s = re.sub(r'https?://\S+|www\.\S+', ' ', s)
    s = re.sub(r'[^a-z\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    words = [LEMM.lemmatize(w) for w in s.split() if w not in STOP]
    return " ".join(words)

def short_summary(text: str, limit: int = 20) -> str:
    """Truncate text for logging or console preview."""
    words = text.split()
    return " ".join(words[:limit]) + ("..." if len(words) > limit else "")
