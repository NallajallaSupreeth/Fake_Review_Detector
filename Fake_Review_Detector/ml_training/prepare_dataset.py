# ml_training/prepare_dataset.py
import os
import pandas as pd
import warnings
from pathlib import Path

warnings.simplefilter(action="ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]  # project root
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

FAKE_PATH = DATA_DIR / "fake_reviews_dataset.csv"   # mexwell dataset
YELP_PATH = DATA_DIR / "yelp_reviews_dataset.csv"   # yelp dataset
OUTPATH = DATA_DIR / "cleaned_data.csv"

def _safe_read(path: Path):
    if not path.exists():
        print(f"[WARN] {path} not found. Skipping.")
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"[ERROR] Failed reading {path}: {e}")
        return pd.DataFrame()

def normalize_fake(df: pd.DataFrame) -> pd.DataFrame:
    # mexwell fake dataset often has columns: text_, label, ...
    if df.empty:
        return df
    df = df.copy()
    if "text_" in df.columns:
        df = df.rename(columns={"text_": "review_text"})
    if "label" in df.columns:
        # OR -> original (real) => 0 ; CG -> computer generated (fake) => 1
        df["label"] = df["label"].map({"OR": 0, "CG": 1})
    # Ensure product_id / user_id exist
    for col in ["product_id", "user_id", "rating", "review_date"]:
        if col not in df.columns:
            df[col] = None
    return df[["review_text", "label", "product_id", "user_id", "rating", "review_date"]]

def normalize_yelp(df: pd.DataFrame) -> pd.DataFrame:
    # yelp uses text, business_id, user_id, stars, date
    if df.empty:
        return df
    df = df.copy()
    rename_map = {}
    if "text" in df.columns:
        rename_map["text"] = "review_text"
    if "business_id" in df.columns:
        rename_map["business_id"] = "product_id"
    if "stars" in df.columns:
        rename_map["stars"] = "rating"
    if "date" in df.columns:
        rename_map["date"] = "review_date"
    if rename_map:
        df = df.rename(columns=rename_map)
    # No ground-truth fake label for Yelp (leave as NaN)
    if "label" not in df.columns:
        df["label"] = pd.NA
    for col in ["user_id", "product_id", "rating", "review_date"]:
        if col not in df.columns:
            df[col] = None
    return df[["review_text", "label", "product_id", "user_id", "rating", "review_date"]]

def main():
    print("Loading datasets...")
    fake = _safe_read(FAKE_PATH)
    yelp = _safe_read(YELP_PATH)

    fake_n = normalize_fake(fake)
    yelp_n = normalize_yelp(yelp)

    print(f"Rows: fake={len(fake_n)}, yelp={len(yelp_n)}")

    merged = pd.concat([fake_n, yelp_n], ignore_index=True)

    # Drop rows without review text
    merged["review_text"] = merged["review_text"].astype(str)
    merged = merged[merged["review_text"].str.strip() != ""]

    # Simple dedupe (optional)
    merged = merged.drop_duplicates(subset=["review_text", "product_id", "user_id"])

    # Save
    merged.to_csv(OUTPATH, index=False)
    print(f"✅ Saved unified dataset to: {OUTPATH} ({len(merged)} rows)")

if __name__ == "__main__":
    main()
