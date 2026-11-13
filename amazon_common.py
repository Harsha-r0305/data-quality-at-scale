"""Common Data Pipeline & Feature Engineering for Amazon Reviews 2023.

Provides:
- Data loading & metadata joining (reviews + item metadata).
- Deterministic clean baseline filter (clean ground truth before error injection).
- Feature extraction for downstream rating regression models.
"""
import numpy as np
import pandas as pd

COLS = [
    "rating", "title", "text", "images", "asin", "parent_asin",
    "user_id", "timestamp", "helpful_vote", "verified_purchase"
]

FEATURES = [
    "text_len", "word_count", "title_len", "verified", "helpful",
    "has_image", "average_rating", "rating_number", "hour", "dow"
]

TARGET = "rating"
SUBGROUP_COL = "store"

# Valid epoch range: 2000-01-01 to 2024-12-31 in milliseconds
MIN_TIMESTAMP_MS = 946684800000
MAX_TIMESTAMP_MS = 1735689600000


def load_amazon_data(reviews_path, meta_path, sample=None, seed=42):
    """Load reviews parquet and join with item metadata."""
    rev = pd.read_parquet(reviews_path)
    if sample and len(rev) > sample:
        rev = rev.sample(sample, random_state=seed).reset_index(drop=True)
        
    meta = pd.read_parquet(meta_path)[
        ["parent_asin", "store", "average_rating", "rating_number", "main_category"]
    ]
    meta["store"] = meta["store"].fillna("Unknown").astype(str).str.strip()
    
    merged = rev.merge(meta, on="parent_asin", how="left")
    merged["store"] = merged["store"].fillna("Unknown")
    return merged


def clean_baseline(df):
    """Keep only plausible rows so baseline is genuinely clean.
    
    Criteria:
    - rating in [1.0, 5.0]
    - item average_rating in [1.0, 5.0]
    - helpful_vote >= 0
    - text character length in [5, 10000]
    - valid timestamp (2000-2024)
    - store is known (not Unknown / empty / null)
    """
    text_len = df["text"].fillna("").astype(str).str.len()
    m = (
        df["rating"].between(1.0, 5.0)
        & df["average_rating"].between(1.0, 5.0)
        & (df["helpful_vote"] >= 0)
        & (df["store"].notna())
        & (~df["store"].isin(["Unknown", "", "None", "nan", "N/A"]))
        & text_len.between(5, 10000)
        & df["timestamp"].between(MIN_TIMESTAMP_MS, MAX_TIMESTAMP_MS)
    )
    return df[m].reset_index(drop=True)


def make_features(df):
    """Extract numeric and tabular features for downstream ML models."""
    X = pd.DataFrame(index=df.index)
    text_str = df["text"].fillna("").astype(str)
    title_str = df["title"].fillna("").astype(str)
    
    X["text_len"] = text_str.str.len().astype(float)
    X["word_count"] = text_str.str.split().str.len().fillna(0).astype(float)
    X["title_len"] = title_str.str.len().astype(float)
    X["verified"] = df["verified_purchase"].fillna(False).astype(int).astype(float)
    X["helpful"] = df["helpful_vote"].fillna(0).astype(float)
    
    # Images indicator (images column is list or array)
    if "images" in df.columns:
        X["has_image"] = df["images"].apply(lambda x: 1 if (isinstance(x, (list, np.ndarray)) and len(x) > 0) else 0).astype(float)
    else:
        X["has_image"] = 0.0
        
    X["average_rating"] = df["average_rating"].fillna(df["rating"].mean()).astype(float)
    X["rating_number"] = df["rating_number"].fillna(0).astype(float)
    
    # Timestamp temporal features
    ts_dt = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce")
    X["hour"] = ts_dt.dt.hour.fillna(12).astype(float)
    X["dow"] = ts_dt.dt.dayofweek.fillna(0).astype(float)
    
    return X[FEATURES]

