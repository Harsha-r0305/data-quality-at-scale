"""Data Quality Checks Suite for Amazon Reviews 2023: Basic and Statistical.

Provides:
- Basic Suite (Great Expectations 1.x): Unary range checks on rating, helpful_vote,
  valid timestamp bounds, non-null assertions, and duplicate detection.
- Statistical Suite: Basic suite + learned bivariate rating consistency checks
  (sentiment-rating contradiction and item average rating divergence bounds)
  to detect subtle rating scale/inversion errors that evade range rules.
"""
import os
import contextlib
import re
import time
import numpy as np
import pandas as pd
import great_expectations as gx
import great_expectations.expectations as gxe

from amazon_common import MIN_TIMESTAMP_MS, MAX_TIMESTAMP_MS

DUP_KEY = ["user_id", "parent_asin", "timestamp", "rating"]

POS_WORDS = {
    "great", "love", "loved", "excellent", "perfect", "awesome",
    "easy", "best", "good", "happy", "works", "nice", "recommend",
    "wonderful", "amazing"
}

NEG_WORDS = {
    "broken", "terrible", "waste", "defective", "worst", "leaks",
    "poor", "bad", "useless", "garbage", "horrible", "awful",
    "junk", "failed"
}


def build_amazon_expectations():
    """Build the basic Great Expectations suite for Amazon Reviews."""
    return {
        "null_rating": gxe.ExpectColumnValuesToNotBeNull(column="rating"),
        "null_helpful": gxe.ExpectColumnValuesToNotBeNull(column="helpful_vote"),
        "rating_range": gxe.ExpectColumnValuesToBeBetween(
            column="rating", min_value=1.0, max_value=5.0
        ),
        "helpful_range": gxe.ExpectColumnValuesToBeBetween(
            column="helpful_vote", min_value=0, max_value=50000
        ),
        "timestamp_range": gxe.ExpectColumnValuesToBeBetween(
            column="timestamp", min_value=MIN_TIMESTAMP_MS, max_value=MAX_TIMESTAMP_MS
        ),
    }


def learn_amazon_baseline_stats(clean_df):
    """Learn baseline statistical bounds from clean reference training data."""
    if "average_rating" in clean_df.columns and len(clean_df) > 100:
        established = clean_df["rating_number"] >= 15
        diff = (clean_df.loc[established, "rating"] - clean_df.loc[established, "average_rating"]).abs()
        dev_max = float(diff.quantile(0.99)) if len(diff) > 50 else 3.2
    else:
        dev_max = 3.2
        
    helpful_max = float(clean_df["helpful_vote"].quantile(0.999)) if len(clean_df) > 100 else 500.0
    
    return {
        "max_rating_dev": max(dev_max, 2.5),
        "helpful_max": max(helpful_max, 100.0),
    }


def run_amazon_checks(df, suite="basic", baseline_stats=None):
    """Run data quality validation checks on Amazon Reviews DataFrame.
    
    Args:
        df: Input DataFrame to validate.
        suite: 'basic' (GX range/null/temporal + duplicates) or
               'statistical' (basic + learned bivariate sentiment/item divergence).
        baseline_stats: Dict of learned stats from learn_amazon_baseline_stats().
        
    Returns:
        (row_flags: bool Series, per_check: dict name->n_failed, seconds: float)
    """
    df = df.reset_index(drop=True)
    t0 = time.perf_counter()
    
    # 1. Ephemeral Great Expectations validation
    ctx = gx.get_context(mode="ephemeral")
    batch = (
        ctx.data_sources.add_pandas("p")
        .add_dataframe_asset("t")
        .add_batch_definition_whole_dataframe("b")
        .get_batch(batch_parameters={"dataframe": df})
    )
    
    flags = np.zeros(len(df), dtype=bool)
    per_check = {}
    
    with open(os.devnull, "w") as fnull, contextlib.redirect_stderr(fnull):
        for name, exp in build_amazon_expectations().items():
            r = batch.validate(exp, result_format="COMPLETE")
            idx = r.result.get("unexpected_index_list", []) or []
            flags[np.asarray(idx, dtype=int)] = True
            per_check[name] = len(idx)
        
    # 2. Duplicate detection
    dup_cols = [c for c in DUP_KEY if c in df.columns]
    if len(dup_cols) >= 3:
        dup = df.duplicated(subset=dup_cols, keep="first").to_numpy()
        flags |= dup
        per_check["duplicates"] = int(dup.sum())
    else:
        per_check["duplicates"] = 0
        
    # 3. Statistical suite checks (if requested)
    if suite in ("statistical", "both", "full"):
        if baseline_stats is None:
            stats = {"max_rating_dev": 2.8, "helpful_max": 250.0}
        else:
            stats = baseline_stats
            
        combined_text = (
            df["title"].fillna("").astype(str) + " " + df["text"].fillna("").astype(str)
        ).str.lower()
        
        ratings = df["rating"].to_numpy()
        avg_ratings = df["average_rating"].fillna(df["rating"]).to_numpy() if "average_rating" in df.columns else ratings
        rating_numbers = df["rating_number"].fillna(0).to_numpy() if "rating_number" in df.columns else np.zeros(len(df))
        
        stat_flags = np.zeros(len(df), dtype=bool)
        max_dev = stats["max_rating_dev"]
        
        for i, text in enumerate(combined_text):
            r = ratings[i]
            if np.isnan(r):
                continue
                
            tokens = set(re.findall(r"\b\w+\b", text))
            pos_count = len(tokens & POS_WORDS)
            neg_count = len(tokens & NEG_WORDS)
            
            # Contradiction A: Positive text but 1-2 star rating
            if pos_count >= 2 and neg_count == 0 and r <= 2.0:
                stat_flags[i] = True
                continue
                
            # Contradiction B: Negative text but 4-5 star rating
            if neg_count >= 2 and pos_count == 0 and r >= 4.0:
                stat_flags[i] = True
                continue
                
            # Contradiction C: Large divergence from established item baseline
            if rating_numbers[i] >= 15:
                if (avg_ratings[i] >= 4.3 and r <= 1.0 and neg_count == 0) or (avg_ratings[i] <= 2.5 and r >= 5.0 and pos_count == 0):
                    stat_flags[i] = True
                    continue
                    
        flags |= stat_flags
        per_check["statistical_rating_inversion"] = int(stat_flags.sum())
    else:
        per_check["statistical_rating_inversion"] = 0
        
    return pd.Series(flags, index=df.index), per_check, time.perf_counter() - t0


def detection_scores(flags, truth):
    """Compute standard classification metrics against ground truth injection."""
    t = truth.to_numpy().astype(bool)
    f = flags.to_numpy().astype(bool)
    tp = int((t & f).sum())
    fp = int((~t & f).sum())
    fn = int((t & ~f).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) and not np.isnan(prec) and not np.isnan(rec) else float("nan")
    return dict(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1)
