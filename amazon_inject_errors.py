"""Controlled Synthetic Error Injection Engine for Amazon Reviews 2023.

Provides realistic e-commerce ETL error modes with ground truth tracking (_inj=1):
- missing: NaNs injected into rating and helpful_vote.
- duplicate: exact copies of existing review records appended.
- rating_inversion: subtle rating scale inversion (r -> 6.0 - r), remaining within [1, 5] range.
- rating_scale: 100-point rating scale corruption (r -> r * 20), pushing values above 5.0.
- timestamp_drift: future clock drift (timestamp + 12 years in ms).

Supports subgroup-concentrated errors via `target_mask` (e.g. concentrated in brand GE).
"""
import numpy as np
import pandas as pd

AMAZON_KINDS = ["missing", "duplicate", "rating_inversion", "rating_scale", "timestamp_drift"]


def inject_amazon_errors(df, kind, rate, seed=0, target_mask=None):
    """Inject controlled errors into a copy of df and track via `_inj` ground truth."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["_inj"] = 0
    
    pool = np.flatnonzero(target_mask.values) if target_mask is not None else np.arange(len(out))
    n = min(int(rate * len(out)), len(pool))
    if n == 0:
        return out
        
    idx = rng.choice(pool, size=n, replace=False)
    
    if kind == "missing":
        out.loc[out.index[idx], ["rating", "helpful_vote"]] = np.nan
    elif kind == "rating_inversion":
        # Flips 5 -> 1, 4 -> 2, 2 -> 4, 1 -> 5.
        # Note: 3-star reviews are mathematically invariant under r -> 6 - r (6 - 3 = 3).
        # We only mark _inj = 1 on rows where the rating value actually changed (r != 3.0).
        orig_ratings = out.loc[out.index[idx], "rating"].copy()
        new_ratings = 6.0 - orig_ratings
        out.loc[out.index[idx], "rating"] = new_ratings
        changed_mask = orig_ratings != new_ratings
        changed_idx = out.index[idx][changed_mask]
        out.loc[changed_idx, "_inj"] = 1
        return out
    elif kind == "rating_scale":
        # Scale shift to 100-point scale: 5 -> 100, 4 -> 80, etc.
        out.loc[out.index[idx], "rating"] *= 20.0
    elif kind == "timestamp_drift":
        # Shift timestamps 12 years into the future (in milliseconds)
        twelve_years_ms = 12 * 365 * 24 * 3600 * 1000
        out.loc[out.index[idx], "timestamp"] += twelve_years_ms
    elif kind == "duplicate":
        dup = out.iloc[idx].copy()
        dup["_inj"] = 1
        return pd.concat([out, dup], ignore_index=True)
    else:
        raise ValueError(f"Unknown error kind: {kind}")
        
    out.loc[out.index[idx], "_inj"] = 1
    return out

