"""Data Quality Checks Suite: Basic (Great Expectations) and Statistical.

Provides:
- Basic suite: Range, non-null, temporal ordering, and duplicate checks.
- Statistical suite: Basic checks + learned bivariate fare/distance tariff band
  and speed distribution checks to detect subtle unit conversions (miles to km).
"""
import time
import numpy as np
import pandas as pd
import great_expectations as gx
import great_expectations.expectations as gxe

DUP_KEY = [
    "tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID",
    "DOLocationID", "trip_distance", "fare_amount"
]

def build_expectations():
    """Build the basic Great Expectations suite."""
    return {
        "null_distance": gxe.ExpectColumnValuesToNotBeNull(column="trip_distance"),
        "null_passengers": gxe.ExpectColumnValuesToNotBeNull(column="passenger_count"),
        "fare_range": gxe.ExpectColumnValuesToBeBetween(column="fare_amount", min_value=0, max_value=500),
        "distance_range": gxe.ExpectColumnValuesToBeBetween(column="trip_distance", min_value=0, max_value=100),
        "passenger_range": gxe.ExpectColumnValuesToBeBetween(column="passenger_count", min_value=1, max_value=6),
        "dropoff_after_pickup": gxe.ExpectColumnPairValuesAToBeGreaterThanB(
            column_A="tpep_dropoff_datetime", column_B="tpep_pickup_datetime"
        ),
    }

def learn_baseline_stats(clean_df):
    """Learn statistical thresholds from a clean baseline reference batch."""
    dur_h = (clean_df["tpep_dropoff_datetime"] - clean_df["tpep_pickup_datetime"]).dt.total_seconds() / 3600.0
    dur_h = np.maximum(dur_h, 1.0 / 60.0)  # at least 1 minute
    speed = clean_df["trip_distance"] / dur_h
    
    # Effective fare rate per mile: (fare_amount - base_fare) / distance
    dist = clean_df["trip_distance"]
    m_dist = dist > 1.0
    eff_rate = (clean_df["fare_amount"] - 2.5) / np.maximum(dist, 0.1)
    
    fpm_min = float(eff_rate[m_dist].quantile(0.005)) if m_dist.sum() > 100 else 3.20
    speed_max = float(speed.quantile(0.995)) if len(speed) > 100 else 55.0
    
    return {
        "fare_per_mile_min": max(fpm_min, 2.50),
        "speed_mph_max": min(max(speed_max, 45.0), 75.0),
    }

def run_checks(df, suite="basic", baseline_stats=None):
    """Run data quality checks on df.
    
    Args:
        df: Input DataFrame to validate.
        suite: 'basic' (GX range/null/temporal + duplicates) or
               'statistical' (basic + learned tariff & speed bounds).
        baseline_stats: Dict of learned stats from learn_baseline_stats().
        
    Returns:
        (row_flags: bool Series, per_check: dict name->n_failed, seconds: float)
    """
    df = df.reset_index(drop=True)
    t0 = time.perf_counter()
    
    # 1. Ephemeral Great Expectations context and validation
    ctx = gx.get_context(mode="ephemeral")
    batch = (
        ctx.data_sources.add_pandas("p")
        .add_dataframe_asset("t")
        .add_batch_definition_whole_dataframe("b")
        .get_batch(batch_parameters={"dataframe": df})
    )
    
    flags = np.zeros(len(df), dtype=bool)
    per_check = {}
    
    for name, exp in build_expectations().items():
        r = batch.validate(exp, result_format="COMPLETE")
        idx = r.result.get("unexpected_index_list", []) or []
        flags[np.asarray(idx, dtype=int)] = True
        per_check[name] = len(idx)
        
    # 2. Duplicate detection (keeping first occurrence as valid)
    dup = df.duplicated(subset=DUP_KEY, keep="first").to_numpy()
    flags |= dup
    per_check["duplicates"] = int(dup.sum())
    
    # 3. Statistical suite checks (if requested)
    if suite in ("statistical", "both", "full"):
        if baseline_stats is None:
            stats = {"fare_per_mile_min": 3.20, "speed_mph_max": 50.0}
        else:
            stats = baseline_stats
            
        dur_h = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 3600.0
        dur_h = np.maximum(dur_h, 1.0 / 60.0)
        speed = df["trip_distance"] / dur_h
        eff_rate = (df["fare_amount"] - 2.5) / np.maximum(df["trip_distance"], 0.1)
        
        stat_flags = (
            ((df["trip_distance"] > 1.0) & (eff_rate < stats["fare_per_mile_min"])) |
            (speed > stats["speed_mph_max"])
        ).to_numpy()
        
        flags |= stat_flags
        per_check["statistical_unit_distance"] = int(stat_flags.sum())
    else:
        per_check["statistical_unit_distance"] = 0
        
    return pd.Series(flags, index=df.index), per_check, time.perf_counter() - t0

def detection_scores(flags, truth):
    """Compute standard classification metrics against ground-truth injection."""
    t = truth.to_numpy().astype(bool)
    f = flags.to_numpy().astype(bool)
    tp = int((t & f).sum())
    fp = int((~t & f).sum())
    fn = int((t & ~f).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) and not np.isnan(prec) and not np.isnan(rec) else float("nan")
    return dict(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1)
