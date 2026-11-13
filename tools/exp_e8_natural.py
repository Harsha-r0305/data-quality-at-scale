"""E8: Natural Anomalies & Multi-Rule Overlap across 108.87 Million Rows.
Streams all 36 monthly NYC Yellow Taxi parquet files (2021-01 to 2023-12).
Computes:
1. Sliced violation rates by Month x Borough x Vendor over all 108,870,632 rows.
2. Multi-rule overlap quantification (Venn decomposition: 0, 1, 2, 3+ violations).
3. Downstream ML impact: evaluates model trained with natural anomalies vs after quarantine,
   reporting test MAE across boroughs.

Outputs:
- results/v2/e8_natural_anomalies_full.csv
- results/v2/e8_natural_overlap.csv
- results/v2/e8_natural_model_impact.csv
"""
import glob
import os
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import add_borough, clean_baseline, make_features, TARGET

FARE_HIKE_TIMESTAMP = pd.Timestamp("2022-12-19 00:00:00")


def run_e8_natural():
    print("=" * 80)
    print(" [E8] SCANNING NATURAL ANOMALIES ACROSS ALL 108.87M ROWS (36 MONTHS)")
    print("=" * 80)

    out_dir = os.path.join(ROOT, "results", "v2")
    os.makedirs(out_dir, exist_ok=True)
    out_rates_csv = os.path.join(out_dir, "e8_natural_anomalies_full.csv")
    out_overlap_csv = os.path.join(out_dir, "e8_natural_overlap.csv")
    out_impact_csv = os.path.join(out_dir, "e8_natural_model_impact.csv")

    files = sorted(glob.glob(os.path.join(ROOT, "data", "yellow_tripdata_*.parquet")))
    zones_file = os.path.join(ROOT, "data", "taxi_zone_lookup.csv")
    zone_lookup = pd.read_csv(zones_file)[["LocationID", "Borough"]].set_index("LocationID")["Borough"].to_dict()

    if not files:
        raise FileNotFoundError("No parquet files found in data/")

    print(f"Discovered {len(files)} parquet files spanning 2021-2023.")

    total_rows_scanned = 0
    t0_all = time.time()

    monthly_records = []
    overlap_counts = {0: 0, 1: 0, 2: 0, 3: 0, "4+": 0}

    # Stream file by file
    for file_idx, fpath in enumerate(files):
        fname = os.path.basename(fpath)
        month_str = fname.replace("yellow_tripdata_", "").replace(".parquet", "")
        t0_file = time.time()

        cols = [
            "VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime",
            "passenger_count", "trip_distance", "RatecodeID",
            "PULocationID", "DOLocationID", "fare_amount", "payment_type"
        ]
        tbl = pq.read_table(fpath, columns=cols)
        df = tbl.to_pandas()
        n_file = len(df)
        total_rows_scanned += n_file

        # Map Borough
        df["borough"] = df["PULocationID"].map(zone_lookup).fillna("Unknown")
        df["VendorID"] = df["VendorID"].fillna(0).astype(int)

        # Compute rule violations
        dist = df["trip_distance"].values
        fare = df["fare_amount"].values
        p_dt = pd.to_datetime(df["tpep_pickup_datetime"])
        d_dt = pd.to_datetime(df["tpep_dropoff_datetime"])
        dur_hours = (d_dt - p_dt).dt.total_seconds().values / 3600.0
        dur_hours = np.maximum(dur_hours, 1e-4)
        speed = dist / dur_hours

        post_hike = (p_dt >= FARE_HIKE_TIMESTAMP).values
        base_fare = np.where(post_hike, 3.00, 2.50)
        eff_rate = (fare - base_fare) / np.maximum(dist, 0.1)

        v_null = (np.isnan(dist) | np.isnan(fare)).astype(int)
        v_zero_neg_dist = ((dist <= 0) & ~np.isnan(dist)).astype(int)
        v_excess_dist = (dist > 100.0).astype(int)
        v_sub_min_fare = (fare < base_fare).astype(int)
        v_excess_fare = (fare > 500.0).astype(int)
        v_time_inv = (d_dt <= p_dt).astype(int)
        v_speed = (speed > 55.0).astype(int)
        v_tariff = ((dist > 1.0) & (eff_rate < 3.20)).astype(int)

        total_viols_per_row = (
            v_null + v_zero_neg_dist + v_excess_dist +
            v_sub_min_fare + v_excess_fare + v_time_inv +
            v_speed + v_tariff
        )

        # Overlap tally
        overlap_counts[0] += int((total_viols_per_row == 0).sum())
        overlap_counts[1] += int((total_viols_per_row == 1).sum())
        overlap_counts[2] += int((total_viols_per_row == 2).sum())
        overlap_counts[3] += int((total_viols_per_row == 3).sum())
        overlap_counts["4+"] += int((total_viols_per_row >= 4).sum())

        df["v_null"] = v_null
        df["v_zero_neg_dist"] = v_zero_neg_dist
        df["v_excess_dist"] = v_excess_dist
        df["v_sub_min_fare"] = v_sub_min_fare
        df["v_excess_fare"] = v_excess_fare
        df["v_time_inv"] = v_time_inv
        df["v_speed"] = v_speed
        df["v_tariff"] = v_tariff
        df["any_viol"] = (total_viols_per_row > 0).astype(int)

        # Group by Borough x VendorID
        grp = df.groupby(["borough", "VendorID"]).agg(
            total_trips=("trip_distance", "count"),
            any_viol_count=("any_viol", "sum"),
            null_count=("v_null", "sum"),
            zero_neg_dist_count=("v_zero_neg_dist", "sum"),
            excess_dist_count=("v_excess_dist", "sum"),
            sub_min_fare_count=("v_sub_min_fare", "sum"),
            excess_fare_count=("v_excess_fare", "sum"),
            time_inv_count=("v_time_inv", "sum"),
            speed_count=("v_speed", "sum"),
            tariff_count=("v_tariff", "sum")
        ).reset_index()

        grp["month"] = month_str
        monthly_records.extend(grp.to_dict("records"))

        elapsed_file = time.time() - t0_file
        if (file_idx + 1) % 6 == 0 or file_idx == 0:
            print(f" -> Month {month_str} ({file_idx+1}/{len(files)}): {n_file:,} rows in {elapsed_file:.2f}s (Cumulative: {total_rows_scanned:,} rows)")

    total_elapsed = time.time() - t0_all
    print(f"\nCompleted scan of {total_rows_scanned:,} rows in {total_elapsed:.1f}s ({total_rows_scanned/total_elapsed:,.0f} rows/s)")

    # Save monthly sliced violation rates
    df_rates = pd.DataFrame(monthly_records)
    df_rates["overall_violation_rate_pct"] = (df_rates["any_viol_count"] / df_rates["total_trips"]) * 100.0
    df_rates.to_csv(out_rates_csv, index=False)
    print(f"Saved: {out_rates_csv}")

    # Save overlap table
    overlap_rows = []
    for k, v in overlap_counts.items():
        overlap_rows.append({
            "violation_count_category": str(k),
            "num_rows": v,
            "pct_of_all_108M_rows": round((v / total_rows_scanned) * 100.0, 4)
        })
    df_overlap = pd.DataFrame(overlap_rows)
    df_overlap.to_csv(out_overlap_csv, index=False)
    print(f"Saved: {out_overlap_csv}")

    # -----------------------------------------------------------------
    # Part 3: Downstream Impact of Quarantining Natural Anomalies
    # -----------------------------------------------------------------
    print("\n--- Evaluating Downstream Impact of Natural Anomalies ---")
    # Take a sample from 2023-01 to 2023-03
    eval_tbl = pq.read_table(files[-1], columns=cols)
    eval_df = eval_tbl.to_pandas()
    eval_df["borough"] = eval_df["PULocationID"].map(zone_lookup).fillna("Unknown")
    
    # Ground truth clean test set
    clean_test = clean_baseline(eval_df).sample(n=10000, random_state=42).reset_index(drop=True)

    # Training candidate: raw natural sample (with unquarantined real-world errors)
    raw_train = eval_df.sample(n=80000, random_state=123).reset_index(drop=True)

    # Statistical quarantine filter
    dist_r = raw_train["trip_distance"].values
    fare_r = raw_train["fare_amount"].values
    p_r = pd.to_datetime(raw_train["tpep_pickup_datetime"])
    d_r = pd.to_datetime(raw_train["tpep_dropoff_datetime"])
    dur_r = (d_r - p_r).dt.total_seconds().values / 3600.0
    dur_r = np.maximum(dur_r, 1e-4)
    speed_r = dist_r / dur_r
    eff_rate_r = (fare_r - 3.00) / np.maximum(dist_r, 0.1)

    bad_r = (
        np.isnan(dist_r) | (dist_r < 0.1) | (dist_r > 100.0) |
        np.isnan(fare_r) | (fare_r < 2.50) | (fare_r > 500.0) |
        (d_r <= p_r) | (speed_r > 55.0) |
        ((dist_r > 1.0) & (eff_rate_r < 3.20))
    )
    quarantined_train = raw_train[~bad_r].copy()

    # Train Model A: Raw Natural Anomalies
    mA = make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingRegressor(max_iter=100, random_state=42))
    mA.fit(make_features(raw_train), raw_train[TARGET])
    predA = mA.predict(make_features(clean_test))

    # Train Model B: After Quarantine
    mB = make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingRegressor(max_iter=100, random_state=42))
    mB.fit(make_features(quarantined_train), quarantined_train[TARGET])
    predB = mB.predict(make_features(clean_test))

    impact_records = []
    impact_records.append({
        "subgroup": "ALL",
        "raw_natural_train_mae": float(mean_absolute_error(clean_test[TARGET], predA)),
        "quarantined_train_mae": float(mean_absolute_error(clean_test[TARGET], predB)),
        "rows_quarantined": int(bad_r.sum()),
        "pct_quarantined": float((bad_r.sum() / len(raw_train)) * 100.0)
    })

    for b in ["Manhattan", "Queens", "Brooklyn", "Bronx"]:
        b_mask = (clean_test["borough"] == b).values
        if b_mask.sum() > 0:
            impact_records.append({
                "subgroup": b,
                "raw_natural_train_mae": float(mean_absolute_error(clean_test.loc[b_mask, TARGET], predA[b_mask])),
                "quarantined_train_mae": float(mean_absolute_error(clean_test.loc[b_mask, TARGET], predB[b_mask])),
                "rows_quarantined": int(bad_r.sum()),
                "pct_quarantined": float((bad_r.sum() / len(raw_train)) * 100.0)
            })

    df_impact = pd.DataFrame(impact_records)
    df_impact["dmae_improvement_pct"] = ((df_impact["raw_natural_train_mae"] - df_impact["quarantined_train_mae"]) / df_impact["raw_natural_train_mae"]) * 100.0
    df_impact.to_csv(out_impact_csv, index=False)
    print(f"Saved: {out_impact_csv}")

    return df_rates, df_overlap, df_impact


if __name__ == "__main__":
    run_e8_natural()
