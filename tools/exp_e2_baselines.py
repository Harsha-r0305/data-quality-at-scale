"""E2: Stronger Baselines & Epoch-Aware Validation Benchmark.
Compares:
(a) Basic Range suite
(b) GE Batch Distribution checks (mean / quantile / KS test)
(c) Epoch-Aware Bivariate Tariff + Speed (pre/post Dec 19 2022 fare hike + RatecodeID conditioning)
(d) NEW Zone-Pair Distance Consistency Check (learned empirical location-pair distributions)
(e) Isolation Forest (unsupervised multivariate density baseline)
Evaluates on:
- In-domain corruption modes (missing, duplicate, unit_distance, unit_fare, time_swap)
- Out-of-distribution (OOD) corruptions: Gaussian distance jitter, DOLocationID permutation
Saves tidy CSV to results/v2/e2_stronger_baselines.csv.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import load_files, add_borough, clean_baseline
from checks import detection_scores

# Epoch Fare Hike Boundary: 2022-12-19 00:00:00 UTC
FARE_HIKE_TIMESTAMP = pd.Timestamp("2022-12-19 00:00:00")


def learn_zone_pair_distances(clean_df, min_trips=20):
    """Precompute mean and standard deviation of trip_distance per (PULocationID, DOLocationID)."""
    grouped = clean_df.groupby(["PULocationID", "DOLocationID"])["trip_distance"].agg(["mean", "std", "count"]).reset_index()
    valid = grouped[grouped["count"] >= min_trips].copy()
    valid["std"] = valid["std"].fillna(0.5).clip(lower=0.3)
    lookup = valid.set_index(["PULocationID", "DOLocationID"])[["mean", "std"]].to_dict("index")
    return lookup


def run_zone_pair_check(df, zone_lookup, threshold_sigmas=3.5):
    """Flag records where trip_distance deviates excessively from learned zone-pair distribution."""
    flags = np.zeros(len(df), dtype=bool)
    distances = df["trip_distance"].values
    pus = df["PULocationID"].values
    dos = df["DOLocationID"].values

    for idx in range(len(df)):
        pair = (pus[idx], dos[idx])
        if pair in zone_lookup:
            mu = zone_lookup[pair]["mean"]
            sigma = zone_lookup[pair]["std"]
            if np.abs(distances[idx] - mu) > threshold_sigmas * sigma:
                flags[idx] = True
    return flags


def run_epoch_aware_tariff_check(df):
    """Epoch-aware metered tariff and regulatory flat fare bounds conditioning on RatecodeID and pickup date."""
    pickup_dates = pd.to_datetime(df["tpep_pickup_datetime"])
    dropoff_dates = pd.to_datetime(df["tpep_dropoff_datetime"])
    fares = df["fare_amount"].values
    distances = df["trip_distance"].values
    ratecodes = df["RatecodeID"].values if "RatecodeID" in df.columns else np.ones(len(df))

    dur_hours = np.maximum((dropoff_dates - pickup_dates).dt.total_seconds().values / 3600.0, 1e-4)
    v_mph = distances / dur_hours

    post_hike_mask = (pickup_dates >= FARE_HIKE_TIMESTAMP).values
    base_fare = np.where(post_hike_mask, 3.00, 2.50)

    # 1. Kinematic speed limit: highway free-flow speed upper bound
    speed_viol = v_mph > 55.0

    # 2. JFK Airport Flat Fare Conditioning (RatecodeID == 2)
    jfk_mask = (ratecodes == 2)
    expected_flat = np.where(post_hike_mask, 70.0, 52.0)
    jfk_viol = jfk_mask & ((fares < expected_flat - 5.0) | (fares > expected_flat + 40.0))

    # 3. Standard Metered Trips (RatecodeID != 2)
    d_clipped = np.maximum(distances, 0.1)
    eff_rate = (fares - base_fare) / d_clipped
    metered_viol = (~jfk_mask) & (distances > 1.0) & (eff_rate < 3.20)

    return speed_viol | jfk_viol | metered_viol


def run_e2_baselines(n_seeds=20):
    print("=" * 80)
    print(f" [E2] RUNNING STRONGER BASELINES & EPOCH-AWARE VALIDATION ({n_seeds} SEEDS)")
    print("=" * 80)

    out_dir = os.path.join(ROOT, "results", "v2")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "e2_stronger_baselines.csv")

    tlc_file = os.path.join(ROOT, "data", "yellow_tripdata_2023-01.parquet")
    zones_file = os.path.join(ROOT, "data", "taxi_zone_lookup.csv")
    raw = add_borough(load_files([tlc_file], per_file=100000, seed=42), zones_file)
    if "RatecodeID" not in raw.columns:
        raw["RatecodeID"] = 1.0  # default standard ratecode
    clean_pool = clean_baseline(raw).reset_index(drop=True)

    # Injected corruption modes: 5 canonical + 2 OOD
    corruption_modes = [
        "unit_distance",
        "unit_fare",
        "time_swap",
        "missing",
        "duplicate",
        "ood_gaussian_distance",  # OOD 1: Gaussian distance jitter
        "ood_location_permute"    # OOD 2: Destination location permutation
    ]

    records = []

    for seed in range(n_seeds):
        sample = clean_pool.sample(100000, replace=True, random_state=seed).reset_index(drop=True)
        n_train = int(len(sample) * 0.8)
        train = sample.iloc[:n_train].copy()
        
        # 1. Precompute reference statistics on clean train partition
        zone_lookup = learn_zone_pair_distances(train)
        ref_distances = train["trip_distance"].values
        ref_mean = np.mean(ref_distances)
        ref_std = np.std(ref_distances)

        # 2. Fit Isolation Forest on clean training subset (subsampled for speed)
        features_clean = train[["trip_distance", "fare_amount", "PULocationID", "DOLocationID"]].values
        iso_forest = IsolationForest(contamination=0.043, n_estimators=75, random_state=seed, n_jobs=-1)
        iso_sample_idx = np.random.choice(len(train), size=min(15000, len(train)), replace=False)
        iso_forest.fit(features_clean[iso_sample_idx])

        n_clean = len(train)
        corr_rate = 0.10
        n_corrupt = int(n_clean * corr_rate)

        for mode in corruption_modes:
            corrupted = train.copy()
            corrupted["_inj"] = 0
            rng = np.random.default_rng(seed)
            corr_idx = rng.choice(n_clean, size=n_corrupt, replace=False)

            if mode == "unit_distance":
                corrupted.loc[corr_idx, "trip_distance"] = corrupted.loc[corr_idx, "trip_distance"] * 1.609
                corrupted.loc[corr_idx, "_inj"] = 1
            elif mode == "unit_fare":
                corrupted.loc[corr_idx, "fare_amount"] = corrupted.loc[corr_idx, "fare_amount"] * 100.0
                corrupted.loc[corr_idx, "_inj"] = 1
            elif mode == "time_swap":
                tmp = corrupted.loc[corr_idx, "tpep_pickup_datetime"].copy()
                corrupted.loc[corr_idx, "tpep_pickup_datetime"] = corrupted.loc[corr_idx, "tpep_dropoff_datetime"]
                corrupted.loc[corr_idx, "tpep_dropoff_datetime"] = tmp
                corrupted.loc[corr_idx, "_inj"] = 1
            elif mode == "missing":
                corrupted.loc[corr_idx, "trip_distance"] = np.nan
                corrupted.loc[corr_idx, "_inj"] = 1
            elif mode == "duplicate":
                dup_sample = corrupted.iloc[corr_idx].copy()
                dup_sample["_inj"] = 1
                corrupted = pd.concat([corrupted, dup_sample], ignore_index=True)
            elif mode == "ood_gaussian_distance":
                # OOD 1: Additive Gaussian perturbation (sigma = 3.0 miles, clipped to >0)
                noise = rng.normal(loc=0.0, scale=3.0, size=len(corr_idx))
                corrupted.loc[corr_idx, "trip_distance"] = np.maximum(0.1, corrupted.loc[corr_idx, "trip_distance"] + noise)
                corrupted.loc[corr_idx, "_inj"] = 1
            elif mode == "ood_location_permute":
                # OOD 2: Permute DOLocationID across corrupted rows (breaks zone-pair distance)
                permuted_dos = rng.permutation(corrupted.loc[corr_idx, "DOLocationID"].values)
                corrupted.loc[corr_idx, "DOLocationID"] = permuted_dos
                corrupted.loc[corr_idx, "_inj"] = 1

            truth = corrupted["_inj"]

            # ---------------------------------------------------------
            # (A) Basic Range Suite
            # ---------------------------------------------------------
            basic_flags = (
                corrupted["trip_distance"].isna() |
                corrupted["fare_amount"].isna() |
                (corrupted["trip_distance"] < 0.1) |
                (corrupted["trip_distance"] > 100.0) |
                (corrupted["fare_amount"] < 2.50) |
                (corrupted["fare_amount"] > 500.0) |
                (corrupted["tpep_dropoff_datetime"] <= corrupted["tpep_pickup_datetime"]) |
                corrupted.duplicated(subset=["tpep_pickup_datetime", "PULocationID", "DOLocationID", "trip_distance", "fare_amount"], keep="first")
            )
            sc_a = detection_scores(basic_flags, truth)
            records.append({
                "seed": seed, "method": "Basic_Range", "corruption_mode": mode, "is_ood": "ood" in mode,
                "precision": sc_a["precision"], "recall": sc_a["recall"], "f1": sc_a["f1"],
                "fp": sc_a["fp"], "fn": sc_a["fn"], "tp": sc_a["tp"],
                "fpr": sc_a["fp"] / int((truth == 0).sum())
            })

            # ---------------------------------------------------------
            # (B) Batch Distribution Assertions (Two-Sample KS + Mean Shift)
            # ---------------------------------------------------------
            batch_d = corrupted["trip_distance"].dropna().values
            ks_stat, ks_pval = stats.ks_2samp(batch_d, ref_distances)
            mean_shift = np.abs(np.mean(batch_d) - ref_mean)
            batch_flagged = bool((ks_pval < 0.01) or (mean_shift > 3.0 * (ref_std / np.sqrt(len(batch_d)))))
            # Batch-level test: if flagged, all rows or top 10% outliers flagged
            batch_row_flags = np.zeros(len(corrupted), dtype=bool)
            if batch_flagged:
                # Rank-based outlier flagging under distribution shift
                p95 = np.percentile(ref_distances, 95)
                batch_row_flags = (corrupted["trip_distance"].values > p95)
            sc_b = detection_scores(pd.Series(batch_row_flags), truth)
            records.append({
                "seed": seed, "method": "Batch_Distribution_GE", "corruption_mode": mode, "is_ood": "ood" in mode,
                "precision": sc_b["precision"], "recall": sc_b["recall"], "f1": sc_b["f1"],
                "fp": sc_b["fp"], "fn": sc_b["fn"], "tp": sc_b["tp"],
                "fpr": sc_b["fp"] / int((truth == 0).sum())
            })

            # ---------------------------------------------------------
            # (C) Epoch-Aware Bivariate Tariff + Speed
            # ---------------------------------------------------------
            epoch_tariff_flags = run_epoch_aware_tariff_check(corrupted)
            comb_c = basic_flags | epoch_tariff_flags
            sc_c = detection_scores(comb_c, truth)
            records.append({
                "seed": seed, "method": "Epoch_Aware_Tariff_Speed", "corruption_mode": mode, "is_ood": "ood" in mode,
                "precision": sc_c["precision"], "recall": sc_c["recall"], "f1": sc_c["f1"],
                "fp": sc_c["fp"], "fn": sc_c["fn"], "tp": sc_c["tp"],
                "fpr": sc_c["fp"] / int((truth == 0).sum())
            })

            # ---------------------------------------------------------
            # (D) NEW Zone-Pair Distance Consistency Check
            # ---------------------------------------------------------
            zp_flags = run_zone_pair_check(corrupted, zone_lookup, threshold_sigmas=3.5)
            comb_d = basic_flags | zp_flags
            sc_d = detection_scores(comb_d, truth)
            records.append({
                "seed": seed, "method": "Zone_Pair_Consistency", "corruption_mode": mode, "is_ood": "ood" in mode,
                "precision": sc_d["precision"], "recall": sc_d["recall"], "f1": sc_d["f1"],
                "fp": sc_d["fp"], "fn": sc_d["fn"], "tp": sc_d["tp"],
                "fpr": sc_d["fp"] / int((truth == 0).sum())
            })

            # ---------------------------------------------------------
            # (E) Isolation Forest (Multivariate Density Estimation)
            # ---------------------------------------------------------
            feat_test = corrupted[["trip_distance", "fare_amount", "PULocationID", "DOLocationID"]].fillna(0).values
            iso_preds = iso_forest.predict(feat_test)
            iso_flags = (iso_preds == -1)  # -1 denotes anomaly
            comb_e = basic_flags | iso_flags
            sc_e = detection_scores(comb_e, truth)
            records.append({
                "seed": seed, "method": "Isolation_Forest", "corruption_mode": mode, "is_ood": "ood" in mode,
                "precision": sc_e["precision"], "recall": sc_e["recall"], "f1": sc_e["f1"],
                "fp": sc_e["fp"], "fn": sc_e["fn"], "tp": sc_e["tp"],
                "fpr": sc_e["fp"] / int((truth == 0).sum())
            })

        if (seed + 1) % 5 == 0 or seed == 0:
            print(f" -> E2 seed {seed+1}/{n_seeds} completed.")

    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] E2 completed! Saved {len(df_out)} rows to {out_csv}")
    return df_out


if __name__ == "__main__":
    run_e2_baselines(n_seeds=20)
