"""E1: Detectability Frontier Benchmark.
Evaluates detection recall, precision, and FPR across varying corruption intensities (scale factor c).
Computes empirical detection alongside theoretical analytic CDF P(c * X > U).
Outputs tidy CSV to results/v2/e1_detectability_frontier.csv.
"""
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import load_files, add_borough, clean_baseline
from checks import run_checks, learn_baseline_stats, detection_scores
from amazon_common import load_amazon_data, clean_baseline as clean_amazon_baseline
from amazon_checks import run_amazon_checks, learn_amazon_baseline_stats, detection_scores as amazon_detection_scores


def run_e1_frontier(n_seeds=20):
    print("=" * 80)
    print(f" [E1] RUNNING DETECTABILITY FRONTIER EXPERIMENT ({n_seeds} SEEDS)")
    print("=" * 80)

    out_dir = os.path.join(ROOT, "results", "v2")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "e1_detectability_frontier.csv")

    # -----------------------------------------------------------------
    # Part 1: Mobility (NYC TLC) trip_distance scale frontier
    # -----------------------------------------------------------------
    print("\n--- Part 1: NYC TLC Unit Distance Multiplier Frontier ---")
    tlc_file = os.path.join(ROOT, "data", "yellow_tripdata_2023-01.parquet")
    zones_file = os.path.join(ROOT, "data", "taxi_zone_lookup.csv")
    
    raw = add_borough(load_files([tlc_file], per_file=100000, seed=42), zones_file)
    clean_pool = clean_baseline(raw).reset_index(drop=True)
    clean_distances = clean_pool["trip_distance"].values
    ecdf = lambda threshold: np.mean(clean_distances <= threshold)

    scale_factors = [1.05, 1.10, 1.25, 1.50, 1.609, 2.0, 5.0, 10.0, 100.0]
    records = []

    for seed in range(n_seeds):
        # 80/20 train/test split on clean baseline before injection
        sample = clean_pool.sample(100000, replace=True, random_state=seed).reset_index(drop=True)
        n_train = int(len(sample) * 0.8)
        train = sample.iloc[:n_train].copy()
        
        # Learn clean baseline tariff/speed statistics strictly from clean training split
        b_stats = learn_baseline_stats(train)
        corr_rate = 0.10
        n_corrupt = int(len(train) * corr_rate)

        for c in scale_factors:
            # Theoretical range check detection probability: P(c * X > 100.0) = 1 - ECDF(100 / c)
            analytic_prob = float(1.0 - ecdf(100.0 / c)) if c > 0 else 0.0

            # Inject scale factor c into trip_distance
            corrupted = train.copy()
            corrupted["_inj"] = 0
            rng = np.random.default_rng(seed)
            corr_idx = rng.choice(len(corrupted), size=n_corrupt, replace=False)
            corrupted.loc[corr_idx, "trip_distance"] = corrupted.loc[corr_idx, "trip_distance"] * c
            corrupted.loc[corr_idx, "_inj"] = 1

            # 1. Basic Suite
            flags_basic, _, sec_basic = run_checks(
                corrupted.drop(columns=["_inj", "borough"]), suite="basic", baseline_stats=b_stats
            )
            sc_basic = detection_scores(flags_basic, corrupted["_inj"])
            n_clean = int((corrupted["_inj"] == 0).sum())
            fpr_basic = sc_basic["fp"] / n_clean if n_clean > 0 else 0.0

            records.append({
                "domain": "NYC_TLC",
                "target_feature": "trip_distance",
                "scale_factor_c": c,
                "analytic_prob": analytic_prob,
                "seed": seed,
                "suite": "basic",
                "tp": sc_basic["tp"],
                "fp": sc_basic["fp"],
                "fn": sc_basic["fn"],
                "precision": sc_basic["precision"],
                "recall": sc_basic["recall"],
                "fpr": fpr_basic,
                "f1": sc_basic["f1"],
                "latency_sec": sec_basic
            })

            # 2. Statistical Suite
            flags_stat, _, sec_stat = run_checks(
                corrupted.drop(columns=["_inj", "borough"]), suite="statistical", baseline_stats=b_stats
            )
            sc_stat = detection_scores(flags_stat, corrupted["_inj"])
            fpr_stat = sc_stat["fp"] / n_clean if n_clean > 0 else 0.0

            records.append({
                "domain": "NYC_TLC",
                "target_feature": "trip_distance",
                "scale_factor_c": c,
                "analytic_prob": analytic_prob,
                "seed": seed,
                "suite": "statistical",
                "tp": sc_stat["tp"],
                "fp": sc_stat["fp"],
                "fn": sc_stat["fn"],
                "precision": sc_stat["precision"],
                "recall": sc_stat["recall"],
                "fpr": fpr_stat,
                "f1": sc_stat["f1"],
                "latency_sec": sec_stat
            })

        if (seed + 1) % 5 == 0 or seed == 0:
            print(f" -> TLC seed {seed+1}/{n_seeds} completed.")

    # -----------------------------------------------------------------
    # Part 2: Amazon Reviews rating scale and shift analogues
    # -----------------------------------------------------------------
    print("\n--- Part 2: Amazon Reviews Rating Scale & Inversion Frontier ---")
    amz_rev = os.path.join(ROOT, "data", "amazon_reviews_appliances.parquet")
    amz_meta = os.path.join(ROOT, "data", "amazon_meta_appliances.parquet")
    df_amz = load_amazon_data(amz_rev, amz_meta, sample=50000, seed=42)
    clean_amz_pool = clean_amazon_baseline(df_amz).reset_index(drop=True)

    amazon_scales = [0.2, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0, 100.0]

    for seed in range(n_seeds):
        sample = clean_amz_pool.sample(35000, replace=True, random_state=seed).reset_index(drop=True)
        n_train = int(len(sample) * 0.8)
        train = sample.iloc[:n_train].copy()
        b_stats = learn_amazon_baseline_stats(train)
        n_corrupt = int(len(train) * 0.10)

        for c in amazon_scales:
            # Analytic range check prob: P(c * R > 5.0 or c * R < 1.0)
            clean_r = train["rating"].values
            analytic_prob = float(np.mean((c * clean_r > 5.0) | (c * clean_r < 1.0)))

            corrupted = train.copy()
            corrupted["_inj"] = 0
            rng = np.random.default_rng(seed)
            corr_idx = rng.choice(len(corrupted), size=n_corrupt, replace=False)
            corrupted.loc[corr_idx, "rating"] = corrupted.loc[corr_idx, "rating"] * c
            corrupted.loc[corr_idx, "_inj"] = 1

            # Basic suite
            flags_basic, _, sec_basic = run_amazon_checks(
                corrupted.drop(columns=["_inj"]), suite="basic", baseline_stats=b_stats
            )
            sc_basic = amazon_detection_scores(flags_basic, corrupted["_inj"])
            n_clean = int((corrupted["_inj"] == 0).sum())
            fpr_basic = sc_basic["fp"] / n_clean if n_clean > 0 else 0.0

            records.append({
                "domain": "Amazon_Reviews",
                "target_feature": "rating",
                "scale_factor_c": c,
                "analytic_prob": analytic_prob,
                "seed": seed,
                "suite": "basic",
                "tp": sc_basic["tp"],
                "fp": sc_basic["fp"],
                "fn": sc_basic["fn"],
                "precision": sc_basic["precision"],
                "recall": sc_basic["recall"],
                "fpr": fpr_basic,
                "f1": sc_basic["f1"],
                "latency_sec": sec_basic
            })

            # Statistical suite
            flags_stat, _, sec_stat = run_amazon_checks(
                corrupted.drop(columns=["_inj"]), suite="statistical", baseline_stats=b_stats
            )
            sc_stat = amazon_detection_scores(flags_stat, corrupted["_inj"])
            fpr_stat = sc_stat["fp"] / n_clean if n_clean > 0 else 0.0

            records.append({
                "domain": "Amazon_Reviews",
                "target_feature": "rating",
                "scale_factor_c": c,
                "analytic_prob": analytic_prob,
                "seed": seed,
                "suite": "statistical",
                "tp": sc_stat["tp"],
                "fp": sc_stat["fp"],
                "fn": sc_stat["fn"],
                "precision": sc_stat["precision"],
                "recall": sc_stat["recall"],
                "fpr": fpr_stat,
                "f1": sc_stat["f1"],
                "latency_sec": sec_stat
            })

        if (seed + 1) % 5 == 0 or seed == 0:
            print(f" -> Amazon seed {seed+1}/{n_seeds} completed.")

    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] E1 completed! Saved {len(df_out)} rows to {out_csv}")
    return df_out


if __name__ == "__main__":
    run_e1_frontier(n_seeds=20)
