"""F2: Detectability Frontier Benchmark across Baselines and Scale Factors (20 Seeds).
Evaluates distance scale factors c in {1.05, 1.10, 1.25, 1.50, 1.609, 2.0, 5.0, 10.0, 100.0}
across four methods:
1. Basic Range Suite
2. Great Expectations Batch Distribution Checks (KS + Mean Shift)
3. Epoch-Aware Statistical Bivariate Suite
4. Isolation Forest Baseline
Overlays the exact analytic range-check curve P(c*X > 100).
Also includes Amazon Reviews analogue for rating scale shifts.
Outputs tidy CSV to results/v2/f2_detectability_frontier_full.csv.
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
from checks import learn_baseline_stats, run_checks
from amazon_common import load_amazon_dataset, clean_amazon_baseline
from amazon_checks import run_amazon_checks

FARE_HIKE_TIMESTAMP = pd.Timestamp("2022-12-19")

def detection_metrics(flags, truth):
    y_pred = flags.to_numpy().astype(bool)
    y_true = truth.to_numpy().astype(bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "fpr": fpr, "f1": f1}


def run_epoch_aware_tariff_check(df):
    pickup_dates = pd.to_datetime(df["tpep_pickup_datetime"])
    dropoff_dates = pd.to_datetime(df["tpep_dropoff_datetime"])
    fares = df["fare_amount"].values
    distances = df["trip_distance"].values
    ratecodes = df["RatecodeID"].values if "RatecodeID" in df.columns else np.ones(len(df))

    dur_hours = np.maximum((dropoff_dates - pickup_dates).dt.total_seconds().values / 3600.0, 1e-4)
    v_mph = distances / dur_hours

    post_hike_mask = (pickup_dates >= FARE_HIKE_TIMESTAMP).values
    base_fare = np.where(post_hike_mask, 3.00, 2.50)

    speed_viol = v_mph > 55.0
    jfk_mask = (ratecodes == 2)
    expected_flat = np.where(post_hike_mask, 70.0, 52.0)
    jfk_viol = jfk_mask & ((fares < expected_flat - 5.0) | (fares > expected_flat + 40.0))

    d_clipped = np.maximum(distances, 0.1)
    eff_rate = (fares - base_fare) / d_clipped
    metered_viol = (~jfk_mask) & (distances > 1.0) & (eff_rate < 3.20)

    return speed_viol | jfk_viol | metered_viol


def run_f2_benchmark(n_seeds=20):
    print("=" * 80)
    print(f" [F2] RUNNING DETECTABILITY FRONTIER BENCHMARK ({n_seeds} SEEDS)")
    print("=" * 80)

    out_dir = os.path.join(ROOT, "results", "v2")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "f2_detectability_frontier_full.csv")

    # 1. NYC TLC Mobility
    tlc_file = os.path.join(ROOT, "data", "yellow_tripdata_2023-01.parquet")
    zones_file = os.path.join(ROOT, "data", "taxi_zone_lookup.csv")
    raw = add_borough(load_files([tlc_file], per_file=200000, seed=42), zones_file)
    tlc_pool = clean_baseline(raw).reset_index(drop=True)

    # Precompute empirical clean distance distribution for analytic curve P(c*X > 100)
    clean_distances = tlc_pool["trip_distance"].values
    scale_factors_tlc = [1.05, 1.10, 1.25, 1.50, 1.609, 2.0, 5.0, 10.0, 100.0]

    records = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        tlc_sample = tlc_pool.sample(60000, replace=True, random_state=seed).reset_index(drop=True)
        train_ref = tlc_sample.iloc[:20000].reset_index(drop=True)
        eval_df = tlc_sample.iloc[20000:].reset_index(drop=True)

        ref_distances = train_ref["trip_distance"].values
        ref_mean = np.mean(ref_distances)
        ref_std = np.std(ref_distances)

        # Fit Isolation Forest on reference batch
        iso = IsolationForest(contamination=0.043, n_estimators=60, random_state=seed, n_jobs=-1)
        iso_feats = train_ref[["trip_distance", "fare_amount", "PULocationID", "DOLocationID"]].values
        iso.fit(iso_feats)

        n_eval = len(eval_df)
        n_corrupt = int(n_eval * 0.10)  # 10% injection rate

        for c in scale_factors_tlc:
            # Analytic probability P(c * X > 100) = P(X > 100/c)
            analytic_p = float(np.mean(clean_distances > (100.0 / c)))

            corr = eval_df.copy()
            corr["_inj"] = 0
            corr_idx = rng.choice(n_eval, size=n_corrupt, replace=False)
            corr.loc[corr_idx, "trip_distance"] *= c
            corr.loc[corr_idx, "_inj"] = 1
            truth = corr["_inj"]

            # (1) Basic Range
            b_flags = (
                corr["trip_distance"].isna() |
                corr["fare_amount"].isna() |
                (corr["trip_distance"] < 0.1) |
                (corr["trip_distance"] > 100.0) |
                (corr["fare_amount"] < 2.50) |
                (corr["fare_amount"] > 500.0) |
                (corr["tpep_dropoff_datetime"] <= corr["tpep_pickup_datetime"]) |
                corr.duplicated(subset=["tpep_pickup_datetime", "PULocationID", "DOLocationID", "trip_distance", "fare_amount"], keep="first")
            )
            m_basic = detection_metrics(b_flags, truth)
            records.append({
                "domain": "NYC_TLC", "seed": seed, "scale_factor_c": c, "analytic_prob": analytic_p,
                "method": "Basic_Range", **m_basic
            })

            # (2) GE Batch Distribution Check
            batch_d = corr["trip_distance"].values
            ks_stat, ks_pval = stats.ks_2samp(batch_d, ref_distances)
            mean_shift = np.abs(np.mean(batch_d) - ref_mean)
            batch_flagged = bool((ks_pval < 0.01) or (mean_shift > 3.0 * (ref_std / np.sqrt(len(batch_d)))))
            ge_row_flags = np.zeros(len(corr), dtype=bool)
            if batch_flagged:
                p95 = np.percentile(ref_distances, 95)
                ge_row_flags = (batch_d > p95)
            m_ge = detection_metrics(pd.Series(ge_row_flags), truth)
            records.append({
                "domain": "NYC_TLC", "seed": seed, "scale_factor_c": c, "analytic_prob": analytic_p,
                "method": "GE_Batch_Distribution", **m_ge
            })

            # (3) Statistical Bivariate Suite
            stat_flags = run_epoch_aware_tariff_check(corr)
            m_stat = detection_metrics(b_flags | stat_flags, truth)
            records.append({
                "domain": "NYC_TLC", "seed": seed, "scale_factor_c": c, "analytic_prob": analytic_p,
                "method": "Statistical_Bivariate", **m_stat
            })

            # (4) Isolation Forest
            iso_eval_feats = corr[["trip_distance", "fare_amount", "PULocationID", "DOLocationID"]].values
            iso_preds = iso.predict(iso_eval_feats) == -1
            m_iso = detection_metrics(pd.Series(iso_preds), truth)
            records.append({
                "domain": "NYC_TLC", "seed": seed, "scale_factor_c": c, "analytic_prob": analytic_p,
                "method": "Isolation_Forest", **m_iso
            })

        if (seed + 1) % 5 == 0 or seed == 0:
            print(f" -> TLC completed seed {seed+1}/{n_seeds}")

    # 2. Amazon Reviews analogue
    amz_file = os.path.join(ROOT, "data", "amazon_reviews_appliances.parquet")
    meta_file = os.path.join(ROOT, "data", "amazon_meta_appliances.parquet")
    if os.path.exists(amz_file) and os.path.exists(meta_file):
        amz_raw = load_amazon_dataset(amz_file, meta_file, sample_size=80000, seed=42)
        amz_pool = clean_amazon_baseline(amz_raw).reset_index(drop=True)
        amz_scales = [0.2, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0, 100.0]

        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            sample_amz = amz_pool.sample(30000, replace=True, random_state=seed).reset_index(drop=True)
            n_amz = len(sample_amz)
            n_corr_amz = int(n_amz * 0.10)

            for c in amz_scales:
                corr_amz = sample_amz.copy()
                corr_amz["_inj"] = 0
                c_idx = rng.choice(n_amz, size=n_corr_amz, replace=False)
                new_ratings = np.clip(corr_amz.loc[c_idx, "rating"] * c, 0.5, 500.0)
                corr_amz.loc[c_idx, "rating"] = new_ratings
                corr_amz.loc[c_idx, "_inj"] = 1
                truth_amz = corr_amz["_inj"]

                # Basic Range on Amazon: rating between 1 and 5
                b_amz = (corr_amz["rating"].isna()) | (corr_amz["rating"] < 1.0) | (corr_amz["rating"] > 5.0)
                m_b_amz = detection_metrics(b_amz, truth_amz)
                records.append({
                    "domain": "Amazon_Reviews", "seed": seed, "scale_factor_c": c, "analytic_prob": float(np.mean(sample_amz["rating"] * c > 5.0)),
                    "method": "Basic_Range", **m_b_amz
                })

                # Statistical Suite on Amazon: sentiment contradiction + catalog divergence
                s_amz_flags, _ = run_amazon_checks(corr_amz, suite="statistical")
                m_s_amz = detection_metrics(s_amz_flags, truth_amz)
                records.append({
                    "domain": "Amazon_Reviews", "seed": seed, "scale_factor_c": c, "analytic_prob": float(np.mean(sample_amz["rating"] * c > 5.0)),
                    "method": "Statistical_Bivariate", **m_s_amz
                })

            if (seed + 1) % 5 == 0 or seed == 0:
                print(f" -> Amazon completed seed {seed+1}/{n_seeds}")

    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] F2 frontier complete! Saved {len(df_out)} rows to {out_csv}")
    return df_out

if __name__ == "__main__":
    run_f2_benchmark(n_seeds=20)
