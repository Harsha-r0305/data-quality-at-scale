"""E4: Alarm-Gap Analysis Benchmark.
Evaluates 2D grid of Subgroup Share (s) x Within-Subgroup Corruption Rate (r).
Computes Citywide dMAE and Subgroup dMAE.
Identifies the "Alarm Gap" regime where citywide alert threshold (+5%) is NOT triggered,
yet subgroup degradation exceeds critical threshold (dMAE >= +20%).
Outputs tidy CSV to results/v2/e4_alarm_gap_grid.csv.
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import load_files, add_borough, clean_baseline, make_features, TARGET


def fit_eval_tlc(train_df, test_df, seed):
    """Train HistGradientBoostingRegressor and predict on test_df."""
    train_clean = train_df[train_df[TARGET].notna()].copy()
    m = make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingRegressor(max_iter=60, early_stopping=True, random_state=seed)
    )
    m.fit(make_features(train_clean), train_clean[TARGET])
    return m.predict(make_features(test_df))


def run_e4_alarmgap(n_seeds=20):
    print("=" * 80)
    print(f" [E4] RUNNING ALARM-GAP ANALYSIS BENCHMARK ({n_seeds} SEEDS)")
    print("=" * 80)

    out_dir = os.path.join(ROOT, "results", "v2")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "e4_alarm_gap_grid.csv")

    tlc_file = os.path.join(ROOT, "data", "yellow_tripdata_2023-01.parquet")
    zones_file = os.path.join(ROOT, "data", "taxi_zone_lookup.csv")

    raw = add_borough(load_files([tlc_file], per_file=200000, seed=42), zones_file)
    clean_pool = clean_baseline(raw).reset_index(drop=True)

    # Grid parameters
    subgroup_shares = [0.01, 0.02, 0.05, 0.098, 0.15, 0.25, 0.40]  # Note: 0.098 reflects natural Queens share ~9.8%
    within_corruption_rates = [0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00]

    records = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        
        # Test split: 20k rows from clean pool
        sample = clean_pool.sample(80000, replace=True, random_state=seed).reset_index(drop=True)
        test = sample.sample(15000, random_state=seed).reset_index(drop=True)
        train_pool = sample.drop(test.index).reset_index(drop=True)

        # Baseline clean evaluation
        base_preds = fit_eval_tlc(train_pool, test, seed)
        base_mae_all = float(mean_absolute_error(test[TARGET], base_preds))
        
        # Use Queens as the canonical realistic subgroup
        queens_test_mask = test["borough"] == "Queens"
        if queens_test_mask.sum() == 0:
            continue
        base_mae_sg = float(mean_absolute_error(test.loc[queens_test_mask, TARGET], base_preds[queens_test_mask]))

        q_pool = train_pool[train_pool["borough"] == "Queens"].copy().reset_index(drop=True)
        other_pool = train_pool[train_pool["borough"] != "Queens"].copy().reset_index(drop=True)

        total_train_n = 40000

        for share in subgroup_shares:
            n_sg = int(total_train_n * share)
            n_other = total_train_n - n_sg

            # Sample synthetic training batch matching exact subgroup share
            sg_sample = q_pool.sample(n=n_sg, replace=True, random_state=seed).reset_index(drop=True)
            other_sample = other_pool.sample(n=n_other, replace=True, random_state=seed).reset_index(drop=True)
            batch = pd.concat([sg_sample, other_sample], ignore_index=True)
            batch_sg_indices = np.arange(n_sg)

            for corr_rate in within_corruption_rates:
                corrupted = batch.copy()
                corrupted["_inj"] = 0
                n_corrupt = int(n_sg * corr_rate)

                if n_corrupt > 0:
                    corr_idx = rng.choice(batch_sg_indices, size=n_corrupt, replace=False)
                    corrupted.loc[corr_idx, "trip_distance"] *= 1.609
                    corrupted.loc[corr_idx, "_inj"] = 1

                preds_corr = fit_eval_tlc(corrupted, test, seed)
                corr_mae_all = float(mean_absolute_error(test[TARGET], preds_corr))
                corr_mae_sg = float(mean_absolute_error(test.loc[queens_test_mask, TARGET], preds_corr[queens_test_mask]))

                dmae_all_pct = ((corr_mae_all - base_mae_all) / base_mae_all) * 100.0
                dmae_sg_pct = ((corr_mae_sg - base_mae_sg) / base_mae_sg) * 100.0

                # Alarm Gap: citywide alert < 5% BUT subgroup degradation >= 20%
                is_alarm_gap = bool((dmae_all_pct < 5.0) and (dmae_sg_pct >= 20.0))

                records.append({
                    "seed": seed,
                    "subgroup_share": share,
                    "within_subgroup_corruption_rate": corr_rate,
                    "effective_global_corruption_rate": share * corr_rate,
                    "n_train_subgroup": n_sg,
                    "n_corrupted": n_corrupt,
                    "clean_mae_all": base_mae_all,
                    "corrupted_mae_all": corr_mae_all,
                    "dmae_all_pct": dmae_all_pct,
                    "clean_mae_subgroup": base_mae_sg,
                    "corrupted_mae_subgroup": corr_mae_sg,
                    "dmae_subgroup_pct": dmae_sg_pct,
                    "citywide_alarm_fired_5pct": bool(dmae_all_pct >= 5.0),
                    "subgroup_critical_20pct": bool(dmae_sg_pct >= 20.0),
                    "is_alarm_gap": is_alarm_gap
                })

        if (seed + 1) % 5 == 0 or seed == 0:
            print(f" -> Alarm-gap seed {seed+1}/{n_seeds} completed.")

    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] E4 completed! Saved {len(df_out)} rows to {out_csv}")
    return df_out


if __name__ == "__main__":
    run_e4_alarmgap(n_seeds=20)
