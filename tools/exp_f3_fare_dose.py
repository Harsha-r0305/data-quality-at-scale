"""F3: Subgroup Dose-Response Benchmark for unit_fare (20 seeds).
Evaluates within-subgroup corruption rate in {0.05, 0.10, 0.25, 0.50, 0.83, 1.00}
across Queens, Manhattan, Brooklyn, Bronx, and Citywide for unit_fare corruption mode.
Outputs tidy CSV to results/v2/f3_unitfare_subgroup_dose_response.csv.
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

def fit_eval(train_df, test_df, seed):
    m = make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingRegressor(max_iter=50, early_stopping=True, random_state=seed)
    )
    m.fit(make_features(train_df), train_df[TARGET])
    return m.predict(make_features(test_df))

def run_f3_fare_dose(n_seeds=20):
    print("=" * 80)
    print(f" [F3] RUNNING UNIT_FARE SUBGROUP DOSE-RESPONSE BENCHMARK ({n_seeds} SEEDS)")
    print("=" * 80)

    out_dir = os.path.join(ROOT, "results", "v2")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "f3_unitfare_subgroup_dose_response.csv")

    tlc_file = os.path.join(ROOT, "data", "yellow_tripdata_2023-01.parquet")
    zones_file = os.path.join(ROOT, "data", "taxi_zone_lookup.csv")
    raw = add_borough(load_files([tlc_file], per_file=200000, seed=42), zones_file)
    clean_pool = clean_baseline(raw).reset_index(drop=True)

    doses = [0.05, 0.10, 0.25, 0.50, 0.83, 1.00]
    boroughs = ["Queens", "Manhattan", "Brooklyn", "Bronx"]
    records = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        sample = clean_pool.sample(60000, replace=True, random_state=seed).reset_index(drop=True)
        test = sample.sample(12000, random_state=seed).reset_index(drop=True)
        train = sample.drop(test.index).reset_index(drop=True)

        base_preds = fit_eval(train, test, seed)
        base_mae_all = float(mean_absolute_error(test[TARGET], base_preds))
        base_mae_bg = {b: float(mean_absolute_error(test.loc[test["borough"] == b, TARGET], base_preds[test["borough"] == b])) for b in boroughs}

        for b in boroughs:
            bg_indices = np.flatnonzero(train["borough"].values == b)
            n_bg = len(bg_indices)
            if n_bg == 0:
                continue

            for dose in doses:
                n_corrupt = int(n_bg * dose)
                corrupted = train.copy()
                corrupted["_inj"] = 0
                if n_corrupt > 0:
                    c_idx = rng.choice(bg_indices, size=n_corrupt, replace=False)
                    corrupted.loc[c_idx, "fare_amount"] *= 100.0
                    corrupted.loc[c_idx, "_inj"] = 1

                preds = fit_eval(corrupted, test, seed)
                mae_all = float(mean_absolute_error(test[TARGET], preds))
                mae_bg = float(mean_absolute_error(test.loc[test["borough"] == b, TARGET], preds[test["borough"] == b]))

                records.append({
                    "seed": seed,
                    "target_subgroup": b,
                    "dose_rate": dose,
                    "n_subgroup_train": n_bg,
                    "n_corrupted": n_corrupt,
                    "clean_mae_all": base_mae_all,
                    "corrupted_mae_all": mae_all,
                    "dmae_all_pct": ((mae_all - base_mae_all) / base_mae_all) * 100.0,
                    "clean_mae_subgroup": base_mae_bg[b],
                    "corrupted_mae_subgroup": mae_bg,
                    "dmae_subgroup_pct": ((mae_bg - base_mae_bg[b]) / base_mae_bg[b]) * 100.0
                })

        if (seed + 1) % 5 == 0 or seed == 0:
            print(f" -> Completed seed {seed+1}/{n_seeds}")

    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] F3 fare dose-response complete! Saved {len(df_out)} rows to {out_csv}")
    return df_out

if __name__ == "__main__":
    run_f3_fare_dose(n_seeds=20)
