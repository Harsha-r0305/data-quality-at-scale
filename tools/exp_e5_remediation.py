"""E5: Remediation Strategy Comparison Benchmark (Parallelized).
Evaluates 8 remediation interventions under identical controlled experimental conditions:
1. Untreated (corrupted baseline)
2. Batch Reject (reject batch; retain prior clean model)
3. Random Drop (sample size control: drop same row count as statistical quarantine)
4. Range Quarantine (quarantine rows flagged by basic range check)
5. Statistical Quarantine (quarantine rows flagged by bivariate speed/tariff bounds)
6. Oracle Quarantine (quarantine strictly true corrupted rows: _inj == 1)
7. Quarantine + Repair Invert (divide flagged trip_distance by 1.609)
8. Quarantine + Repair Impute (impute flagged trip_distance via conditional borough median)

Reports:
- MAE per subgroup (Queens, Manhattan, Brooklyn, Bronx) and overall MAE
- % Clean rows discarded (False Positive Cost)
- % Corrupted rows retained (False Negative Cost)
- Train sample size
Outputs tidy CSV to results/v2/e5_remediation_comparison.csv.
"""
import os
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import load_files, add_borough, clean_baseline, make_features, TARGET
from checks import run_checks, learn_baseline_stats


def fit_eval(train_df, test_df, seed):
    """Fit HistGradientBoostingRegressor and return dict of MAEs."""
    train_clean = train_df[train_df[TARGET].notna()].copy()
    if len(train_clean) == 0:
        return {"ALL": np.nan, "Queens": np.nan, "Manhattan": np.nan, "Brooklyn": np.nan, "Bronx": np.nan}
    m = make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingRegressor(max_iter=60, early_stopping=True, random_state=seed)
    )
    m.fit(make_features(train_clean), train_clean[TARGET])
    preds = m.predict(make_features(test_df))

    res = {"ALL": float(mean_absolute_error(test_df[TARGET], preds))}
    for b in ["Queens", "Manhattan", "Brooklyn", "Bronx"]:
        mask = (test_df["borough"] == b).values
        if mask.sum() > 0:
            res[b] = float(mean_absolute_error(test_df.loc[mask, TARGET], preds[mask]))
        else:
            res[b] = np.nan
    return res


def process_single_seed(seed, clean_pool, scenarios):
    rng = np.random.default_rng(seed)
    seed_records = []

    # Stratified test set
    test_parts = []
    for b in ["Manhattan", "Queens", "Brooklyn", "Bronx"]:
        b_pool = clean_pool[clean_pool["borough"] == b]
        test_parts.append(b_pool.sample(n=min(1000, len(b_pool)), random_state=seed))
    test = pd.concat(test_parts).reset_index(drop=True)

    train_pool = clean_pool.drop(index=[t for t in test.index if t in clean_pool.index]).reset_index(drop=True)
    train_clean = train_pool.sample(n=min(80000, len(train_pool)), replace=True, random_state=seed).reset_index(drop=True)

    # Clean reference baseline
    baseline_stats = learn_baseline_stats(train_clean)
    clean_maes = fit_eval(train_clean, test, seed)

    for scenario in scenarios:
        corrupted = train_clean.copy()
        corrupted["_inj"] = 0

        if scenario == "subgroup_queens":
            q_idx = np.flatnonzero(corrupted["borough"] == "Queens")
            n_corr = int(len(q_idx) * 0.50)  # 50% within Queens
            corr_rows = rng.choice(q_idx, size=n_corr, replace=False)
        else:
            n_corr = int(len(corrupted) * 0.10)  # 10% uniform
            corr_rows = rng.choice(len(corrupted), size=n_corr, replace=False)

        corrupted.loc[corr_rows, "trip_distance"] *= 1.609
        corrupted.loc[corr_rows, "_inj"] = 1

        n_total_clean = int((corrupted["_inj"] == 0).sum())
        n_total_corrupt = int((corrupted["_inj"] == 1).sum())

        # Detection suites
        basic_flags, _, _ = run_checks(corrupted.drop(columns=["_inj", "borough"]), suite="basic", baseline_stats=baseline_stats)
        stat_flags, _, _ = run_checks(corrupted.drop(columns=["_inj", "borough"]), suite="statistical", baseline_stats=baseline_stats)
        oracle_flags = (corrupted["_inj"] == 1).values

        # Conditional borough median for imputation repair
        borough_medians = train_clean.groupby("borough")["trip_distance"].median().to_dict()

        # 1. Untreated
        untreated_maes = fit_eval(corrupted, test, seed)
        seed_records.append({
            "seed": seed, "scenario": scenario, "remediation": "Untreated",
            "clean_discarded_pct": 0.0, "corrupt_retained_pct": 100.0,
            "n_train_final": len(corrupted),
            "mae_all": untreated_maes["ALL"], "mae_queens": untreated_maes["Queens"],
            "mae_manhattan": untreated_maes["Manhattan"], "mae_brooklyn": untreated_maes["Brooklyn"], "mae_bronx": untreated_maes["Bronx"],
            "clean_baseline_mae_all": clean_maes["ALL"], "clean_baseline_mae_queens": clean_maes["Queens"]
        })

        # 2. Batch Reject (Fallback to prior clean model)
        seed_records.append({
            "seed": seed, "scenario": scenario, "remediation": "Batch_Reject",
            "clean_discarded_pct": 100.0, "corrupt_retained_pct": 0.0,
            "n_train_final": len(train_clean),
            "mae_all": clean_maes["ALL"], "mae_queens": clean_maes["Queens"],
            "mae_manhattan": clean_maes["Manhattan"], "mae_brooklyn": clean_maes["Brooklyn"], "mae_bronx": clean_maes["Bronx"],
            "clean_baseline_mae_all": clean_maes["ALL"], "clean_baseline_mae_queens": clean_maes["Queens"]
        })

        # 3. Statistical Quarantine
        stat_keep = ~stat_flags
        df_stat = corrupted[stat_keep].copy()
        stat_fp = int(((corrupted["_inj"] == 0) & stat_flags).sum())
        stat_fn = int(((corrupted["_inj"] == 1) & ~stat_flags).sum())
        stat_clean_discarded = (stat_fp / n_total_clean) * 100.0 if n_total_clean > 0 else 0.0
        stat_corrupt_retained = (stat_fn / n_total_corrupt) * 100.0 if n_total_corrupt > 0 else 0.0
        stat_maes = fit_eval(df_stat, test, seed)
        seed_records.append({
            "seed": seed, "scenario": scenario, "remediation": "Statistical_Quarantine",
            "clean_discarded_pct": stat_clean_discarded, "corrupt_retained_pct": stat_corrupt_retained,
            "n_train_final": len(df_stat),
            "mae_all": stat_maes["ALL"], "mae_queens": stat_maes["Queens"],
            "mae_manhattan": stat_maes["Manhattan"], "mae_brooklyn": stat_maes["Brooklyn"], "mae_bronx": stat_maes["Bronx"],
            "clean_baseline_mae_all": clean_maes["ALL"], "clean_baseline_mae_queens": clean_maes["Queens"]
        })

        # 4. Random Drop Control
        n_dropped_stat = int(stat_flags.sum())
        rand_drop_idx = rng.choice(len(corrupted), size=min(n_dropped_stat, len(corrupted)), replace=False)
        df_rand = corrupted.drop(corrupted.index[rand_drop_idx]).copy()
        rand_fp = int((df_rand["_inj"] == 0).sum())
        rand_clean_discarded = ((n_total_clean - rand_fp) / n_total_clean) * 100.0 if n_total_clean > 0 else 0.0
        rand_corrupt_retained = (int((df_rand["_inj"] == 1).sum()) / n_total_corrupt) * 100.0 if n_total_corrupt > 0 else 0.0
        rand_maes = fit_eval(df_rand, test, seed)
        seed_records.append({
            "seed": seed, "scenario": scenario, "remediation": "Random_Drop_Control",
            "clean_discarded_pct": rand_clean_discarded, "corrupt_retained_pct": rand_corrupt_retained,
            "n_train_final": len(df_rand),
            "mae_all": rand_maes["ALL"], "mae_queens": rand_maes["Queens"],
            "mae_manhattan": rand_maes["Manhattan"], "mae_brooklyn": rand_maes["Brooklyn"], "mae_bronx": rand_maes["Bronx"],
            "clean_baseline_mae_all": clean_maes["ALL"], "clean_baseline_mae_queens": clean_maes["Queens"]
        })

        # 5. Range Quarantine
        basic_keep = ~basic_flags
        df_basic = corrupted[basic_keep].copy()
        basic_fp = int(((corrupted["_inj"] == 0) & basic_flags).sum())
        basic_fn = int(((corrupted["_inj"] == 1) & ~basic_flags).sum())
        basic_clean_discarded = (basic_fp / n_total_clean) * 100.0 if n_total_clean > 0 else 0.0
        basic_corrupt_retained = (basic_fn / n_total_corrupt) * 100.0 if n_total_corrupt > 0 else 0.0
        basic_maes = fit_eval(df_basic, test, seed)
        seed_records.append({
            "seed": seed, "scenario": scenario, "remediation": "Range_Quarantine",
            "clean_discarded_pct": basic_clean_discarded, "corrupt_retained_pct": basic_corrupt_retained,
            "n_train_final": len(df_basic),
            "mae_all": basic_maes["ALL"], "mae_queens": basic_maes["Queens"],
            "mae_manhattan": basic_maes["Manhattan"], "mae_brooklyn": basic_maes["Brooklyn"], "mae_bronx": basic_maes["Bronx"],
            "clean_baseline_mae_all": clean_maes["ALL"], "clean_baseline_mae_queens": clean_maes["Queens"]
        })

        # 6. Oracle Quarantine
        oracle_keep = ~oracle_flags
        df_oracle = corrupted[oracle_keep].copy()
        oracle_maes = fit_eval(df_oracle, test, seed)
        seed_records.append({
            "seed": seed, "scenario": scenario, "remediation": "Oracle_Quarantine",
            "clean_discarded_pct": 0.0, "corrupt_retained_pct": 0.0,
            "n_train_final": len(df_oracle),
            "mae_all": oracle_maes["ALL"], "mae_queens": oracle_maes["Queens"],
            "mae_manhattan": oracle_maes["Manhattan"], "mae_brooklyn": oracle_maes["Brooklyn"], "mae_bronx": oracle_maes["Bronx"],
            "clean_baseline_mae_all": clean_maes["ALL"], "clean_baseline_mae_queens": clean_maes["Queens"]
        })

        # 7. Quarantine + Repair Invert
        df_repair_inv = corrupted.copy()
        flagged_idx = np.flatnonzero(stat_flags)
        df_repair_inv.loc[df_repair_inv.index[flagged_idx], "trip_distance"] /= 1.609
        rep_inv_maes = fit_eval(df_repair_inv, test, seed)
        seed_records.append({
            "seed": seed, "scenario": scenario, "remediation": "Repair_Inversion",
            "clean_discarded_pct": 0.0, "corrupt_retained_pct": 0.0,
            "n_train_final": len(df_repair_inv),
            "mae_all": rep_inv_maes["ALL"], "mae_queens": rep_inv_maes["Queens"],
            "mae_manhattan": rep_inv_maes["Manhattan"], "mae_brooklyn": rep_inv_maes["Brooklyn"], "mae_bronx": rep_inv_maes["Bronx"],
            "clean_baseline_mae_all": clean_maes["ALL"], "clean_baseline_mae_queens": clean_maes["Queens"]
        })

        # 8. Quarantine + Repair Impute
        df_repair_imp = corrupted.copy()
        for b, med in borough_medians.items():
            b_flagged = (df_repair_imp["borough"] == b) & stat_flags
            df_repair_imp.loc[b_flagged, "trip_distance"] = med
        rep_imp_maes = fit_eval(df_repair_imp, test, seed)
        seed_records.append({
            "seed": seed, "scenario": scenario, "remediation": "Repair_Median_Impute",
            "clean_discarded_pct": 0.0, "corrupt_retained_pct": 0.0,
            "n_train_final": len(df_repair_imp),
            "mae_all": rep_imp_maes["ALL"], "mae_queens": rep_imp_maes["Queens"],
            "mae_manhattan": rep_imp_maes["Manhattan"], "mae_brooklyn": rep_imp_maes["Brooklyn"], "mae_bronx": rep_imp_maes["Bronx"],
            "clean_baseline_mae_all": clean_maes["ALL"], "clean_baseline_mae_queens": clean_maes["Queens"]
        })

    return seed_records


def run_e5_remediation(n_seeds=20, n_jobs=4):
    print("=" * 80)
    print(f" [E5] RUNNING REMEDIATION STRATEGY COMPARISON ({n_seeds} SEEDS, {n_jobs} JOBS)")
    print("=" * 80)

    out_dir = os.path.join(ROOT, "results", "v2")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "e5_remediation_comparison.csv")

    tlc_file = os.path.join(ROOT, "data", "yellow_tripdata_2023-01.parquet")
    zones_file = os.path.join(ROOT, "data", "taxi_zone_lookup.csv")

    raw = add_borough(load_files([tlc_file], per_file=250000, seed=42), zones_file)
    if "RatecodeID" not in raw.columns:
        raw["RatecodeID"] = 1.0
    clean_pool = clean_baseline(raw).reset_index(drop=True)

    scenarios = ["subgroup_queens", "uniform_all"]

    # Run seeds in parallel
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(process_single_seed)(seed, clean_pool, scenarios) for seed in range(n_seeds)
    )

    all_records = [rec for sublist in results for rec in sublist]
    df_out = pd.DataFrame(all_records)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] E5 completed! Saved {len(df_out)} rows to {out_csv}")
    return df_out


if __name__ == "__main__":
    run_e5_remediation(n_seeds=20, n_jobs=4)
