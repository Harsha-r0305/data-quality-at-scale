"""Main Experiment Runner for Data Quality at Scale.

Runs detection and downstream ML impact experiments across multiple random seeds,
error types, corruption rates, and target subgroups (uniform vs Queens).
Evaluates both 'basic' (range/null/temporal) and 'statistical' (bivariate tariff) suites.
Records both MAE and RMSE metrics and saves results and run manifest to results/.
"""
import argparse
import glob
import json
import os
import platform
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from common import load_files, add_borough, clean_baseline, make_features, TARGET
from inject_errors import inject, KINDS
from checks import run_checks, learn_baseline_stats, detection_scores

def fit_eval(train, test, seed):
    """Train HistGradientBoostingRegressor and evaluate MAE and RMSE on test set."""
    train = train[train[TARGET].notna()]
    m = make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingRegressor(max_iter=100, random_state=seed)
    )
    m.fit(make_features(train), train[TARGET])
    pred = m.predict(make_features(test))
    
    rows = []
    # Overall metrics
    overall_mae = mean_absolute_error(test[TARGET], pred)
    overall_rmse = root_mean_squared_error(test[TARGET], pred)
    rows.append(("ALL", overall_mae, overall_rmse))
    
    # Per-borough metrics
    for b, g in test.groupby("borough"):
        if len(g) >= 200:
            idx = g.index.map(test.index.get_loc)
            b_mae = mean_absolute_error(g[TARGET], pred[idx])
            b_rmse = root_mean_squared_error(g[TARGET], pred[idx])
            rows.append((b, b_mae, b_rmse))
            
    return rows

def get_system_manifest():
    """Collect platform hardware, OS, and package version metadata."""
    import sklearn, great_expectations, pyarrow
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "packages": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "great_expectations": great_expectations.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--zones", default="data/taxi_zone_lookup.csv")
    ap.add_argument("--sample", type=int, default=200_000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--rates", nargs="+", type=float, default=[0.01, 0.05, 0.10, 0.20])
    ap.add_argument("--kinds", nargs="+", default=KINDS)
    ap.add_argument("--suites", nargs="+", default=["basic", "statistical"])
    ap.add_argument("--target-borough", default="Queens")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    files = sorted(sum([glob.glob(f) for f in a.files], []))
    if not files:
        raise FileNotFoundError(f"No files matched pattern: {a.files}")
        
    os.makedirs(a.out, exist_ok=True)
    
    print(f"Loading pool from {len(files)} files...")
    # Load raw data pool
    raw = add_borough(load_files(files, per_file=max(a.sample // len(files) * 2, 10000), seed=42), a.zones)
    clean_pool = clean_baseline(raw).reset_index(drop=True)
    print(f"Clean pool ready: {len(clean_pool):,} rows.")

    det_rows = []
    acc_rows = []

    for seed in a.seeds:
        print(f"\n==================== Starting Seed {seed} ====================")
        # 1. Deterministic train/test split on clean baseline BEFORE injection
        sample_size = min(a.sample, len(clean_pool))
        current_clean = clean_pool.sample(sample_size, random_state=seed).reset_index(drop=True)
        test = current_clean.sample(frac=0.2, random_state=seed)
        train = current_clean.drop(test.index).reset_index(drop=True)
        test = test.reset_index(drop=True)
        print(f"Seed {seed}: train={len(train):,} test={len(test):,}")

        # 2. Learn baseline statistical properties on clean training data
        baseline_stats = learn_baseline_stats(train)
        
        # 3. Fit baseline model on clean training data
        base_metrics = fit_eval(train, test, seed)
        for g, mae, rmse in base_metrics:
            for suite in a.suites:
                acc_rows.append(dict(
                    seed=seed, suite=suite, kind="none", rate=0.0, target="-",
                    variant="baseline", group=g, mae=mae, rmse=rmse
                ))

        # 4. Error injection and validation benchmark loop
        for kind in a.kinds:
            for rate in a.rates:
                for target in ["random", a.target_borough]:
                    mask = None if target == "random" else (train["borough"] == target)
                    # Inject errors (returns copy with _inj column)
                    bad = inject(train, kind, rate, seed=seed, target_mask=mask)
                    
                    for suite in a.suites:
                        flags, per_check, secs = run_checks(
                            bad.drop(columns=["_inj", "borough"]),
                            suite=suite,
                            baseline_stats=baseline_stats
                        )
                        sc = detection_scores(flags, bad["_inj"])
                        det_rows.append(dict(
                            seed=seed, suite=suite, kind=kind, rate=rate, target=target,
                            rows=len(bad), seconds=secs, **sc
                        ))
                        
                        # Downstream model evaluation: corrupted vs quarantined
                        quarantined = bad[~flags.to_numpy()].reset_index(drop=True)
                        for variant, tr in [("corrupted", bad), ("quarantined", quarantined)]:
                            res = fit_eval(tr, test, seed)
                            for g, mae, rmse in res:
                                acc_rows.append(dict(
                                    seed=seed, suite=suite, kind=kind, rate=rate,
                                    target=target, variant=variant, group=g,
                                    mae=mae, rmse=rmse
                                ))
                                
                    print(f"Seed {seed} | {kind:14s} | rate={rate:.2f} | target={target:7s} complete.")

    # Convert results to DataFrames
    det_df = pd.DataFrame(det_rows)
    det_df.to_csv(f"{a.out}/detection.csv", index=False)
    print(f"\nSaved detection metrics to {a.out}/detection.csv ({len(det_df)} rows)")

    acc_df = pd.DataFrame(acc_rows)
    # Calculate percentage increases relative to each seed's clean baseline
    b_mae = acc_df[acc_df["variant"] == "baseline"].set_index(["seed", "suite", "group"])["mae"]
    b_rmse = acc_df[acc_df["variant"] == "baseline"].set_index(["seed", "suite", "group"])["rmse"]
    
    idx_keys = list(zip(acc_df["seed"], acc_df["suite"], acc_df["group"]))
    acc_df["mae_increase_pct"] = 100.0 * (acc_df["mae"].values / b_mae.reindex(idx_keys).values - 1.0)
    acc_df["rmse_increase_pct"] = 100.0 * (acc_df["rmse"].values / b_rmse.reindex(idx_keys).values - 1.0)
    acc_df.to_csv(f"{a.out}/accuracy.csv", index=False)
    print(f"Saved accuracy metrics to {a.out}/accuracy.csv ({len(acc_df)} rows)")

    # Save run manifest
    manifest = get_system_manifest()
    manifest["config"] = {
        "files_count": len(files),
        "sample": a.sample,
        "seeds": a.seeds,
        "rates": a.rates,
        "kinds": a.kinds,
        "suites": a.suites,
        "target_borough": a.target_borough,
    }
    with open(f"{a.out}/run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved run manifest to {a.out}/run_manifest.json")
