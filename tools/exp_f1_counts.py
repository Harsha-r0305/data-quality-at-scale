"""F1: Detected vs Injected Counts Benchmark across 20 seeds.
Evaluates injection rates alpha in {0.01, 0.05, 0.10, 0.20} across all error modes
for both Basic (Range/Schema) and Statistical (Learned Bivariate) suites.
Outputs tidy CSV to results/v2/f1_detected_vs_injected.csv.
"""
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import load_files, add_borough, clean_baseline
from inject_errors import inject, KINDS
from checks import learn_baseline_stats, run_checks

def run_f1_benchmark(n_seeds=20):
    print("=" * 80)
    print(f" [F1] RUNNING DETECTED VS INJECTED COUNTS BENCHMARK ({n_seeds} SEEDS)")
    print("=" * 80)

    out_dir = os.path.join(ROOT, "results", "v2")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "f1_detected_vs_injected.csv")

    tlc_file = os.path.join(ROOT, "data", "yellow_tripdata_2023-01.parquet")
    zones_file = os.path.join(ROOT, "data", "taxi_zone_lookup.csv")
    raw = add_borough(load_files([tlc_file], per_file=200000, seed=42), zones_file)
    clean_pool = clean_baseline(raw).reset_index(drop=True)

    rates = [0.01, 0.05, 0.10, 0.20]
    records = []

    for seed in range(n_seeds):
        sample = clean_pool.sample(100000, replace=True, random_state=seed).reset_index(drop=True)
        # Learn reference stats on a disjoint 20k slice
        ref_df = sample.iloc[:20000]
        test_df = sample.iloc[20000:].reset_index(drop=True)
        stats = learn_baseline_stats(ref_df)

        for kind in KINDS:
            for rate in rates:
                corrupted = inject(test_df, kind=kind, rate=rate, seed=seed)
                y_true = corrupted["_inj"].to_numpy().astype(bool)
                n_inj = int(y_true.sum())

                for suite in ["basic", "statistical"]:
                    flags, _ = run_checks(corrupted, suite=suite, baseline_stats=stats)
                    y_pred = flags.to_numpy().astype(bool)

                    tp = int((y_true & y_pred).sum())
                    fp = int((~y_true & y_pred).sum())
                    fn = int((y_true & ~y_pred).sum())

                    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

                    records.append({
                        "domain": "NYC_TLC",
                        "seed": seed,
                        "error_mode": kind,
                        "nominal_rate": rate,
                        "suite": suite,
                        "total_rows": len(corrupted),
                        "n_injected": n_inj,
                        "n_detected_tp": tp,
                        "n_flagged_total": tp + fp,
                        "precision": prec,
                        "recall": rec,
                        "f1": f1
                    })

        if (seed + 1) % 5 == 0 or seed == 0:
            print(f" -> Completed seed {seed+1}/{n_seeds}")

    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] F1 benchmark complete! Saved {len(df_out)} rows to {out_csv}")
    return df_out

if __name__ == "__main__":
    run_f1_benchmark(n_seeds=20)
