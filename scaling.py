"""Runtime Scalability and Natural Anomaly Benchmark on Raw TLC Parquet Files.

Iterates over raw monthly Parquet files (including natural data anomalies) to
measure Great Expectations check runtime vs. cumulative dataset size (up to ~100M rows),
throughput in rows/second, and natural failure counts per expectation.
"""
import argparse
import glob
import os
import time
import tracemalloc
import pandas as pd
from common import COLS
from checks import run_checks

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out-scaling", default="results/scaling.csv")
    ap.add_argument("--out-anomalies", default="results/real_anomalies.csv")
    a = ap.parse_args()

    files = sorted(sum([glob.glob(x) for x in a.files], []))
    if not files:
        raise FileNotFoundError(f"No files matched: {a.files}")

    print(f"Running scalability benchmark across {len(files)} files...")
    cum_rows = 0
    cum_time = 0.0
    scaling_rows = []

    for idx, f in enumerate(files, 1):
        tracemalloc.start()
        t_start = time.perf_counter()
        
        df = pd.read_parquet(f, columns=COLS)
        flags, per_check, secs = run_checks(df, suite="basic")
        
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        cum_rows += len(df)
        cum_time += secs
        peak_mb = peak_mem / (1024 * 1024)
        throughput = len(df) / secs if secs > 0 else 0
        flagged_count = int(flags.sum())
        flagged_pct = (flagged_count / len(df)) * 100.0

        scaling_rows.append(dict(
            file=os.path.basename(f),
            rows=len(df),
            cumulative_rows=cum_rows,
            seconds=secs,
            cumulative_seconds=cum_time,
            rows_per_second=throughput,
            peak_memory_mb=peak_mb,
            flagged=flagged_count,
            flagged_pct=flagged_pct,
            **per_check
        ))

        print(f"[{idx:02d}/{len(files):02d}] {os.path.basename(f)} | {len(df):,} rows | {secs:.1f}s | {throughput:,.0f} rows/s | {flagged_count:,} flagged ({flagged_pct:.2f}%)")

    os.makedirs(os.path.dirname(a.out_scaling) or ".", exist_ok=True)
    df_scaling = pd.DataFrame(scaling_rows)
    df_scaling.to_csv(a.out_scaling, index=False)
    print(f"\nSaved scaling benchmark to {a.out_scaling}")

    # Generate Real Anomalies Summary across the entire untouched corpus
    check_cols = [c for c in per_check.keys()]
    total_raw_rows = df_scaling["rows"].sum()
    anomaly_summary = []
    for c in check_cols:
        count = int(df_scaling[c].sum())
        pct = (count / total_raw_rows) * 100.0
        anomaly_summary.append(dict(
            check=c,
            total_flagged=count,
            flagged_pct=pct,
            total_evaluated=total_raw_rows
        ))

    # Add total unique flagged rows
    total_flagged_unique = int(df_scaling["flagged"].sum())
    anomaly_summary.append(dict(
        check="ANY_CHECK_COMBINED",
        total_flagged=total_flagged_unique,
        flagged_pct=(total_flagged_unique / total_raw_rows) * 100.0,
        total_evaluated=total_raw_rows
    ))

    df_anomalies = pd.DataFrame(anomaly_summary)
    df_anomalies.to_csv(a.out_anomalies, index=False)
    print(f"Saved real anomalies summary to {a.out_anomalies}")
