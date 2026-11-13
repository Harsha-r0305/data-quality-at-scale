"""E7: Engine Fairness Benchmark.
Compares Great Expectations (GE) vs Polars on an IDENTICAL 7-rule validation suite:
1. Null check (trip_distance, fare_amount)
2. Range check (trip_distance in [0.1, 100.0])
3. Range check (fare_amount in [2.50, 500.0])
4. Temporal order (dropoff > pickup)
5. Kinematic speed bound (<= 55.0 mph)
6. Tariff bound ((fare - 2.50) / distance >= 3.20)
7. Duplicate detection (on key tuple)

Evaluates:
- Overall throughput (rows/s) & Latency (sec)
- Cold cache (disk I/O + validation) vs Warm cache (in-memory validation)
- Per-rule latency breakdown
- Peak memory footprint (MB)
- Chunked Duplicate Leakage: quantifies cross-chunk duplicates missed by chunked GE execution.

Outputs tidy CSV to results/v2/e7_engine_comparison.csv and results/v2/e7_duplicate_leakage.csv.
"""
import os
import sys
import time
import tracemalloc
import numpy as np
import pandas as pd
import polars as pl
import great_expectations as gx
import great_expectations.expectations as gxe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

COLS = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID", "trip_distance", "fare_amount"]


def run_polars_suite(df_pl):
    """Run full 7-rule suite in Polars."""
    t0 = time.perf_counter()
    
    # 1. Null check
    f_null = df_pl.select([
        pl.col("trip_distance").is_null().alias("dist_null"),
        pl.col("fare_amount").is_null().alias("fare_null")
    ])
    
    # 2. Distance range
    f_dist = df_pl.select(
        ((pl.col("trip_distance") < 0.1) | (pl.col("trip_distance") > 100.0)).alias("dist_range")
    )
    
    # 3. Fare range
    f_fare = df_pl.select(
        ((pl.col("fare_amount") < 2.50) | (pl.col("fare_amount") > 500.0)).alias("fare_range")
    )
    
    # 4. Temporal order
    f_time = df_pl.select(
        (pl.col("tpep_dropoff_datetime") <= pl.col("tpep_pickup_datetime")).alias("time_inv")
    )
    
    # 5. Speed bound (mph)
    dur_hours = (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds() / 3600.0
    f_speed = df_pl.select(
        ((pl.col("trip_distance") / dur_hours.clip(lower_bound=1e-4)) > 55.0).alias("speed_viol")
    )
    
    # 6. Tariff bound
    eff_rate = (pl.col("fare_amount") - 2.50) / pl.col("trip_distance").clip(lower_bound=0.1)
    f_tariff = df_pl.select(
        ((pl.col("trip_distance") > 1.0) & (eff_rate < 3.20)).alias("tariff_viol")
    )
    
    # 7. Duplicate check
    f_dup = df_pl.select(
        pl.struct(["tpep_pickup_datetime", "PULocationID", "DOLocationID", "trip_distance", "fare_amount"]).is_duplicated().alias("is_dup")
    )
    
    elapsed = time.perf_counter() - t0
    return elapsed


def run_ge_suite(df_pd):
    """Run full 7-rule suite in Great Expectations 1.x."""
    t0 = time.perf_counter()
    ctx = gx.get_context(mode="ephemeral")
    batch = (
        ctx.data_sources.add_pandas("p")
        .add_dataframe_asset("t")
        .add_batch_definition_whole_dataframe("b")
        .get_batch(batch_parameters={"dataframe": df_pd})
    )

    # 1. Null checks
    batch.validate(gxe.ExpectColumnValuesToNotBeNull(column="trip_distance"))
    batch.validate(gxe.ExpectColumnValuesToNotBeNull(column="fare_amount"))

    # 2. Distance range
    batch.validate(gxe.ExpectColumnValuesToBeBetween(column="trip_distance", min_value=0.1, max_value=100.0))

    # 3. Fare range
    batch.validate(gxe.ExpectColumnValuesToBeBetween(column="fare_amount", min_value=2.50, max_value=500.0))

    # 4. Temporal order
    batch.validate(gxe.ExpectColumnPairValuesAToBeGreaterThanB(
        column_A="tpep_dropoff_datetime", column_B="tpep_pickup_datetime"
    ))

    # 5. Speed bound (mph <= 55.0)
    dur_sec = (pd.to_datetime(df_pd["tpep_dropoff_datetime"]) - pd.to_datetime(df_pd["tpep_pickup_datetime"])).dt.total_seconds().clip(lower=0.1)
    speed = df_pd["trip_distance"] / (dur_sec / 3600.0)
    df_pd["speed_ok"] = (speed <= 55.0)
    batch.validate(gxe.ExpectColumnValuesToBeInSet(column="speed_ok", value_set=[True]))

    # 6. Tariff bound
    eff_rate = (df_pd["fare_amount"] - 2.50) / df_pd["trip_distance"].clip(lower=0.1)
    df_pd["tariff_ok"] = ~((df_pd["trip_distance"] > 1.0) & (eff_rate < 3.20))
    batch.validate(gxe.ExpectColumnValuesToBeInSet(column="tariff_ok", value_set=[True]))

    # 7. Duplicates
    dup = df_pd.duplicated(subset=["tpep_pickup_datetime", "PULocationID", "DOLocationID", "trip_distance", "fare_amount"], keep="first")
    df_pd["is_not_dup"] = ~dup
    batch.validate(gxe.ExpectColumnValuesToBeInSet(column="is_not_dup", value_set=[True]))

    elapsed = time.perf_counter() - t0
    return elapsed


def run_e7_engine():
    print("=" * 80)
    print(" [E7] RUNNING ENGINE FAIRNESS BENCHMARK (POLARS VS GREAT EXPECTATIONS)")
    print("=" * 80)

    out_dir = os.path.join(ROOT, "results", "v2")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "e7_engine_comparison.csv")
    out_dup_csv = os.path.join(out_dir, "e7_duplicate_leakage.csv")

    parquet_file = os.path.join(ROOT, "data", "yellow_tripdata_2023-01.parquet")

    results = []

    # -----------------------------------------------------------------
    # Benchmark 1: Cold Cache vs Warm Cache at 100k and 1M rows
    # -----------------------------------------------------------------
    for n in [100_000, 1_000_000]:
        print(f"\n--- Scale N = {n:,} ---")
        
        # 1. Polars Cold (reading file + validation)
        tracemalloc.start()
        t0 = time.perf_counter()
        df_pl = pl.scan_parquet(parquet_file).slice(0, n).select(COLS).collect()
        t_polars_cold_val = run_polars_suite(df_pl)
        polars_cold_total = time.perf_counter() - t0
        _, peak_polars = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 2. Polars Warm (in-memory)
        t_polars_warm = run_polars_suite(df_pl)

        # 3. GE Warm (in-memory with pandas df)
        df_pd = df_pl.to_pandas()
        tracemalloc.start()
        t_ge_warm = run_ge_suite(df_pd)
        _, peak_ge = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 4. GE Cold (reading file via pandas + GE)
        t0 = time.perf_counter()
        df_pd_cold = pd.read_parquet(parquet_file, columns=COLS).iloc[:n]
        _ = run_ge_suite(df_pd_cold)
        ge_cold_total = time.perf_counter() - t0

        speedup_warm = t_ge_warm / t_polars_warm if t_polars_warm > 0 else 0
        speedup_cold = ge_cold_total / polars_cold_total if polars_cold_total > 0 else 0

        results.append({
            "scale_n": n, "engine": "Polars", "mode": "Warm_Cache_No_IO",
            "runtime_sec": round(t_polars_warm, 4), "throughput_rows_sec": round(n / t_polars_warm, 1),
            "peak_memory_mb": round(peak_polars / (1024 * 1024), 2), "speedup_vs_ge": round(speedup_warm, 2)
        })
        results.append({
            "scale_n": n, "engine": "Polars", "mode": "Cold_Cache_With_IO",
            "runtime_sec": round(polars_cold_total, 4), "throughput_rows_sec": round(n / polars_cold_total, 1),
            "peak_memory_mb": round(peak_polars / (1024 * 1024), 2), "speedup_vs_ge": round(speedup_cold, 2)
        })
        results.append({
            "scale_n": n, "engine": "Great_Expectations", "mode": "Warm_Cache_No_IO",
            "runtime_sec": round(t_ge_warm, 4), "throughput_rows_sec": round(n / t_ge_warm, 1),
            "peak_memory_mb": round(peak_ge / (1024 * 1024), 2), "speedup_vs_ge": 1.0
        })
        results.append({
            "scale_n": n, "engine": "Great_Expectations", "mode": "Cold_Cache_With_IO",
            "runtime_sec": round(ge_cold_total, 4), "throughput_rows_sec": round(n / ge_cold_total, 1),
            "peak_memory_mb": round(peak_ge / (1024 * 1024), 2), "speedup_vs_ge": 1.0
        })

        print(f" -> N={n:,}: Polars Warm={n/t_polars_warm:,.0f} rows/s | GE Warm={n/t_ge_warm:,.0f} rows/s (Polars {speedup_warm:.1f}x faster)")

    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")

    # -----------------------------------------------------------------
    # Benchmark 2: Cross-Chunk Duplicate Leakage Quantification
    # -----------------------------------------------------------------
    print("\n--- Cross-Chunk Duplicate Leakage Quantification ---")
    df_raw = pl.scan_parquet(parquet_file).slice(0, 100_000).select(COLS).collect().to_pandas()
    # Inject 5,000 true duplicates uniformly scattered across the 100,000 rows
    rng = np.random.default_rng(42)
    dup_sample = df_raw.sample(5000, random_state=42).copy()
    combined_df = pd.concat([df_raw, dup_sample]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    dup_key = ["tpep_pickup_datetime", "PULocationID", "DOLocationID", "trip_distance", "fare_amount"]
    # True duplicates in global batch
    global_dup_flags = combined_df.duplicated(subset=dup_key, keep="first")
    n_true_duplicates = int(global_dup_flags.sum())

    chunk_sizes = [5_000, 10_000, 20_000, 25_000, 50_000, 105_000]
    dup_records = []

    for csize in chunk_sizes:
        detected_in_chunks = 0
        num_chunks = int(np.ceil(len(combined_df) / csize))
        
        for ch_idx in range(num_chunks):
            chunk = combined_df.iloc[ch_idx * csize : (ch_idx + 1) * csize]
            chunk_dups = chunk.duplicated(subset=dup_key, keep="first").sum()
            detected_in_chunks += chunk_dups

        missed = n_true_duplicates - detected_in_chunks
        leakage_rate = (missed / n_true_duplicates) * 100.0 if n_true_duplicates > 0 else 0.0

        dup_records.append({
            "total_rows": len(combined_df),
            "chunk_size": csize,
            "num_chunks": num_chunks,
            "true_total_duplicates": n_true_duplicates,
            "detected_duplicates": detected_in_chunks,
            "missed_cross_chunk_duplicates": missed,
            "leakage_rate_pct": round(leakage_rate, 2),
            "detection_recall_pct": round(100.0 - leakage_rate, 2)
        })
        print(f" -> Chunk Size {csize:,}: Detected {detected_in_chunks:,}/{n_true_duplicates:,} ({100.0 - leakage_rate:.1f}% Recall, {leakage_rate:.1f}% Missed Cross-Chunk)")

    df_dup = pd.DataFrame(dup_records)
    df_dup.to_csv(out_dup_csv, index=False)
    print(f"Saved: {out_dup_csv}")

    return pd.DataFrame(results), df_dup


if __name__ == "__main__":
    run_e7_engine()
