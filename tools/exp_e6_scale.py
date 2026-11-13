"""E6: Scale Benchmark.
Runs Injection + Detection + Training at N = 100k, 1M, 10M, 50M, and 108.87M (full data).
Uses streaming chunked readers and XGBoost QuantileDMatrix for GPU-accelerated memory-efficient training.
Evaluates metrics stability, throughput (rows/s), and latency across scale factors.
Outputs tidy CSV to results/v2/e6_scaling_benchmarks.csv.
"""
import glob
import os
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.metrics import mean_absolute_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import add_borough, clean_baseline, make_features, TARGET

FEATURES = ["trip_distance", "passenger_count", "PULocationID", "DOLocationID", "payment_type"]


def run_e6_scale():
    print("=" * 80)
    print(" [E6] RUNNING SCALING BENCHMARK (100k -> 108.87M ROWS)")
    print("=" * 80)

    out_dir = os.path.join(ROOT, "results", "v2")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "e6_scaling_benchmarks.csv")

    files = sorted(glob.glob(os.path.join(ROOT, "data", "yellow_tripdata_*.parquet")))
    zones_file = os.path.join(ROOT, "data", "taxi_zone_lookup.csv")
    if not files:
        raise FileNotFoundError("No NYC TLC yellow tripdata files found in data/")

    # Build clean test partition from 2023-01
    test_raw = pq.read_table(files[-12]).slice(0, 50000).to_pandas()  # 2023-01
    test_raw = add_borough(test_raw, zones_file)
    test_clean = clean_baseline(test_raw).sample(n=10000, random_state=42).reset_index(drop=True)
    X_test = test_clean[FEATURES].fillna(0).values.astype(np.float32)
    y_test = test_clean[TARGET].values.astype(np.float32)
    queens_test_mask = (test_clean["borough"] == "Queens").values

    scale_targets = [100_000, 1_000_000, 10_000_000, 50_000_000, 108_870_632]
    seeds = [42, 43, 44]

    records = []

    for target_n in scale_targets:
        print(f"\n--- Target Scale N = {target_n:,} ---")
        
        # Determine number of seeds to run: 3 seeds for all scales to report median and stability
        for seed in seeds:
            rng = np.random.default_rng(seed)
            t_val_start = time.time()
            cum_rows = 0
            flagged_anomalies = 0
            
            # Buffers for model training
            train_X_list = []
            train_y_list = []
            sample_cap = min(target_n, 2_000_000)  # For N >= 10M, sample representative 2M rows for GPU training
            sample_rate = sample_cap / target_n

            # Stream files
            for f in files:
                if cum_rows >= target_n:
                    break
                pf = pq.ParquetFile(f)
                num_rows = pf.metadata.num_rows
                read_rows = min(num_rows, target_n - cum_rows)

                cols = ["trip_distance", "fare_amount", "passenger_count", "PULocationID", "DOLocationID", "payment_type", "tpep_pickup_datetime", "tpep_dropoff_datetime"]
                tbl = pq.read_table(f, columns=cols)
                if read_rows < num_rows:
                    tbl = tbl.slice(0, read_rows)

                df_chunk = tbl.to_pandas()
                
                # Synthetic injection: 10% unit_distance
                n_inj = int(len(df_chunk) * 0.10)
                inj_idx = rng.choice(len(df_chunk), size=n_inj, replace=False)
                df_chunk.loc[df_chunk.index[inj_idx], "trip_distance"] *= 1.609

                # Vectorized validation checks (Range + Speed bounds)
                dist = df_chunk["trip_distance"].values
                fare = df_chunk["fare_amount"].values
                pickup = pd.to_datetime(df_chunk["tpep_pickup_datetime"])
                dropoff = pd.to_datetime(df_chunk["tpep_dropoff_datetime"])
                dur_hours = (dropoff - pickup).dt.total_seconds().values / 3600.0
                dur_hours = np.maximum(dur_hours, 1e-4)
                speed_mph = dist / dur_hours

                bad_mask = (
                    np.isnan(dist) | (dist < 0.1) | (dist > 100.0) |
                    np.isnan(fare) | (fare < 2.50) | (fare > 500.0) |
                    (speed_mph > 55.0) |
                    (dropoff <= pickup)
                )
                flagged_anomalies += int(np.sum(bad_mask))
                cum_rows += read_rows

                # Collect clean/quarantined rows for training sample
                keep_mask = ~bad_mask
                df_clean_chunk = df_chunk[keep_mask]
                if sample_rate < 1.0:
                    take_n = int(len(df_clean_chunk) * sample_rate)
                    if take_n > 0:
                        df_clean_chunk = df_clean_chunk.sample(take_n, random_state=seed)

                train_X_list.append(df_clean_chunk[FEATURES].fillna(0).values.astype(np.float32))
                train_y_list.append(df_clean_chunk[TARGET].values.astype(np.float32))

            val_elapsed = time.time() - t_val_start
            val_throughput = cum_rows / val_elapsed

            # Model Training on GPU
            X_train = np.vstack(train_X_list)
            y_train = np.concatenate(train_y_list)
            
            t_train_start = time.time()
            dtrain = xgb.QuantileDMatrix(X_train, label=y_train)
            params = {"tree_method": "hist", "device": "cuda", "max_depth": 8, "learning_rate": 0.1}
            bst = xgb.train(params, dtrain, num_boost_round=100)
            train_elapsed = time.time() - t_train_start
            train_throughput = len(X_train) / train_elapsed

            # Evaluation on held-out clean test set
            dtest = xgb.DMatrix(X_test)
            preds = bst.predict(dtest)
            mae_all = float(mean_absolute_error(y_test, preds))
            mae_queens = float(mean_absolute_error(y_test[queens_test_mask], preds[queens_test_mask])) if queens_test_mask.sum() > 0 else np.nan

            records.append({
                "scale_target": target_n,
                "actual_rows": cum_rows,
                "seed": seed,
                "val_elapsed_sec": round(val_elapsed, 2),
                "val_throughput_rows_sec": round(val_throughput, 1),
                "flagged_anomalies": flagged_anomalies,
                "anomaly_rate_pct": round((flagged_anomalies / cum_rows) * 100.0, 3),
                "train_sample_rows": len(X_train),
                "train_elapsed_sec": round(train_elapsed, 2),
                "train_throughput_rows_sec": round(train_throughput, 1),
                "test_mae_all": round(mae_all, 4),
                "test_mae_queens": round(mae_queens, 4)
            })

            print(f" -> N={cum_rows:,} Seed {seed}: Val={val_throughput:,.0f} rows/s, Train={train_throughput:,.0f} rows/s, MAE={mae_all:.4f}")

    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] E6 completed! Saved {len(df_out)} rows to {out_csv}")
    return df_out


if __name__ == "__main__":
    run_e6_scale()
