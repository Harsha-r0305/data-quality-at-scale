"""Script to unify schema across all 36 NYC Yellow Taxi monthly Parquet files.
Reads each file, standardizes column names and types, and writes to a new output folder: data_unified/nyc_taxi/
Never modifies or deletes existing raw data.
"""
import glob
import os
import time
import pyarrow as pa
import pyarrow.parquet as pq

UNIFIED_SCHEMA = pa.schema([
    ("VendorID", pa.int64()),
    ("tpep_pickup_datetime", pa.timestamp("us")),
    ("tpep_dropoff_datetime", pa.timestamp("us")),
    ("passenger_count", pa.float64()),
    ("trip_distance", pa.float64()),
    ("RatecodeID", pa.float64()),
    ("store_and_fwd_flag", pa.string()),
    ("PULocationID", pa.int64()),
    ("DOLocationID", pa.int64()),
    ("payment_type", pa.int64()),
    ("fare_amount", pa.float64()),
    ("extra", pa.float64()),
    ("mta_tax", pa.float64()),
    ("tip_amount", pa.float64()),
    ("tolls_amount", pa.float64()),
    ("improvement_surcharge", pa.float64()),
    ("total_amount", pa.float64()),
    ("congestion_surcharge", pa.float64()),
    ("airport_fee", pa.float64()),
])


def unify_nyc_taxi_data(input_dir="data", output_dir="data_unified/nyc_taxi"):
    os.makedirs(output_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(input_dir, "yellow_tripdata_*.parquet")))
    print(f"Unifying {len(files)} NYC Taxi monthly Parquet files into '{output_dir}'...")

    total_rows = 0
    start_time = time.time()

    for idx, f in enumerate(files, 1):
        t0 = time.time()
        table = pq.read_table(f)
        
        # 1. Standardize casing (Airport_fee -> airport_fee)
        new_cols = []
        for c in table.column_names:
            if c == "Airport_fee":
                new_cols.append("airport_fee")
            else:
                new_cols.append(c)
        table = table.rename_columns(new_cols)

        # 2. Cast to unified schema types
        standardized_arrays = []
        for field in UNIFIED_SCHEMA:
            name = field.name
            target_type = field.type
            if name in table.column_names:
                arr = table[name]
                if arr.type != target_type:
                    arr = arr.cast(target_type)
                standardized_arrays.append(arr)
            else:
                # Fill missing with null array of appropriate type
                null_arr = pa.nulls(table.num_rows, type=target_type)
                standardized_arrays.append(null_arr)

        unified_table = pa.Table.from_arrays(standardized_arrays, schema=UNIFIED_SCHEMA)
        
        # 3. Write to new output directory
        base_name = os.path.basename(f)
        out_path = os.path.join(output_dir, base_name)
        pq.write_table(unified_table, out_path, compression="snappy")
        
        total_rows += unified_table.num_rows
        print(f"[{idx}/{len(files)}] Unified {base_name}: {unified_table.num_rows:,} rows ({time.time() - t0:.2f}s)")

    elapsed = time.time() - start_time
    print(f"\nSuccessfully unified {total_rows:,} rows across {len(files)} files in {elapsed:.2f}s!")
    print(f"Saved to: {output_dir}")
    return total_rows, output_dir


if __name__ == "__main__":
    unify_nyc_taxi_data()

