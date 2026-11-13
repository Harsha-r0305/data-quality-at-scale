import numpy as np, pandas as pd

COLS = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count",
        "trip_distance", "PULocationID", "DOLocationID", "payment_type", "fare_amount"]
FEATURES = ["trip_distance", "passenger_count", "PULocationID", "DOLocationID",
            "payment_type", "hour", "dow", "duration_min"]
TARGET = "fare_amount"

def load_files(paths, per_file=None, seed=0):
    parts = []
    for p in paths:
        d = pd.read_parquet(p, columns=COLS)
        if per_file and len(d) > per_file:
            d = d.sample(per_file, random_state=seed)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)

def add_borough(df, zones_csv):
    z = pd.read_csv(zones_csv)[["LocationID", "Borough"]].rename(
        columns={"LocationID": "PULocationID", "Borough": "borough"})
    return df.merge(z, on="PULocationID", how="left")

def clean_baseline(df):
    """Keep only plausible rows so the baseline is genuinely clean."""
    dur = (df.tpep_dropoff_datetime - df.tpep_pickup_datetime).dt.total_seconds() / 60
    m = (df.passenger_count.between(1, 6) & df.trip_distance.between(0.1, 100)
         & df.fare_amount.between(2.5, 500) & dur.between(1, 300)
         & ~df.borough.isin(["Unknown", "N/A"]) & df.borough.notna())
    return df[m].reset_index(drop=True)

def make_features(df):
    X = pd.DataFrame(index=df.index)
    X["trip_distance"] = df.trip_distance
    X["passenger_count"] = df.passenger_count
    X["PULocationID"] = df.PULocationID
    X["DOLocationID"] = df.DOLocationID
    X["payment_type"] = df.payment_type
    X["hour"] = df.tpep_pickup_datetime.dt.hour
    X["dow"] = df.tpep_pickup_datetime.dt.dayofweek
    X["duration_min"] = (df.tpep_dropoff_datetime - df.tpep_pickup_datetime).dt.total_seconds() / 60
    return X[FEATURES]
