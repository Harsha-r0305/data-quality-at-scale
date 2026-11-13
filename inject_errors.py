"""Controlled error injection. Every function returns a corrupted COPY with a
column `_inj` (1 = row was touched/created by injection) used as ground truth.

kinds:
  missing        NaN in trip_distance and passenger_count (feature nulls)
  duplicate      exact copies of existing rows appended
  unit_distance  trip_distance miles -> km (x1.609)  (hard to catch with range rules)
  unit_fare      fare_amount dollars -> cents (x100) (label corruption)
  time_swap      pickup and dropoff timestamps swapped
`target_mask` restricts injection to a subgroup (concentrated errors)."""
import numpy as np, pandas as pd

KINDS = ["missing", "duplicate", "unit_distance", "unit_fare", "time_swap"]

def inject(df, kind, rate, seed=0, target_mask=None):
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["_inj"] = 0
    pool = np.flatnonzero(target_mask.values) if target_mask is not None else np.arange(len(out))
    n = min(int(rate * len(out)), len(pool))
    idx = rng.choice(pool, size=n, replace=False)
    if kind == "missing":
        out.loc[out.index[idx], ["trip_distance", "passenger_count"]] = np.nan
    elif kind == "unit_distance":
        out.loc[out.index[idx], "trip_distance"] *= 1.609
    elif kind == "unit_fare":
        out.loc[out.index[idx], "fare_amount"] *= 100
    elif kind == "time_swap":
        pu = out["tpep_pickup_datetime"].to_numpy().copy()
        do = out["tpep_dropoff_datetime"].to_numpy().copy()
        tmp = pu[idx].copy(); pu[idx] = do[idx]; do[idx] = tmp
        out["tpep_pickup_datetime"] = pu
        out["tpep_dropoff_datetime"] = do
    elif kind == "duplicate":
        dup = out.iloc[idx].copy()
        dup["_inj"] = 1
        return pd.concat([out, dup], ignore_index=True)
    else:
        raise ValueError(kind)
    out.loc[out.index[idx], "_inj"] = 1
    return out
