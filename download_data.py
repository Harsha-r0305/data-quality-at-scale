"""Download NYC TLC yellow taxi months + zone lookup into ./data
Usage: python download_data.py --start 2022-01 --end 2022-12
36 months (2021-2023) is roughly 100M rows."""
import argparse, os, requests
import pandas as pd

BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{}.parquet"
ZONES = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"

def fetch(url, dest):
    if os.path.exists(dest):
        return
    print("downloading", url)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-01")
    ap.add_argument("--end", default="2023-03")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fetch(ZONES, f"{a.out}/taxi_zone_lookup.csv")
    for m in pd.period_range(a.start, a.end, freq="M"):
        fetch(BASE.format(m), f"{a.out}/yellow_tripdata_{m}.parquet")
