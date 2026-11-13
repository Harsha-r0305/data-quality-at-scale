# Datasets Directory

Due to size constraints (multi-gigabyte dataset partitions), raw parquet and lookup files are not committed to Git.

### Downloading Yellow Taxi Trip Data (NYC TLC)
To download NYC Yellow Taxi trip records and taxi zone lookup tables, run:
```bash
python download_data.py --start 2023-01 --end 2023-03 --out data
```

### Downloading Amazon Reviews 2023 Data
To download the Amazon Reviews appliances category data and item metadata, run:
```bash
python download_amazon.py --category Appliances --out data
```

### Taxi Zone Lookup
`download_data.py` will automatically fetch `taxi_zone_lookup.csv` directly from NYC TLC CloudFront CDN into this directory.
