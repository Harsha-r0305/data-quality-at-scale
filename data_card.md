# Multi-Dataset Data Quality Benchmark: Dataset Cards

This repository evaluates Data Quality at Scale across two complementary large-scale domains:
1. **Urban Transportation**: NYC TLC Yellow Taxi Trip Records (continuous geospatial tabular stream)
2. **E-Commerce & Retail**: Amazon Reviews 2023 (unstructured customer review text, ratings, and product metadata)

---

# Part I: NYC TLC Yellow Taxi Trip Records

## 1. Dataset Summary
- **Dataset Name**: NYC TLC Yellow Taxi Trip Records
- **Data Provider**: New York City Taxi and Limousine Commission (TLC)
- **Primary Source Portal**: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- **Direct Parquet Endpoints**: `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_YYYY-MM.parquet`
- **Zone Lookup Reference**: `https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv`
- **Access Date**: October 29, 2026
- **Format**: Apache Parquet (Snappy compression, columnar storage)

---

## 2. Licensing, Terms of Use & Privacy Considerations
- **License**: NYC Open Data Terms of Use (Public Domain / Public Government Record).
- **Terms of Use**: Data is freely accessible to the public for informational and research purposes. NYC TLC makes no warranties regarding fitness or accuracy.
- **Privacy & Responsible Use**:
  - Raw records do **not** contain Personally Identifiable Information (PII) such as passenger names, medallion numbers, or driver license numbers.
  - Granular GPS coordinates were deprecated by TLC in 2016 in favor of polygon Taxi Zones (`PULocationID`, `DOLocationID`) to mitigate re-identification risks and privacy breaches.
  - Per project ethical guidelines, no attempt is made to link external datasets, de-anonymize individuals, or infer passenger identities.

---

## 3. Dataset Scope & Row Counts
- **Temporal Coverage**: January 2021 through December 2023 (36 calendar months).
- **Target Scale**: Exactly 108,870,632 raw records across 36 Parquet files:
  - 2023 Annual Volume: 38,310,226 records.
  - 2022 Annual Volume: 39,656,098 records.
  - 2021 Annual Volume: 30,904,308 records.
  - Total Volume: 108,870,632 records.
- **Experimental Evaluation Slice**: Sampled from clean 2023 data ($N = 100,000$ to $1,000,000$ rows) with an $80/20$ train/test partition.
- **Scaling Benchmark**: Incremental cumulative evaluation from $1,000,000$ to $108,870,632$ records across raw monthly files.

---

## 4. Schema & Selected Attributes
The downstream modeling and validation pipelines select a parsimonious 8-column subset:

| Attribute | Data Type | Description | Role |
| :--- | :--- | :--- | :--- |
| `tpep_pickup_datetime` | `timestamp[us]` | Meter engagement timestamp | Feature / Temporal Check |
| `tpep_dropoff_datetime` | `timestamp[us]` | Meter disengagement timestamp | Feature / Temporal Check |
| `passenger_count` | `float64` / `int64` | Driver-entered passenger count | Feature / Range Check |
| `trip_distance` | `float64` | Taximeter distance in statute miles | Feature / Range Check |
| `PULocationID` | `int64` | TLC Taxi Zone where meter engaged | Feature / Subgroup Map |
| `DOLocationID` | `int64` | TLC Taxi Zone where meter disengaged | Feature |
| `payment_type` | `int64` | Payment method code (1=Card, 2=Cash, etc.)| Feature / Fallback Subgroup |
| `fare_amount` | `float64` | Base metered fare in USD | Prediction Target |

---

## 5. Known Data Quirks & Natural Anomalies
The raw NYC TLC dataset contains real-world systemic anomalies prior to any synthetic error injection:
1. **Negative and Zero Fares**: Refunds, meter test runs, and administrative adjustments produce negative fares (e.g., $-\$50$) and zero-dollar records.
2. **Extreme Distance Outliers**: Occasional transmission errors record trips exceeding thousands of miles or recording 0.00 miles with substantial fare charges.
3. **Unrecorded Passengers**: Trips dispatched via e-hail or credit terminals occasionally record 0 passengers or `NaN` passenger counts.
4. **Temporal Inversions**: Minor sensor/clock synchronization glitches create records where dropoff occurs before pickup.
5. **Unknown Zones**: `PULocationID` values mapping to zones 264 and 265 designate "Unknown" or "NV" (Non-NYC/Out of Jurisdiction).

---

## 6. Clean Baseline Definition
To ensure synthetic error injection has unambiguous ground truth (`_inj`), the raw data is passed through a deterministic baseline cleaning filter (`clean_baseline` in `common.py`):
- `passenger_count` $\in [1, 6]$
- `trip_distance` $\in [0.1, 100.0]$ statute miles
- `fare_amount` $\in [\$2.50, \$500.00]$
- `duration_minutes` $\in [1.0, 300.0]$ minutes
- `borough` $\notin \{\text{"Unknown"}, \text{"N/A"}\}$ and non-null.

All experimental evaluation splits (train vs. held-out test) are partitioned **strictly after** baseline cleaning and **strictly before** error injection.

---

# Part II: Amazon Reviews 2023 (Appliances & Metadata)

## 1. Dataset Summary
- **Dataset Name**: Amazon Reviews 2023 (Appliances Category)
- **Data Provider**: McAuley Lab, University of California San Diego (UCSD)
- **Research Citation**: Hou et al., *"Bridging Language and Items for Retrieval and Recommendation"*, arXiv:2405.10655 (2024).
- **Project Portal**: [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)
- **Hugging Face Hub**: [`McAuley-Lab/Amazon-Reviews-2023`](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
- **Subsets Utilized**:
  - `raw_review_Appliances`: Customer reviews, ratings, timestamps, and helpful votes.
  - `raw_meta_Appliances`: Item catalog metadata, brand/store identifiers, established average ratings, and category listings.
- **Access Date**: November 2026
- **Format**: Hugging Face Datasets / Apache Parquet

---

## 2. Licensing, Terms of Use & Privacy Considerations
- **License**: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) / UCSD Academic Research Agreement.
- **Terms of Use**: Data is released strictly for non-commercial academic research and benchmarking in information retrieval, NLP, and recommender systems.
- **Privacy & Responsible Use**:
  - Reviewer identifiers (`user_id`) are cryptographically hashed pseudo-anonymous tokens (e.g., `AGKHLEW2SOWHNMFQ...`). No direct customer names, street addresses, or billing details are included.
  - Item parent identifiers (`parent_asin`) link reviews to public catalog listings on Amazon.
  - The dataset complies with public fair use and responsible data governance principles for algorithmic fairness.

---

## 3. Dataset Scope & Row Counts
- **Appliances Review Volume**: Exactly 2,128,605 customer reviews in the `Appliances` category.
- **Appliances Item Metadata Volume**: 94,327 unique appliance catalog items.
- **Experimental Evaluation Slice**: Sampled from clean reviews ($N = 35,000$ to $200,000$ rows) with an $80/20$ train/test partition.
- **Subgroup Diversity**: Over 1,500 distinct appliance brands/stores, led by major manufacturers:
  - Whirlpool: 12,809 reviews in 200k slice
  - General Electric (GE): 7,452 reviews in 200k slice
  - Frigidaire: 5,555 reviews in 200k slice
  - Waterdrop: 4,129 reviews in 200k slice
  - Samsung: 3,815 reviews in 200k slice
  - LG: 3,421 reviews in 200k slice

---

## 4. Schema & Selected Attributes
The pipeline ingests and joins the following schema:

| Attribute | Data Type | Description | Role |
| :--- | :--- | :--- | :--- |
| `rating` | `float64` | Star rating assigned by reviewer ($[1.0, 5.0]$) | Prediction Target |
| `title` | `string` | Review headline / summary text | Feature / Sentiment Check |
| `text` | `string` | Full textual review body | Feature / Sentiment Check |
| `helpful_vote` | `int64` / `float64` | Number of helpful upvotes from other users | Feature / Range Check |
| `verified_purchase` | `bool` | Whether the review was from a verified buyer | Feature |
| `timestamp` | `int64` | Epoch timestamp in milliseconds | Feature / Temporal Range Check |
| `store` | `string` | Manufacturer / brand (e.g., Whirlpool, GE) | Subgroup Identifier |
| `average_rating` | `float64` | Catalog historical average rating ($[1.0, 5.0]$) | Feature / Bivariate Consistency |
| `rating_number` | `int64` | Total historical rating count for product | Feature / Reliability Weight |
| `parent_asin` | `string` | Amazon Standard Identification Number | Relational Join Key |

---

## 5. Known Data Quirks & Natural Anomalies
1. **Rating Inversion & Scale Confusion**: Reviewers occasionally reverse scales (e.g. giving 1 star while writing *"Best refrigerator filter ever! Excellent product"*), or third-party syndications misinterpret 10-point scales.
2. **Severe Rating Skew**: Real-world e-commerce reviews exhibit strong positive skew (over 72% are 5.0 stars, mean rating $\approx 4.34$), making uncorrupted baselines naturally clustered near 5.0.
3. **Helpful Vote Outliers**: Viral reviews occasionally accumulate thousands of helpful votes while the 99th percentile is $\le 2$ votes.
4. **Null & Short Text**: Boilerplate or one-word reviews (e.g., *"ok"*, *"good"*) lack sufficient context for semantic analysis.

---

## 6. Clean Baseline Definition
To establish unambiguous ground truth (`_inj`), the Amazon Reviews data is filtered via `clean_baseline` in `amazon_common.py`:
- `rating` $\in [1.0, 5.0]$
- `average_rating` $\in [1.0, 5.0]$
- `helpful_vote` $\ge 0$
- `text_len` $\in [5, 10000]$ characters
- `timestamp` $\in [946684800000, 1735689600000]$ (January 2000 to December 2024)
- `store` is not null and not unknown (`store` $\notin \{\text{"Unknown"}, \text{"None"}, \text{""}\}$).

All evaluation splits are partitioned strictly before synthetic corruption injection, guaranteeing valid ground truth.
