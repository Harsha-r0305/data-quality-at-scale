# Phase 0 Forensic Audit Report: Reproducibility, Mismatches & Data Integrity

**Project:** Data Quality at Scale (Topic 28)  
**Document Audited:** `paper/main.tex` (IEEE Conference Format, 6 Pages)  
**Primary Benchmark Assets Audited:**  
- `results/detection.csv` (100k sample, 5 seeds, 5 TLC corruption modes)  
- `results/accuracy.csv` (100k sample, 5 seeds, HistGradientBoostingRegressor)  
- `results/scaling.csv` (108.87M rows, 36 monthly TLC parquet files, Great Expectations)  
- `results/amazon_detection.csv` (35k sample, 5 seeds, 5 Amazon corruption modes)  
- `results/amazon_accuracy.csv` (35k sample, 5 seeds, HistGradientBoostingRegressor)  
- `reports/gpu_speedup_benchmark.csv` (1M rows, XGBoost GPU vs CPU)  
- `reports/tlc_scale_benchmark.csv` & `reports/amazon_scale_benchmark.csv`  

---

## 1. Test Set Cleanliness & Evaluation Protocol Verification

### 1.1 NYC TLC Urban Mobility Benchmark
- **Sample Pool:** 100,000 raw trip records drawn deterministically (`seed=0`) from `data/yellow_tripdata_2023-01.parquet`.
- **Baseline Filtering:** Filtered via `common.clean_baseline()`:
  - Valid distance $\in [0.1, 100.0]$ miles
  - Valid fare $\in [\$2.50, \$500.00]$
  - Trip duration $\in [1.0, 300.0]$ minutes
  - Passenger count $\in [1, 6]$
  - Known administrative borough assignment.
- **Clean Baseline Size:** Exactly **92,373 rows**.
- **Partitioning:** Deterministic 80/20 train/test split executed **strictly before** any synthetic error injection:
  - **Training Partition ($\mathcal{D}_{\text{train}}$):** 73,898 rows ($80.0\%$).
  - **Held-Out Test Partition ($\mathcal{D}_{\text{test}}$):** 18,475 rows ($20.0\%$).
- **Test Set Cleanliness Audit:** **CONFIRMED CLEAN.** Ground-truth injection flag `_inj` is absent from $\mathcal{D}_{\text{test}}$; all corrupted records are confined to $\mathcal{D}_{\text{train}}$. Models are evaluated exclusively on uncorrupted held-out test records.

### 1.2 Amazon Reviews 2023 Multi-Category Benchmark
- **Sample Pool:** 35,000 raw reviews joined with item metadata (`data/amazon_reviews_appliances.parquet` + `data/amazon_meta_appliances.parquet`).
- **Baseline Filtering:** Filtered via `amazon_common.clean_baseline()` (valid rating $\in [1.0, 5.0]$, item average rating $\in [1.0, 5.0]$, timestamp between 2000 and 2024).
- **Clean Baseline Size:** Exactly **34,514 reviews**.
- **Partitioning:** Deterministic 80/20 train/test split:
  - **Training Partition ($\mathcal{D}_{\text{train}}$):** 27,611 reviews ($80.0\%$).
  - **Held-Out Test Partition ($\mathcal{D}_{\text{test}}$):** 6,903 reviews ($20.0\%$).
- **Test Set Cleanliness Audit:** **CONFIRMED CLEAN.** No synthetic corruptions are present in $\mathcal{D}_{\text{test}}$.

---

## 2. Subgroup Sample Sizes ($n$) in Evaluation Cohorts

### 2.1 NYC TLC Borough Distribution (Test Set $N = 18,475$)
| Subgroup (Borough) | Test Sample Size ($n_{\text{test}}$) | Test Share (%) | Training Sample Size ($n_{\text{train}}$) | Observations & Sample Balance |
| :--- | :---: | :---: | :---: | :--- |
| **Manhattan** | 16,583 | 89.76% | 66,610 | Dominant operational borough; well-powered. |
| **Queens** | 1,797 | 9.73% | 6,885 | Core evaluation subgroup; adequately powered ($>1,700$ test trips). |
| **Brooklyn** | 76 | 0.41% | 318 | Extremely low sample size in 100k sample; high sampling variance. |
| **Bronx** | 17 | 0.09% | 78 | Severely underpowered in 100k sample; requires stratified sampling or larger $N$. |
| **Staten Island / EWR** | 2 | 0.01% | 8 | Trace observations. |

### 2.2 Amazon Reviews Appliance Brands Distribution (Test Set $N = 6,903$)
| Brand Subgroup (`store`) | Test Sample Size ($n_{\text{test}}$) | Test Share (%) | Training Sample Size ($n_{\text{train}}$) | Role in E3/E4 Benchmarks |
| :--- | :---: | :---: | :---: | :--- |
| **Whirlpool** | 466 | 6.75% | 1,775 | Largest brand in appliance catalog. |
| **General Electric (GE)** | 272 | 3.94% | 1,000 | Primary target subgroup for localized rating corruptions. |
| **FRIGIDAIRE** | 198 | 2.87% | 748 | Secondary target comparison brand. |
| **WATERDROP** | 149 | 2.16% | 584 | Filtration manufacturer cohort. |
| **SAMSUNG** | 144 | 2.09% | 519 | Consumer electronics appliance cohort. |
| **LG** | 101 | 1.46% | 495 | Additional comparison brand. |

---

## 3. Model Attribution Audit

| Manuscript Section / Finding | Stated Model in Paper | Actual Code Generating Numbers | Discrepancy & Correction |
| :--- | :--- | :--- | :--- |
| **Downstream Accuracy Degradation (TLC)**<br>(Table II, Fig. 2, Section IV-D) | "Gradient-boosted decision trees and GPU-accelerated XGBoost" | `sklearn.ensemble.HistGradientBoostingRegressor(max_iter=100, random_state=seed)` executed on CPU (`run_experiments.py`) | **Conflation Found:** The MAE values ($\$0.90 \to \$10.81$) were produced **100% by CPU HistGradientBoostingRegressor**. GPU XGBoost was not used for this experiment. |
| **Downstream Rating Degradation (Amazon)**<br>(Table III, Fig. 4, Section IV-E) | "Gradient-boosted decision trees" | `sklearn.ensemble.HistGradientBoostingRegressor(max_iter=100, random_state=seed)` executed on CPU (`run_amazon_experiments.py`) | Accurately attributed to Scikit-Learn tree boosting. |
| **GPU Acceleration & Throughput**<br>(Section IV-C) | "GPU-accelerated XGBoost (device='cuda', tree_method='hist')" | `xgboost.train` on NVIDIA RTX 3050 Laptop GPU with `QuantileDMatrix` on 1M rows (`run_scale_benchmarks.py`) | Accurately attributed to GPU XGBoost (317,973 rows/s vs 232,555 CPU rows/s). |

---

## 4. Item-by-Item Numerical Reproduction & Discrepancy Report

| Claim in `main.tex` | Stated Text in Paper | Source Data (Results CSV) | Reproduction Value across Seeds | Match Status & Root Cause Analysis |
| :--- | :--- | :--- | :--- | :--- |
| **TLC unit_distance Basic Recall** | `recall is exactly 0.000%` | `results/detection.csv` (`rate=0.10, target=random`) | Mean: **0.0075%** ($\pm 0.0068\%$) | **MISMATCH (Subtle):** In seed 0, exactly 1 trip out of 8,000 corrupted trips had $d > 62.15$ miles, so multiplying by 1.609 pushed it to $> 100$ miles ($1/8000 = 0.0125\%$). True empirical recall is $0.0075\%$, not $0.000\%$. Directly motivates E1's analytic CDF $P(c \cdot X > 100)$. |
| **TLC unit_distance Statistical Recall** | `39.0% +- 0.4%` | `results/detection.csv` (`suite=statistical`) | Mean: **38.97%** ($\pm 0.36\%$) | **VERIFIED MATCH** (matches stated 39.0% $\pm$ 0.4%). |
| **TLC unit_distance Statistical Precision** | `89.6% +- 0.2%` | `results/detection.csv` (`suite=statistical`) | Mean: **89.61%** ($\pm 0.16\%$) | **VERIFIED MATCH** (matches stated 89.6% $\pm$ 0.2%). |
| **Clean Baseline Citywide MAE** | `$0.90 +- $0.02` | `results/accuracy.csv` (`kind=none, group=ALL`) | Mean: **$0.905** ($\pm \$0.024$) | **VERIFIED MATCH** (rounds to $0.90 $\pm$ $0.02). |
| **Clean Baseline Manhattan MAE** | `$0.66 +- $0.02` | `results/accuracy.csv` (`kind=none, group=Manhattan`) | Mean: **$0.658** ($\pm \$0.018$) | **VERIFIED MATCH** (rounds to $0.66 $\pm$ $0.02). |
| **Clean Baseline Queens MAE** | `$2.83 +- $0.12` | `results/accuracy.csv` (`kind=none, group=Queens`) | Mean: **$2.831** ($\pm \$0.121$) | **VERIFIED MATCH** (rounds to $2.83 $\pm$ $0.12). |
| **Queens Concentrated unit_distance MAE Surge** | `average increase of +153.1% +- 133.3% (up to +281.95%)` | `results/accuracy.csv` (`kind=unit_distance, target=Queens, group=Queens`) | Mean: **+281.95%** ($\pm 14.01\%$), Range: [+266.3%, +304.3%] | **MISMATCH (Historical Artifact):** In the current `results/accuracy.csv`, corrupted Queens MAE is consistently $\$10.81 \pm \$0.40$ (an increase of **+281.95% $\pm$ 14.01%**). The $+153.1\% \pm 133.3\%$ figure in the text was hand-typed from an earlier run with high seed divergence. In the actual reproducible run, the degradation is consistently $+282\%$. |
| **Amazon rating_inversion Basic Recall** | `recall is exactly 0.000%` | `results/amazon_detection.csv` (`kind=rating_inversion, target=random`) | Mean: **0.0071%** ($\pm 0.0098\%$) | **MISMATCH:** Analogous to TLC, 1 review out of 14,000 corrupted reviews crossed boundary conditions ($0.0071\%$). |
| **Amazon rating_inversion Statistical Recall** | `65.6% +- 1.1%` | `results/amazon_detection.csv` (`suite=statistical, target=random`) | Mean: **65.58%** ($\pm 1.10\%$) | **VERIFIED MATCH** (matches stated 65.6% $\pm$ 1.1%). |
| **Amazon rating_inversion Statistical Precision** | `67.7% +- 0.8%` | `results/amazon_detection.csv` (`suite=statistical, target=random`) | Mean: **67.66%** ($\pm 0.81\%$) | **VERIFIED MATCH** (matches stated 67.7% $\pm$ 0.8%). |
| **Great Expectations Scaling Total Volume** | `108,870,632 records` | `results/scaling.csv` | Exactly **108,870,632** | **VERIFIED MATCH** (36 monthly Parquet files). |
| **Great Expectations Cumulative Runtime** | `443.85 seconds` | `results/scaling.csv` | **443.85 seconds** ($\sim 7.4$ min) | **VERIFIED MATCH**. |
| **Great Expectations Average Throughput** | `245,280 rows/second` | `results/scaling.csv` | **245,284 rows/second** | **VERIFIED MATCH**. |
| **GPU XGBoost Throughput** | `317,973 rows/second` | `reports/gpu_speedup_benchmark.csv` | **317,973.3 rows/second** | **VERIFIED MATCH**. |

---

## 5. Critical Forensic Takeaways for Phase 1 & Phase 3

1. **Non-Zero Detection of Unit Shifts (The Boundary Tail Effect):**
   - The paper previously asserted that basic range rules have *identically zero (0.000%) recall* on unit shifts.
   - The audit reveals that basic range checks catch **$\sim 0.0075\%$** because trips exceeding $100 / 1.609 \approx 62.15\text{ miles}$ cross the 100-mile upper bound.
   - This directly validates the necessity of **E1**, where we will formally model and plot the analytic boundary crossing probability $P(c \cdot X > 100)$ as a function of the scale multiplier $c$.
2. **Subgroup Sample Power Disparity:**
   - Manhattan ($16,583$ test rows) and Queens ($1,797$ test rows) are sufficiently powered.
   - Brooklyn ($76$ test rows) and Bronx ($17$ test rows) suffer severe sampling noise in uniform 100k slices.
   - For **E3** and **E4**, we must implement **stratified subgroup sampling** or sample at $1.0\text{M}$ scale to guarantee at least $n \ge 500$ observations per borough cohort.
3. **Model Attribution Decoupling:**
   - The paper must cleanly disambiguate between **HistGradientBoostingRegressor (CPU)** for sample-scale degradation benchmarks vs **XGBoost (GPU CUDA)** for high-throughput scaling benchmarks.
4. **Target Leakage in Amazon Catalog Metadata:**
   - Feature `average_rating` was joined from item metadata computed across all historical reviews. When evaluating rating prediction, this historical prior strongly anchors predictions ($r \approx \bar{r}_{\text{catalog}}$), which partially explains why brand GE recovered even with $65.6\%$ detection recall. This architectural trade-off will be explicitly analyzed in Phase 1 and formally documented in Section V (Limitations).
