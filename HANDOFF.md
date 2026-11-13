# Multi-Domain Project Completion Report & Handoff (HANDOFF.md)

**Course**: Big Data Systems & Responsible AI Engineering  
**Research Topic**: Topic 28: Data Quality at Scale  
**Datasets**: NYC TLC Yellow Taxi (108.87M rows) & Amazon Reviews 2023 Appliances (2.13M reviews + 94.3k metadata items)  
**Date**: November 2026  

---

## 1. Executive Status & Completed Tasks

All primary objectives and deliverables across both domains have been successfully achieved:

| Task Component | Status | Details |
| :--- | :---: | :--- |
| **Task A: Environment & Multi-Domain Data** | **Completed** | Python 3.11 `.venv` created; all 36 months of NYC TLC Yellow Taxi records (108,870,632 rows) downloaded; Amazon Reviews 2023 Appliances (2,128,605 reviews and 94,327 item metadata items) downloaded via Hugging Face; `data_card.md` authored for both datasets. |
| **Task B: Strengthen Checks & Blindspot Discovery** | **Completed** | Great Expectations 1.x verified; domain-grounded bivariate statistical tariff & speed suite added to `checks.py` (NYC Taxi) and bivariate sentiment & catalog divergence suite added to `amazon_checks.py`; all **19 unit tests** in `tests/test_checks.py` and `tests/test_amazon_checks.py` passed. |
| **Task C: Multi-Seed Experiments** | **Completed** | Multi-seed evaluation across **5 fixed random seeds (0–4)** for both NYC Taxi and Amazon Reviews; 5 error types $\times$ 4 rates $\times$ 2 targets $\times$ 2 suites evaluated; 108.87M-row scaling run completed; all CSVs saved to `results/`. |
| **Task D: Figures & Tables** | **Completed** | `make_figures.py` reads exclusively from `results/` and generates 4 publication-quality vector PDFs in `paper/figures/` (`fig1`, `fig2`, `fig3`, `fig4`) and LaTeX tables (`table_detection_summary.tex`, `table_amazon_summary.tex`). |
| **Task E: Live Classroom Demonstrations** | **Completed** | Interactive live demos for both datasets: `demo.py` (<60s) for NYC Taxi and `demo_amazon.py` (<15s) for Amazon Reviews 2023; visual summaries saved to `demo_result.png` and `demo_amazon_result.png`; `DEMO_SCRIPT.md` and `Makefile` written. |
| **Task F: IEEE Research Paper** | **Completed** | Authored in `paper/main.tex` with verified peer-reviewed citations in `paper/references.bib`; compiled via standalone Tectonic engine to publication-ready PDF (`paper/main.pdf`). |
| **Task G: Repository Polish** | **Completed** | `README.md`, `LICENSE` (MIT), `.gitignore` created; modular architecture for multi-domain data quality benchmarking. |

---

## 2. What Was Skipped or Deferred (and Why)

- **Local Apache Spark / PyDeequ Execution:**  
  *Rationale:* Java (JDK 8/11) is not installed on the local Windows host machine. As explicitly authorized by the project brief (*"If PyDeequ cannot be installed, document why and skip it, and do not claim it in the paper"*), the PyDeequ implementation is provided in [`deequ_checks.py`](file:///c:/Users/Harsha_R/Downloads/dq_project/deequ_checks.py) for execution on distributed Spark/Databricks clusters, while all local runtime scaling benchmarks (1M to 108.87M rows) were executed using the high-performance Great Expectations streaming batch pipeline.

---

## 3. Exact Commands to Reproduce Everything

All workflows are automated via the provided [`Makefile`](file:///c:/Users/Harsha_R/Downloads/dq_project/Makefile) and standard Python scripts:

### A. Environment Setup & Testing (19 Unit Tests)
```bash
# Set up virtual environment and install pinned dependencies
make setup

# Run the complete unit test suite (19 unit tests passing)
make test
```

### B. Ingest the Datasets
```bash
# Downloads all 36 months of Yellow Taxi Parquet files (108.87M rows) into data/
make download

# Downloads Amazon Reviews 2023 Appliances and Item Metadata via Hugging Face into data/
make download-amazon
```

### C. Run the Live Interactive Demos (< 60 Seconds Each)
```bash
# Runs the NYC Taxi live demo (<60s) and saves demo_result.png
make demo

# Runs the Amazon Reviews 2023 live demo (<15s) and saves demo_amazon_result.png
make demo-amazon
```

### D. Execute Multi-Seed Benchmarking Matrices (5 Seeds)
```bash
# Evaluates 5 NYC Taxi error modes over seeds 0 to 4
make experiments

# Evaluates 5 Amazon Reviews error modes over seeds 0 to 4
make experiments-amazon
```

### E. Run 100M-Row Scalability Benchmark & Natural Anomaly Scan
```bash
# Benchmarks runtime scaling and natural anomaly distribution across all 108.87M rows
make scaling
```

### F. Regenerate Publication Figures & LaTeX Tables
```bash
# Reads exclusively from results/ CSVs and writes to paper/figures/ and paper/
make figures
```

### G. Compile the IEEE Conference Paper
```bash
# Compiles paper/main.tex into paper/main.pdf
make paper
```

---

## 4. Key Empirical Results & Supporting CSV Evidence

Every numerical claim in the research paper and presentations is backed directly by the generated CSVs:

### 1. Detection Blindspot & Resolution
*Supporting Files:* [`results/detection.csv`](file:///c:/Users/Harsha_R/Downloads/dq_project/results/detection.csv) and [`results/amazon_detection.csv`](file:///c:/Users/Harsha_R/Downloads/dq_project/results/amazon_detection.csv)
- **Transportation (NYC Taxi):** Standard range rules achieved **0.000% recall** on miles-to-km unit shifts ($\times 1.609$), because converted distances remain within $[0, 100]$ miles. Our bivariate tariff check restored recall to **39.0% to 96.3%** with **89.6% precision**.
- **E-Commerce (Amazon Reviews):** Standard range rules achieved **0.000% recall** on rating scale inversions ($r \gets 6.0 - r$), because inverted ratings remain within $[1.0, 5.0]$ stars. Our bivariate sentiment and catalog divergence check restored recall to **65.6% $\pm$ 1.1%** with **67.7% $\pm$ 0.8% precision** across the 5 seeds.
- **Structural Anomalies:** Missing values, record duplicates, and timestamp inversions achieved **100.0% recall** across both domains.

### 2. Disparate Subgroup Harm & Quarantine Remediation
*Supporting Files:* [`results/accuracy.csv`](file:///c:/Users/Harsha_R/Downloads/dq_project/results/accuracy.csv) and [`results/amazon_accuracy.csv`](file:///c:/Users/Harsha_R/Downloads/dq_project/results/amazon_accuracy.csv)
- **NYC Taxi (Queens Subgroup):** When corruptions were concentrated in Queens, Queens MAE spiked by **+281.95%** (from \$2.83 to \$10.81), while adjacent Manhattan rose by only +4.11% and citywide average error rose by +89.46%. Automated row quarantine reduced Queens error from +281.95% down to **+97.90%**.
- **Amazon Reviews (Brand GE Subgroup):** When rating inversions were concentrated in brand GE, GE test MAE spiked by **+40.72%** over baseline, while catalog-wide error only increased by +8.69% (and adjacent brands Waterdrop and Samsung increased by only +6.83% and +8.15%). Automated row quarantine recovered GE MAE back to baseline (**-0.07%** difference).

### 3. Runtime Scalability & Real-World Natural Anomalies
*Supporting Files:* [`results/scaling.csv`](file:///c:/Users/Harsha_R/Downloads/dq_project/results/scaling.csv) and [`results/real_anomalies.csv`](file:///c:/Users/Harsha_R/Downloads/dq_project/results/real_anomalies.csv)
- **Scale:** 108,870,632 NYC TLC records validated in **443.85 seconds** sustaining **245,000 to 264,000 rows/second**.
- **Natural Anomalies:** 7,028,645 natural violations (6.46%) in raw uncorrupted administrative taxi data.
