# Data Quality at Scale: Detection Blindspots, Subgroup Degradation, and Quarantine Remediation across Urban Mobility and E-Commerce ML Pipelines

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper: IEEE Format](https://img.shields.io/badge/Paper-IEEE%20Format%20(6%20Pages)-red.svg)](paper/main.tex)
[![QA: Zero Mismatches](https://img.shields.io/badge/QA%20Verification-44%2F44%20Passed-brightgreen.svg)](reports/mismatch_report.md)
[![Registry: 231 Metrics](https://img.shields.io/badge/Results%20Registry-231%20Metrics-purple.svg)](results/v2/registry.json)

**Authors:** Harsha R & Gaurav S  
**Affiliation:** Department of Computer Science & Engineering, Big Data Systems Laboratory  
**Manuscript:** [paper/main.tex](paper/main.tex) (IEEE conference format, $\le 6$ pages; build the PDF locally with `make v2-paper`)  

---

## 1. Executive Summary

Production machine learning (ML) pipelines depend fundamentally on upstream data veracity; undetected data anomalies silently distort model gradient updates and downstream inference. This repository contains the complete experimental harness, check definitions, synthetic error injection engines, automated results registry, publication figures, and LaTeX manuscript for our comprehensive empirical study across two massive operational datasets:
1. **Urban Transportation (NYC TLC Yellow Taxi)**: **108,870,632 records** (2021--2023) modeling continuous spatio-temporal trip fares.
2. **E-Commerce & Retail (Amazon Reviews 2023)**: **23,748,032 customer reviews** across 6 diverse product categories and >1.9M item metadata records modeling feedback polarity and ratings.

### Key Discoveries & Empirical Results
1. **The Silent Unit Shift Blindspot (E1):** Standard unary range assertions achieve 100% recall on structural anomalies (nulls, duplicates, reversed timestamps), but **exhibit a total blindspot (0.0% recall, precision undefined)** on subtle unit conversions (miles-to-km shifts, $\times 1.609$) and rating inversions ($r \gets 6 - r$). The theoretical probability of a valid NYC trip exceeding the 100-mile upper bound is $P(1.609 \cdot X > 100) \approx 2.16 \times 10^{-5}$ ($0.002\%$).
2. **Domain-Grounded Bivariate Remedies (E2):** 
   - Coupling schema rules with learned bivariate constraints (epoch-aware tariff and kinematic speed bounds; lexical sentiment and catalog divergence) achieves **48.2%--57.2% recall** on TLC unit shifts and **65.6% recall** on Amazon rating inversions.
   - Out-of-distribution (OOD) tests confirm generalization: tariff bounds detect 33.9% of Gaussian distance jitter; zone-pair consistency uniquely isolates spatial location permutations (20.6% recall vs 0.8% for range).
3. **Disparate Subgroup Harm & Decoupling Airport Confound (E3):**
   - Concentrating corruptions in operational subgroups causes acute localized degradation: Queens test MAE surges by **+370.4%** [95% CI: +306.8%, +429.1%] and brand GE surges by **+41.5%** [95% CI: +30.1%, +55.5%], while adjacent subgroups remain largely insulated (+0.8% Brooklyn).
   - **Queens Airport Confound:** Removing flat-fare JFK/LGA trips reduces Queens error surge from +370.4% down to **+45.7%** [95% CI: +28.2%, +76.3%], proving that raw transit subgroup degradation was heavily compounded by flat fares where distance is uncoupled from price.
4. **The Operational Alarm Gap (E4):**
   - In a 49-cell grid ($s \in [0.01, 0.40] \times r \in [0.05, 1.00]$), when subgroup volume share is small ($s \le 9.8\%$), within-subgroup corruption rates up to 50% degrade Queens MAE by **+64.26%**, while global citywide error increases by only +21.22%. At 5% corruption, global error is **+4.90%** (<5% threshold), completely bypassing common operational alerts despite acute local harm (+9.74% to +16.35%).
5. **Remediation Strategy Comparison (E5):**
   - Statistical quarantine reduces Queens MAE from \$3.801 down to **\$2.916** (retaining only 3.3% of corrupt rows with 15.6% false-positive clean row attrition). Inversion repair achieves near-Oracle performance (**\$2.788** vs Oracle \$2.709).
   - **Quarantine Boundary:** Under uniform low-rate corruption, statistical quarantine yields slightly higher MAE (\$2.757 vs \$2.596 untreated) due to clean congested trip attrition, proving quarantine is optimal when corruptions concentrate in specific subgroups.
6. **Horizontal Scalability & Natural Anomalies (E6--E8):**
   - Streaming validation scales linearly from 132,406 rows/s (at 100k) to **754,788 rows/s** (at 108.87M rows). GPU XGBoost with `QuantileDMatrix` sustains **222,832 rows/s** on 108.87M rows ($\le 1.8$ GB VRAM).
   - Vectorized Polars achieves **10.98M rows/s** (warm) and 4.44M rows/s (cold), delivering a **46.8$\times$ speedup** over Great Expectations (234,857 rows/s warm).
   - Streaming chunked validators leak up to **89.7% of duplicates** across chunk boundaries.
   - 108.87M untouched production records harbor **7,028,645 natural rule violations (6.46\%)**; quarantining them improves model MAE by **+13.2%** citywide (+17.6% Manhattan, +6.6% Queens).

---

## 2. Repository Layout

```
dq_project/
├── data/                          # Data files & taxi zone lookups
│   ├── yellow_tripdata_*.parquet  # NYC TLC Taxi trip files (108.87M rows, 36 months)
│   ├── taxi_zone_lookup.csv       # TLC Taxi Zone to Borough mapping
│   ├── amazon_reviews_appliances.parquet # Amazon Reviews 2023 dataset
│   └── amazon_meta_appliances.parquet    # Amazon Product Metadata
├── results/                       # Experimental results and manifests
│   └── v2/                        # Phase 1 v2 Experimental Tidy CSVs & Registry
│       ├── e1_detectability_frontier.csv # Detectability frontier across scale factors (20 seeds)
│       ├── e2_stronger_baselines.csv     # Baseline comparison & OOD tests (20 seeds)
│       ├── e3_subgroup_dose_response.csv # Dose-response & airport confound (20 seeds)
│       ├── e4_alarm_gap_grid.csv         # 2D alarm gap grid (20 seeds, 980 runs)
│       ├── e5_remediation_comparison.csv # Six remediation strategies (20 seeds)
│       ├── e6_scaling_benchmarks.csv     # 100k to 108.87M rows benchmarks (3 seeds)
│       ├── e7_engine_comparison.csv      # Polars vs Great Expectations throughput
│       ├── e7_duplicate_leakage.csv      # Streaming cross-chunk duplicate leakage
│       ├── e8_natural_anomalies_full.csv # 108.87M row natural violation breakdown
│       ├── e8_natural_overlap.csv        # Multi-rule violation overlap statistics
│       ├── e8_natural_model_impact.csv   # Downstream retraining impact by borough
│       └── registry.json                 # Unified Results Registry (231 tracked metrics)
├── figures/                       # Publication-ready vector figures (PDF)
│   ├── fig1_pipeline.py / .pdf    # System pipeline architecture
│   ├── fig2_frontier.py / .pdf    # Detectability frontier with empirical CDF overlay
│   ├── fig3_doseresponse.py / .pdf# Subgroup dose-response with 95% bootstrap CI bands
│   ├── fig4_alarmgap.py / .pdf    # 2D Alarm-gap heatmap
│   ├── fig5_remediation.py / .pdf # Remediation Pareto trade-off curves
│   ├── fig6_natural.py / .pdf     # 36-month natural anomaly rate & model impact
│   └── fig7_scaling.py / .pdf     # Horizontal scaling throughput & runtime
├── paper/                         # 6-page IEEE Conference submission
│   ├── main.tex                   # LaTeX manuscript
│   ├── main.pdf                   # Built locally via `make v2-paper` (git-ignored)
│   ├── references.bib             # Verified peer-reviewed bibliography
│   ├── IEEEtran.cls               # Official IEEE conference style class
│   ├── table_checks_taxonomy.tex  # Formal check taxonomy table
│   ├── table_detection_summary.tex# TLC detection table across suites
│   └── table_amazon_summary.tex   # Amazon detection table across suites
├── tools/                         # Automated experiment & QA scripts
│   ├── exp_e1_frontier.py         # E1 Detectability frontier benchmark
│   ├── exp_e2_baselines.py        # E2 Stronger baselines & OOD benchmark
│   ├── exp_e3_doseresponse.py     # E3 Subgroup dose-response & airport benchmark
│   ├── exp_e4_alarmgap.py         # E4 2D Alarm-gap grid benchmark
│   ├── exp_e5_remediation.py      # E5 Remediation comparison benchmark
│   ├── exp_e6_scaling.py          # E6 Multi-million scaling benchmark
│   ├── exp_e7_engine_fairness.py  # E7 Engine fairness & duplicate leakage benchmark
│   ├── exp_e8_natural.py          # E8 108.87M natural anomaly benchmark
│   ├── build_registry.py          # Builds results/v2/registry.json
│   ├── qa_verify_numbers.py       # Zero-fabrication manuscript QA verification
│   └── tectonic.exe               # Standalone modern LaTeX compiler
├── reports/                       # Verification & audit reports
│   ├── audit_phase0_report.json   # Phase 0 forensic audit report
│   ├── qa_verification_report.json# 44-claim automated verification report
│   └── mismatch_report.md         # Zero-mismatch compliance certificate
├── CHANGELOG.md                   # Phase-by-phase record of every modification
├── OPEN_ISSUES.md                 # Technical considerations & future extensions
├── Makefile                       # One-command build & reproduction targets
├── requirements.txt               # Pinned Python package dependencies
└── LICENSE                        # MIT License
```

---

## 3. Quickstart & Setup

### Prerequisites
- Python 3.11 installed.
- Windows / Linux / macOS.
- NVIDIA GPU with CUDA support (optional; CPU fallback included for XGBoost and HistGB).

### Installation
```bash
# Clone the repository
git clone https://github.com/harsha-r/data-quality-at-scale.git
cd dq_project

# Set up virtual environment and install pinned dependencies
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

---

## 4. One-Command Reproduction Pipeline

The repository provides automated Makefile targets to replicate all experiments, build the results registry, verify zero numerical fabrication, and compile the manuscript:

```bash
# 1. Run all publication figure scripts (reading strictly from results/v2/)
make v2-figures

# 2. Re-build the results registry mapping all metrics
make v2-registry

# 3. Execute the automated QA verification gate (verifies 44/44 claims in paper/main.tex)
make v2-qa

# 4. Compile the 6-page publication-ready IEEE conference PDF
make v2-paper

# Or run the complete verification & compilation in a single command:
make all
```

---

## 5. Expected Runtimes

Approximate runtimes on a consumer-grade laptop (an NVIDIA GPU is optional; CPU fallback is included). Absolute timings will vary with your hardware:

| Phase / Target | Command | Seeds | Expected Runtime | Primary Output |
| :--- | :--- | :---: | :---: | :--- |
| **E1 Detectability Frontier** | `make e1` | 20 | ~3.5 min | `results/v2/e1_detectability_frontier.csv` |
| **E2 Stronger Baselines** | `make e2` | 20 | ~5.0 min | `results/v2/e2_stronger_baselines.csv` |
| **E3 Subgroup Dose-Response**| `make e3` | 20 | ~6.0 min | `results/v2/e3_subgroup_dose_response.csv` |
| **E4 Alarm-Gap Grid (49 cells)**| `make e4` | 20 | ~36 min | `results/v2/e4_alarm_gap_grid.csv` |
| **E5 Remediation Pareto** | `make e5` | 20 | ~4.5 min | `results/v2/e5_remediation_comparison.csv` |
| **E6 Scaling (100k--108.87M)**| `make e6` | 3 | ~12 min | `results/v2/e6_scaling_benchmarks.csv` |
| **E7 Engine Fairness** | `make e7` | 1 | ~1.5 min | `results/v2/e7_engine_comparison.csv` |
| **E8 Natural Anomalies (108.87M)**| `make e8` | 1 | ~8.0 min | `results/v2/e8_natural_anomalies_full.csv` |
| **Figures (Fig 1--7)** | `make v2-figures`| -- | < 15 sec | `figures/fig*.pdf` |
| **Registry & QA Gate** | `make v2-qa` | -- | < 5 sec | `reports/mismatch_report.md` (0 mismatches) |
| **Paper Compilation** | `make v2-paper` | -- | < 10 sec | `paper/main.pdf` (6 pages) |

---

## 6. Zero-Fabrication Compliance Guarantee

Every quantitative value in [paper/main.tex](paper/main.tex) traces directly to a reproducible result in [results/v2/registry.json](results/v2/registry.json). The automated test suite `tools/qa_verify_numbers.py` parses the compiled LaTeX and confirms that:
- 44 distinct statistical, throughput, recall, and dollar metrics match the registry exactly.
- **Zero fabrication:** 0 mismatches detected ([reports/mismatch_report.md](reports/mismatch_report.md)).

---

## 7. License & Citation

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

```bibtex
@inproceedings{harsha2026dataquality,
  title={Data Quality at Scale: Detection Blindspots, Subgroup Degradation, and Quarantine Remediation across Urban Mobility and E-Commerce ML Pipelines},
  author={Harsha, R and Gaurav, S},
  booktitle={IEEE Conference on Big Data Systems and Responsible AI},
  year={2026}
}
```
