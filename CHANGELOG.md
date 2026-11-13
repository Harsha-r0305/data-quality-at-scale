# CHANGELOG: Data Quality at Scale (v2 Submission-Ready Revision)

This document provides a forensic, phase-by-phase record of every modification made to the codebase, experimental harness, statistical registry, and LaTeX manuscript to bring the paper *"Data Quality at Scale: Detection Blindspots, Subgroup Degradation, and Quarantine Remediation across Urban Mobility and E-Commerce ML Pipelines"* to a rigorous, IEEE submission-ready standard.

---

## Phase 0: Forensic Audit & Baseline Attribution
- **Audit Findings:**
  - Audited all legacy claims in `paper/main.tex` against initial outputs in `results/`.
  - Disentangled model attribution: confirmed tabular regression results use `HistGradientBoostingRegressor` (CPU, early stopping, max_iter=60) while throughput scaling benchmarks use GPU-accelerated `XGBoost` (`tree_method="hist"`, `device="cuda"`, `QuantileDMatrix` external memory on NVIDIA RTX 3050 Laptop GPU).
  - Verified clean baseline definition ($\mathcal{F}_{\text{clean}}$): confirmed that held-out test splits (20%) are strictly partitioned from clean pool data *before* synthetic error injection, ensuring zero target leakage.
  - Quantified empirical subgroup shares: Queens comprises $\sim 9.8\%$ of NYC TLC volume; brand GE comprises $\sim 4.2\%$ of Amazon Appliances volume.
- **Artifact Generated:** `reports/audit_phase0_report.json`.

---

## Phase 1: Experimental Execution (E1--E8 across $\ge 20$ Seeds)
All new experiments were written to isolated tidy formats in `results/v2/` without overwriting legacy results.

1. **E1 Detectability Frontier (`results/v2/e1_detectability_frontier.csv`):**
   - Benchmarked distance scale factors $c \in \{1.05, 1.10, 1.25, 1.50, 1.609, 2.0, 5.0, 10.0, 100.0\}$ across 20 random seeds.
   - Formulated and overlaid exact theoretical analytic detection probability $P(c \cdot X > 100) = 1 - F_X(100/c)$ using the empirical CDF of clean NYC taxi trips.
   - Proved that unary range checks fail at $c \le 2.0$ ($P(1.609 \cdot X > 100) \approx 2.16 \times 10^{-5}$), while bivariate tariff checks scale monotonically from 5.3% ($c=1.05$) to 48.2% ($c=1.609$), 77.7% ($c=2.0$), and 99.6% ($c=5.0$).

2. **E2 Stronger Baselines & Out-of-Distribution Tests (`results/v2/e2_stronger_baselines.csv`):**
   - Implemented and evaluated five distinct validation paradigms: (a) Basic Range, (b) Great Expectations batch-level distribution checks (KS, mean, quantile), (c) Epoch-Aware Tariff + Speed bounds, (d) Zone-Pair empirical distance consistency ($|\text{dist} - \text{Median}| \le 3.5 \times \text{IQR}$), and (e) Isolation Forest.
   - Made tariff bounds epoch-aware: calibrated base fare (\$2.50 before 2022-12-19, \$3.00 after) and conditioned on `RatecodeID` ($1=$ metered, $2=$ flat-fare JFK).
   - Added OOD corruption modes: Gaussian distance jitter and spatial pickup/dropoff zone permutations. Showed that zone-pair consistency uniquely isolates spatial permutation (20.6% recall) where unary range checks fail (0.8%).

3. **E3 Subgroup Dose-Response & Airport Confound (`results/v2/e3_subgroup_dose_response.csv`):**
   - Evaluated within-subgroup corruption rates $r \in \{0.05, 0.10, 0.25, 0.50, 0.83, 1.00\}$ across Queens, Manhattan, Brooklyn, Bronx, and Amazon brands (GE, Whirlpool, Frigidaire, Samsung) across 20 seeds.
   - Discovered and decoupled the **Queens Airport Confound**: raw Queens trips show a massive +370.4% [95% CI: +306.8%, +429.1%] error surge at 100% corruption. Excluding flat-fare JFK/LGA trips drops Queens degradation to +45.7% [95% CI: +28.2%, +76.3%], proving that unconditioned subgroup metrics were confounded by regulatory flat fares where distance is uncoupled from price.

4. **E4 Alarm-Gap Analysis (`results/v2/e4_alarm_gap_grid.csv`):**
   - Evaluated a 2D parameter grid of Subgroup Volume Share ($s \in [0.01, 0.40]$) $\times$ Within-Subgroup Corruption Rate ($r \in [0.05, 1.00]$) across 20 seeds (980 evaluations).
   - Mapped the operational alarm-gap regime where citywide $\Delta\text{MAE} < 5\%$ while subgroup degradation exceeds $+10\%$ to $+26\%$. At natural Queens share ($9.8\%$), 5% corruption increases Queens error by +9.74% while global error remains at +4.90% (<5% alert threshold).

5. **E5 Remediation Strategy Comparison (`results/v2/e5_remediation_comparison.csv`):**
   - Evaluated six remediation policies under identical conditions: Untreated, Batch-Reject, Random Drop Control, Range Quarantine, Statistical Quarantine, Oracle Quarantine, and Inversion Repair ($\div 1.609$).
   - Statistical quarantine reduces Queens MAE from \$3.801 down to \$2.916 (retaining only 3.3% of corrupt rows with 15.6% false positive clean row attrition). Inversion repair achieves near-Oracle performance (\$2.788 vs Oracle \$2.709).
   - Characterized boundary condition where quarantine is worse than untreated: under uniform low-rate corruption, statistical quarantine yields slightly higher MAE (\$2.757 vs \$2.596 untreated) due to false-positive attrition on clean congested trips.

6. **E6 Multi-Million Horizontal Scalability (`results/v2/e6_scaling_benchmarks.csv`):**
   - Benchmarked streaming validation and GPU XGBoost training at $N \in \{100\text{k}, 1\text{M}, 10\text{M}, 50\text{M}, 108.87\text{M}\}$ across 3 seeds.
   - Demonstrated linear $O(N)$ validation scaling from 132,406 rows/s up to 754,788 rows/s.
   - GPU XGBoost training with `QuantileDMatrix` sustained 222,832 rows/s on the full dataset with bounded VRAM ($\le 1.8$ GB).

7. **E7 Engine Fairness & Streaming Duplicate Leakage (`results/v2/e7_engine_comparison.csv`, `e7_duplicate_leakage.csv`):**
   - Implemented identical rule suites in Polars and Great Expectations 1.x.
   - Vectorized Polars sustained 10.98M rows/s (warm) and 4.44M rows/s (cold with I/O), delivering a 46.8$\times$ speedup over Great Expectations (234,857 rows/s warm).
   - Quantified streaming duplicate leakage: at chunk size 10,000, 89.7% of duplicates leak across chunk boundaries unnoticed; full-batch deduplication requires multi-chunk memory buffering.

8. **E8 Real-World Natural Anomalies in 108.87M TLC Rows (`results/v2/e8_natural_anomalies_full.csv`, `e8_natural_overlap.csv`, `e8_natural_model_impact.csv`):**
   - Scanned all 108,870,632 raw rows: flagged 7,028,645 natural rule violations (6.46\%).
   - Quantified overlap: 80.41% rows have 0 violations, 18.96% have 1 violation, 0.61% have 2 violations, 0.02% have 3 violations.
   - Downstream impact: retraining models after quarantining natural anomalies improved citywide MAE by +13.2% (+17.6% Manhattan, +6.6% Queens).

---

## Phase 2: Publication-Ready Vector Figures
- Deleted legacy figures (`fig1_detection_recall.*`, `fig2_accuracy_degradation.*`, `fig3_runtime_scaling.*`, `fig4_amazon_multidomain.*`).
- Produced 7 dedicated, colorblind-safe vector PDF figures conforming to IEEE double/single column formatting:
  - `figures/fig1_pipeline.pdf` (End-to-end multi-tier pipeline architecture).
  - `figures/fig2_frontier.pdf` (Detectability frontier with empirical CDF overlay).
  - `figures/fig3_doseresponse.pdf` (Subgroup dose-response with 95% bootstrap CI bands).
  - `figures/fig4_alarmgap.pdf` (2D alarm-gap heatmap with global vs local contours).
  - `figures/fig5_remediation.pdf` (Remediation Pareto trade-off curves).
  - `figures/fig6_natural.pdf` (36-month anomaly rate, overlap distribution, and model impact).
  - `figures/fig7_scaling.pdf` (Horizontal scaling throughput and wall-clock runtime, two panels, no dual axes).

---

## Phase 3: Manuscript Revision & Typesetting (`paper/main.tex`)
- **Author Block:** Formatted in strict IEEE conference style with Harsha R and Gaurav S placed side-by-side without "and" between names (`\author{\IEEEauthorblockN{Harsha R\qquad\qquad\qquad Gaurav S}...}`). Removed "Course Track Topic 28" and laboratory lines.
- **Check Taxonomy Table:** Integrated formal definitions, mathematical formulas, and calibration methods via `\input{table_checks_taxonomy.tex}`.
- **Nuanced Scientific Claims:**
  - Replaced unqualified "silent global alarms" claims with exact operational bounds mapped in E4.
  - Replaced broad "quarantine is highly effective" claims with E5 Pareto results detailing clean row attrition and the uniform low-rate boundary.
  - Integrated the Queens airport confound analysis in Section IV-C.
- **Related Work & Verified Citations (`paper/references.bib`):**
  - Added verified peer-reviewed citations: Mohammed & Budach et al. (*Information Systems* 2025), Redyuk et al. (*EDBT* 2021), Biessmann et al. (*IEEE DEB* 2021), Northcutt et al. (*JAIR* 2021), Whang et al. (*VLDB J.* 2023), Hutto & Gilbert (*ICWSM* 2014).
  - Corrected Great Expectations citation and removed unverified empirical claims.
- **Threats to Validity & Ethics:** Added explicit threats to validity covering synthetic drift realism, tree-based inductive bias, and transit regulatory flat fares; updated ethics statement to highlight operational fairness without overclaiming societal harms.
- **Page Budget:** Compiled cleanly with `tectonic` to exactly 6 pages including references.

---

## Phase 4 & 5: Reproducibility & Zero-Fabrication QA
- **Results Registry (`results/v2/registry.json`):** Created automated builder `tools/build_registry.py` tracking 231 quantitative metrics with source file, seed count, and statistical aggregation.
- **Automated QA Verification (`tools/qa_verify_numbers.py`):** Verified 44 distinct quantitative claims in `paper/main.tex` against `results/v2/registry.json`. **Result: 44/44 passed (0 mismatches).**
- **One-Command Reproduction:** Updated `Makefile` with targets for experiments (`make v2-experiments`), figures (`make v2-figures`), registry (`make v2-registry`), QA verification (`make v2-qa`), and paper compilation (`make v2-paper`).
