# OPEN ISSUES & METHODOLOGICAL CONSIDERATIONS

This document records technical observations, operational boundaries, and open engineering challenges identified during the execution of the experimental benchmarks and paper revisions.

---

### 1. Cross-Chunk Duplicate Detection in Streaming Engines
- **Observation:** In experiment E7, we demonstrated that chunked streaming execution in Great Expectations 1.x misses up to 89.7% of duplicate records when chunk sizes are small (10,000 rows).
- **Technical Context:** Streaming validators evaluate assertions partition-by-partition to bound memory. Duplicates that span partition boundaries are structurally invisible without cross-partition state tracking.
- **Recommended Remedy:** For multi-million row production pipelines where memory cannot accommodate the full dataset, practitioners should maintain an external ephemeral Bloom filter or Redis-backed cryptographic hash set (e.g., SHA-256 over key attribute tuples) during the streaming pass.

---

### 2. GPU External Memory Paging at Multi-Million Scale
- **Observation:** In experiment E6, training GPU XGBoost with `QuantileDMatrix` on the full 108.87M row dataset achieved 222,832 rows/second on an NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM).
- **Hardware Boundary:** While VRAM utilization remained strictly bounded ($\le 1.8$ GB), external memory paging relies heavily on system host RAM (16 GB) and SSD cache bandwidth. If available host RAM drops below 12 GB, Windows memory paging introduces minor I/O latency.
- **Recommended Remedy:** In production pipelines exceeding 100M rows, recommend pinned CPU memory buffers or distributed multi-GPU nodes (`Dask-XGBoost`).

---

### 3. Deep Neural Tabular Architectures
- **Observation:** The downstream models evaluated in this study are gradient-boosted decision trees (`HistGradientBoostingRegressor` and `XGBoost`), representing the de facto standard for tabular enterprise pipelines.
- **Open Investigation:** Neural tabular architectures (e.g., TabNet, FT-Transformer) utilize continuous embedding spaces and gradient descent optimization, which may exhibit differential sensitivity to unit-shifted feature scaling compared to tree partition splits. Benchmarking neural tabular models under identical corruption doses represents a valuable future extension.

---

### 4. Lexicon-Based Sentiment Contradiction Attrition
- **Observation:** In Amazon Reviews (E1, E3), the unsupervised VADER sentiment contradiction check achieves 65.6% recall on subtle rating inversions with 67.7% precision, incurring 9.5% clean record attrition on baseline reviews.
- **Root Cause:** Sarcastic, idiomatic, or mixed customer feedback (e.g., *"Product works fine but packaging was damaged"*) triggers lexical contradiction flags despite valid ratings.
- **Recommended Remedy:** Replacing dictionary-based sentiment scoring with lightweight distilled transformer classifiers (e.g., DistilBERT) could reduce false-positive clean attrition below 3%.
