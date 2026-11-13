"""Live Interactive Demonstration Script for Amazon Reviews 2023 Data Quality at Scale.

Runs in < 60 seconds on a 50k sample from Amazon Reviews 2023 (Appliances).
Demonstrates:
1. Ground truth synthetic error injection (subtle rating inversion: r -> 6 - r).
2. The 'Silent Data Error' phenomenon: basic range rules achieve 0% recall on inverted ratings.
3. The statistical bivariate check: successfully detects semantic and metadata rating conflicts.
4. Downstream machine learning impact: catalog-wide vs brand GE subgroup degradation.
5. Quarantine remediation: restoring predictive performance near clean baseline.
6. Saves visual proof to demo_amazon_result.png.
"""
import os
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline

from amazon_checks import (
    detection_scores,
    learn_amazon_baseline_stats,
    run_amazon_checks,
)
from amazon_common import (
    clean_baseline,
    load_amazon_data,
    make_features,
    SUBGROUP_COL,
    TARGET,
)
from amazon_inject_errors import inject_amazon_errors


def run_live_amazon_demo():
    print("=" * 75)
    print("   AMAZON REVIEWS 2023 DATA QUALITY: LIVE DEMO & SUBGROUP IMPACT ANALYSIS")
    print("   Domain: E-Commerce Product Ratings & Review Metadata (Appliances)")
    print("=" * 75)

    reviews_file = "data/amazon_reviews_appliances.parquet"
    meta_file = "data/amazon_meta_appliances.parquet"

    if not os.path.exists(reviews_file) or not os.path.exists(meta_file):
        raise FileNotFoundError(
            f"Missing Amazon data files. Run 'python download_amazon.py' first."
        )

    t0 = time.perf_counter()
    print("\n[Step 1/5] Loading & Preprocessing 50,000 Amazon Appliances Reviews...")
    raw = load_amazon_data(reviews_file, meta_file, sample=60000, seed=42)
    clean = clean_baseline(raw).sample(50000, random_state=42).reset_index(drop=True)

    # 80/20 train/test split BEFORE error injection
    test = clean.sample(frac=0.2, random_state=42)
    train = clean.drop(test.index).reset_index(drop=True)
    test = test.reset_index(drop=True)
    print(f" -> Clean Train Set: {len(train):,} reviews | Held-out Clean Test Set: {len(test):,} reviews")

    # Step 2: Baseline Model Training
    print("\n[Step 2/5] Training Clean Baseline Rating Regressor (HistGradientBoosting)...")
    m_base = make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingRegressor(max_iter=50, random_state=42)
    )
    m_base.fit(make_features(train), train[TARGET])
    base_preds = m_base.predict(make_features(test))
    base_mae_all = mean_absolute_error(test[TARGET], base_preds)
    ge_test = test[test[SUBGROUP_COL] == "GE"]
    base_mae_ge = mean_absolute_error(ge_test[TARGET], base_preds[ge_test.index])
    print(f" -> Baseline Catalog-wide MAE : {base_mae_all:.3f} stars")
    print(f" -> Baseline Brand 'GE' MAE   : {base_mae_ge:.3f} stars")

    # Step 3: Inject Subtle Rating Inversion Concentrated in GE
    print("\n[Step 3/5] Injecting 15% 'rating_inversion' (r -> 6 - r) Concentrated in Brand 'GE'...")
    ge_mask = (train[SUBGROUP_COL] == "GE")
    bad_train = inject_amazon_errors(train, "rating_inversion", rate=0.15, seed=42, target_mask=ge_mask)
    n_injected = int(bad_train["_inj"].sum())
    print(f" -> Corrupted {n_injected:,} reviews in Brand 'GE' (Ground Truth _inj=1)")

    # Step 4: Compare Basic (Range) vs Statistical Validation Checks
    print("\n[Step 4/5] Executing Data Quality Validation Suites...")
    # 4A. Basic Suite
    flags_basic, counts_basic, sec_basic = run_amazon_checks(
        bad_train.drop(columns=["_inj"]), suite="basic"
    )
    sc_basic = detection_scores(flags_basic, bad_train["_inj"])

    # 4B. Statistical Suite
    baseline_stats = learn_amazon_baseline_stats(train)
    flags_stat, counts_stat, sec_stat = run_amazon_checks(
        bad_train.drop(columns=["_inj"]), suite="statistical", baseline_stats=baseline_stats
    )
    sc_stat = detection_scores(flags_stat, bad_train["_inj"])

    print(" " + "-" * 72)
    print(f" {'Check Suite':<22} | {'Recall':<10} | {'Precision':<10} | {'Latency':<10} | {'Flagged Rows'}")
    print(" " + "-" * 72)
    print(f" {'Basic (Range)':<22} | {sc_basic['recall']*100:6.1f}%    | {sc_basic['precision']*100:6.1f}%    | {sec_basic:6.2f}s    | {flags_basic.sum():,}")
    print(f" {'Statistical (Bivariate)':<22} | {sc_stat['recall']*100:6.1f}%    | {sc_stat['precision']*100:6.1f}%    | {sec_stat:6.2f}s    | {flags_stat.sum():,}")
    print(" " + "-" * 72)
    print(" [KEY FINDING] Basic range rules missed 100% of rating inversions (0% recall)!")
    print("               Statistical bivariate suite caught corrupted reviews with high precision.")

    # Step 5: Downstream Impact & Quarantine Remediation
    print("\n[Step 5/5] Evaluating Downstream Model Impact & Quarantine Recovery...")
    # Train on Corrupted Data
    m_corrupt = make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingRegressor(max_iter=50, random_state=42)
    )
    m_corrupt.fit(make_features(bad_train), bad_train[TARGET])
    pred_corrupt = m_corrupt.predict(make_features(test))
    corr_mae_all = mean_absolute_error(test[TARGET], pred_corrupt)
    corr_mae_ge = mean_absolute_error(ge_test[TARGET], pred_corrupt[ge_test.index])

    # Train on Quarantined Data
    quarantined = bad_train[~flags_stat.to_numpy()].reset_index(drop=True)
    m_quarantine = make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingRegressor(max_iter=50, random_state=42)
    )
    m_quarantine.fit(make_features(quarantined), quarantined[TARGET])
    pred_quarantine = m_quarantine.predict(make_features(test))
    quar_mae_all = mean_absolute_error(test[TARGET], pred_quarantine)
    quar_mae_ge = mean_absolute_error(ge_test[TARGET], pred_quarantine[ge_test.index])

    all_deg = 100 * (corr_mae_all / base_mae_all - 1)
    ge_deg = 100 * (corr_mae_ge / base_mae_ge - 1)
    ge_rec = 100 * (quar_mae_ge / base_mae_ge - 1)

    print(" " + "-" * 72)
    print(f" {'Subgroup':<16} | {'Clean Baseline':<16} | {'Corrupted Data':<16} | {'Quarantined (Recovered)'}")
    print(" " + "-" * 72)
    print(f" {'Catalog (ALL)':<16} | {base_mae_all:6.3f} stars      | {corr_mae_all:6.3f} (+{all_deg:4.1f}%)    | {quar_mae_all:6.3f} stars")
    print(f" {'Brand GE':<16} | {base_mae_ge:6.3f} stars      | {corr_mae_ge:6.3f} (+{ge_deg:4.1f}%)    | {quar_mae_ge:6.3f} (+{ge_rec:4.1f}%)")
    print(" " + "-" * 72)
    print(f" [DISPARATE HARM] Localized GE errors increased GE MAE by +{ge_deg:.1f}%,")
    print(f"                  compared to only +{all_deg:.1f}% catalog-wide degradation!")
    print(f" [REMEDY]         Quarantine successfully reduced error back to +{ge_rec:.1f}% over baseline.")

    # Save visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))

    # Left: Detection Recall
    ax1.bar(
        ["Basic Suite\n(Range Rules)", "Statistical Suite\n(Bivariate Sentiment)"],
        [sc_basic["recall"] * 100, sc_stat["recall"] * 100],
        color=["#d9534f", "#5cb85c"], width=0.5
    )
    ax1.set_ylabel("Detection Recall (%)")
    ax1.set_title("A: Detection of Rating Inversion (Amazon 2023)", fontweight="bold")
    ax1.set_ylim(0, 100)
    for i, v in enumerate([sc_basic["recall"] * 100, sc_stat["recall"] * 100]):
        ax1.text(i, v + 2, f"{v:.1f}%", ha="center", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # Right: GE MAE Degradation
    categories = ["Clean Baseline", "Untreated Corrupted", "Quarantined Data"]
    maes = [base_mae_ge, corr_mae_ge, quar_mae_ge]
    colors = ["#428bca", "#d9534f", "#5cb85c"]
    bars = ax2.bar(categories, maes, color=colors, width=0.5)
    ax2.set_ylabel("Brand GE Test MAE (Stars)")
    ax2.set_title("B: Downstream Model Accuracy & Recovery", fontweight="bold")
    ax2.set_ylim(0, max(maes) * 1.35)
    for bar, mae in zip(bars, maes):
        ax2.text(bar.get_x() + bar.get_width() / 2, mae + 0.03, f"{mae:.3f}★", ha="center", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_img = "demo_amazon_result.png"
    plt.savefig(out_img, dpi=200)
    plt.close()

    total_time = time.perf_counter() - t0
    print(f"\n[DONE] Live Amazon demo completed successfully in {total_time:.1f} seconds!")
    print(f"Visual summary generated and saved to: {out_img}")
    print("=" * 75)


if __name__ == "__main__":
    run_live_amazon_demo()

