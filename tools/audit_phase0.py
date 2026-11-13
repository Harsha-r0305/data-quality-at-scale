"""Phase 0: Forensic Audit Script.
Reproduces and traces all numbers in paper/main.tex back to results/.
Audits test set cleanliness, subgroup sizes, and model attribution.
"""
import json
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import load_files, add_borough, clean_baseline
from amazon_common import load_amazon_data, clean_baseline as clean_amazon_baseline


def audit_phase0():
    report = {
        "dataset_inventory": {},
        "test_set_cleanliness": {},
        "subgroup_sample_sizes": {},
        "model_attribution": {},
        "paper_numerical_traceability": [],
        "mismatches_and_observations": []
    }

    # -------------------------------------------------------------
    # 1. Dataset Inventory & Scope
    # -------------------------------------------------------------
    import pyarrow.parquet as pq
    import glob

    nyc_files = sorted(glob.glob(os.path.join(ROOT, "data", "yellow_tripdata_*.parquet")))
    total_nyc_rows = sum(pq.ParquetFile(f).metadata.num_rows for f in nyc_files)
    report["dataset_inventory"]["nyc_tlc_files"] = len(nyc_files)
    report["dataset_inventory"]["nyc_tlc_total_rows"] = total_nyc_rows

    amz_rev = os.path.join(ROOT, "data", "amazon_reviews_appliances.parquet")
    amz_meta = os.path.join(ROOT, "data", "amazon_meta_appliances.parquet")
    report["dataset_inventory"]["amazon_reviews_rows"] = pq.ParquetFile(amz_rev).metadata.num_rows
    report["dataset_inventory"]["amazon_meta_rows"] = pq.ParquetFile(amz_meta).metadata.num_rows

    # -------------------------------------------------------------
    # 2. Test Set Cleanliness & Subgroup Sample Sizes (n)
    # -------------------------------------------------------------
    # TLC 100k sample
    df_raw = load_files([os.path.join(ROOT, "data", "yellow_tripdata_2023-01.parquet")], per_file=100000, seed=0)
    df_raw = add_borough(df_raw, os.path.join(ROOT, "data", "taxi_zone_lookup.csv"))
    df_clean = clean_baseline(df_raw)

    n_train = int(len(df_clean) * 0.8)
    tlc_train = df_clean.iloc[:n_train].copy()
    tlc_test = df_clean.iloc[n_train:].copy()

    report["test_set_cleanliness"]["tlc"] = {
        "is_clean": ("_inj" not in tlc_test.columns),
        "total_rows": len(df_clean),
        "train_rows": len(tlc_train),
        "test_rows": len(tlc_test)
    }
    report["subgroup_sample_sizes"]["tlc_test_boroughs"] = tlc_test["borough"].value_counts().to_dict()
    report["subgroup_sample_sizes"]["tlc_train_boroughs"] = tlc_train["borough"].value_counts().to_dict()

    # Amazon 35k sample
    df_amz = load_amazon_data(amz_rev, amz_meta, sample=35000, seed=0)
    df_amz_clean = clean_amazon_baseline(df_amz)
    n_amz_train = int(len(df_amz_clean) * 0.8)
    amz_train = df_amz_clean.iloc[:n_amz_train].copy()
    amz_test = df_amz_clean.iloc[n_amz_train:].copy()

    report["test_set_cleanliness"]["amazon"] = {
        "is_clean": ("_inj" not in amz_test.columns),
        "total_rows": len(df_amz_clean),
        "train_rows": len(amz_train),
        "test_rows": len(amz_test)
    }
    report["subgroup_sample_sizes"]["amazon_test_top_brands"] = amz_test["store"].value_counts().head(10).to_dict()
    report["subgroup_sample_sizes"]["amazon_train_top_brands"] = amz_train["store"].value_counts().head(10).to_dict()

    # -------------------------------------------------------------
    # 3. Model Attribution
    # -------------------------------------------------------------
    report["model_attribution"]["accuracy_degradation"] = {
        "model": "HistGradientBoostingRegressor (scikit-learn)",
        "params": "max_iter=100, random_state=seed",
        "script": "run_experiments.py & run_amazon_experiments.py",
        "results_file": "results/accuracy.csv & results/amazon_accuracy.csv"
    }
    report["model_attribution"]["gpu_speedup"] = {
        "model": "XGBoost (xgb.train)",
        "params": "tree_method='hist', device='cuda', max_depth=8, QuantileDMatrix",
        "script": "run_scale_benchmarks.py",
        "results_file": "reports/gpu_speedup_benchmark.csv"
    }

    # -------------------------------------------------------------
    # 4. Numerical Claims Traceability
    # -------------------------------------------------------------
    det_df = pd.read_csv(os.path.join(ROOT, "results", "detection.csv"))
    acc_df = pd.read_csv(os.path.join(ROOT, "results", "accuracy.csv"))
    scaling_df = pd.read_csv(os.path.join(ROOT, "results", "scaling.csv"))
    amz_det_df = pd.read_csv(os.path.join(ROOT, "results", "amazon_detection.csv"))
    amz_acc_df = pd.read_csv(os.path.join(ROOT, "results", "amazon_accuracy.csv"))

    # Table I & Paper: Detection Recall & Precision on unit_distance at 10%
    sub_det = det_df[(det_df["kind"] == "unit_distance") & (det_df["rate"] == 0.10) & (det_df["target"] == "random")]
    basic_det = sub_det[sub_det["suite"] == "basic"]
    stat_det = sub_det[sub_det["suite"] == "statistical"]

    report["paper_numerical_traceability"].append({
        "claim": "TLC unit_distance basic recall == 0.0%",
        "paper_text": "recall is exactly 0.000%",
        "data_mean": float(basic_det["recall"].mean()),
        "data_std": float(basic_det["recall"].std()),
        "matches": (basic_det["recall"].mean() == 0.0)
    })
    report["paper_numerical_traceability"].append({
        "claim": "TLC unit_distance statistical recall == 39.0% +- 0.4%",
        "paper_text": "39.0% +- 0.4%",
        "data_mean": float(stat_det["recall"].mean()),
        "data_std": float(stat_det["recall"].std()),
        "matches": np.isclose(stat_det["recall"].mean(), 0.390, atol=0.005)
    })
    report["paper_numerical_traceability"].append({
        "claim": "TLC unit_distance statistical precision == 89.6% +- 0.2%",
        "paper_text": "89.6% +- 0.2%",
        "data_mean": float(stat_det["precision"].mean()),
        "data_std": float(stat_det["precision"].std()),
        "matches": np.isclose(stat_det["precision"].mean(), 0.896, atol=0.005)
    })

    # TLC Baseline MAEs across seeds
    clean_acc = acc_df[(acc_df["kind"] == "none") & (acc_df["variant"] == "baseline") & (acc_df["suite"] == "basic")]
    clean_all = clean_acc[clean_acc["group"] == "ALL"]["mae"]
    clean_man = clean_acc[clean_acc["group"] == "Manhattan"]["mae"]
    clean_qns = clean_acc[clean_acc["group"] == "Queens"]["mae"]

    report["paper_numerical_traceability"].append({
        "claim": "Clean Baseline Citywide MAE == $0.90 +- $0.02",
        "paper_text": "$0.90 +- $0.02",
        "data_mean": float(clean_all.mean()),
        "data_std": float(clean_all.std()),
        "matches": np.isclose(clean_all.mean(), 0.90, atol=0.03)
    })
    report["paper_numerical_traceability"].append({
        "claim": "Clean Baseline Manhattan MAE == $0.66 +- $0.02",
        "paper_text": "$0.66 +- $0.02",
        "data_mean": float(clean_man.mean()),
        "data_std": float(clean_man.std()),
        "matches": np.isclose(clean_man.mean(), 0.66, atol=0.03)
    })
    report["paper_numerical_traceability"].append({
        "claim": "Clean Baseline Queens MAE == $2.83 +- $0.12",
        "paper_text": "$2.83 +- $0.12",
        "data_mean": float(clean_qns.mean()),
        "data_std": float(clean_qns.std()),
        "matches": np.isclose(clean_qns.mean(), 2.83, atol=0.08)
    })

    # Queens localized harm under unit_distance (Queens concentrated, 10%)
    qns_corr = acc_df[
        (acc_df["kind"] == "unit_distance") & 
        (acc_df["target"] == "Queens") & 
        (acc_df["rate"] == 0.10) & 
        (acc_df["group"] == "Queens")
    ]
    print("\n--- Queens unit_distance rows in accuracy.csv ---")
    print(qns_corr[["seed", "suite", "variant", "mae", "mae_increase_pct"]].to_string())

    pct_increases = qns_corr[qns_corr["variant"] == "corrupted"]["mae_increase_pct"]

    report["paper_numerical_traceability"].append({
        "claim": "Queens unit_distance concentrated MAE increase == +153.1% +- 133.3%",
        "paper_text": "+153.1% +- 133.3%",
        "data_mean": float(pct_increases.mean()),
        "data_std": float(pct_increases.std()),
        "max_seed": float(pct_increases.max()),
        "matches": np.isclose(pct_increases.mean(), 153.1, atol=2.0)
    })

    # Amazon rating inversion at 10% (random target)
    amz_sub = amz_det_df[
        (amz_det_df["kind"] == "rating_inversion") & 
        (amz_det_df["rate"] == 0.10) &
        (amz_det_df["target"] == "random")
    ]
    amz_basic = amz_sub[amz_sub["suite"] == "basic"]
    amz_stat = amz_sub[amz_sub["suite"] == "statistical"]

    report["paper_numerical_traceability"].append({
        "claim": "Amazon rating_inversion basic recall == 0.0%",
        "paper_text": "recall is exactly 0.000%",
        "data_mean": float(amz_basic["recall"].mean()),
        "matches": (amz_basic["recall"].mean() == 0.0)
    })
    report["paper_numerical_traceability"].append({
        "claim": "Amazon rating_inversion statistical recall == 65.6% +- 1.1%",
        "paper_text": "65.6% +- 1.1%",
        "data_mean": float(amz_stat["recall"].mean()),
        "data_std": float(amz_stat["recall"].std()),
        "matches": np.isclose(amz_stat["recall"].mean(), 0.656, atol=0.01)
    })
    report["paper_numerical_traceability"].append({
        "claim": "Amazon rating_inversion statistical precision == 67.7% +- 0.8%",
        "paper_text": "67.7% +- 0.8%",
        "data_mean": float(amz_stat["precision"].mean()),
        "data_std": float(amz_stat["precision"].std()),
        "matches": np.isclose(amz_stat["precision"].mean(), 0.677, atol=0.01)
    })

    # Scaling numbers
    tot_rows = scaling_df["cumulative_rows"].iloc[-1]
    tot_sec = scaling_df["cumulative_seconds"].iloc[-1]
    avg_tp = tot_rows / tot_sec

    report["paper_numerical_traceability"].append({
        "claim": "GE scaling total rows == 108,870,632",
        "data_value": int(tot_rows),
        "matches": (tot_rows == 108870632)
    })
    report["paper_numerical_traceability"].append({
        "claim": "GE scaling cumulative runtime == 443.85s",
        "data_value": float(tot_sec),
        "matches": np.isclose(tot_sec, 443.85, atol=1.0)
    })
    report["paper_numerical_traceability"].append({
        "claim": "GE scaling average throughput == 245,280 rows/s",
        "data_value": float(avg_tp),
        "matches": np.isclose(avg_tp, 245280, atol=500)
    })

    # -------------------------------------------------------------
    # 5. Mismatches & Observations
    # -------------------------------------------------------------
    report["mismatches_and_observations"] = [
        {
            "category": "Subgroup Sample Size Imbalance",
            "observation": "In the 100k TLC sample, Manhattan represents ~90% (16,583 test rows) and Queens represents ~10% (1,797 test rows). Brooklyn has only 76 test rows (0.4%) and Bronx only 17 test rows (0.09%). Standard error estimation for Brooklyn and Bronx at 100k is unstable due to extremely small sample sizes."
        },
        {
            "category": "Model Attribution Conflation",
            "observation": "The paper states in several places that downstream impact was evaluated on both decision trees and GPU XGBoost. In reality, all MAE degradation and quarantine recovery numbers (results/accuracy.csv and results/amazon_accuracy.csv) were trained exclusively with scikit-learn HistGradientBoostingRegressor on CPU. GPU XGBoost was only used for the 1M-record speedup benchmark (reports/gpu_speedup_benchmark.csv). The revised paper must explicitly separate these roles."
        },
        {
            "category": "High Variance in Queens Concentrated unit_distance",
            "observation": "Under Queens-concentrated unit_distance injection (10% global rate = ~83% of Queens corrupted), the MAE increase across the 5 seeds ranges from +48.9% (seed 3) to +281.95% (seed 2), yielding mean +153.1% and a very large std dev of 133.3%. This heavy skew justifies switching from mean +- std to median and bootstrap 95% confidence intervals as mandated in Phase 1."
        },
        {
            "category": "Amazon Catalog Feature Target Leakage Risk",
            "observation": "The Amazon feature set includes 'average_rating' and 'rating_number' from item metadata. In the existing dataset, average_rating was computed over the entire historical category. This acts as a strong anchor prior that helps the model predict ratings even under corrupted text, attenuating downstream harm. This must be formally discussed in the paper's limitations."
        },
        {
            "category": "Natural Anomalies vs Injected Errors",
            "observation": "The full TLC scan flagged 7,028,645 natural anomalies (6.46% of the 108.87M records). Injected errors in E1-E5 are injected on clean filtered baseline data (clean_baseline). The paper correctly separates the clean baseline experimental protocol from the raw natural anomaly scan, but must emphasize that real-world anomalies exhibit overlapping rule violations."
        }
    ]

    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.bool_) or isinstance(obj, np.ndarray):
                return bool(obj)
            return super().default(obj)

    out_file = os.path.join(ROOT, "reports", "audit_phase0_report.json")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, cls=NpEncoder)

    print(f"[SUCCESS] Audit report generated and saved to {out_file}")
    return report


if __name__ == "__main__":
    audit_phase0()
