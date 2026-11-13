"""F6: Subgroup-Disaggregated Detection Efficacy Benchmark (20 seeds).
Measures Recall, Precision, and False Positive Rate (FPR) of the Statistical Suite
disaggregated across NYC boroughs (Queens, Manhattan, Brooklyn, Bronx, Staten Island)
and Amazon Reviews appliance brands (GE, Whirlpool, Frigidaire, Samsung).
Outputs tidy CSV to results/v2/f6_subgroup_detection.csv.
"""
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import load_files, add_borough, clean_baseline
from checks import learn_baseline_stats, run_checks
from amazon_common import load_amazon_dataset, clean_amazon_baseline
from amazon_checks import run_amazon_checks

def run_f6_subgroups(n_seeds=20):
    print("=" * 80)
    print(f" [F6] RUNNING SUBGROUP-DISAGGREGATED DETECTION BENCHMARK ({n_seeds} SEEDS)")
    print("=" * 80)

    out_dir = os.path.join(ROOT, "results", "v2")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "f6_subgroup_detection.csv")

    # 1. NYC TLC Mobility
    tlc_file = os.path.join(ROOT, "data", "yellow_tripdata_2023-01.parquet")
    zones_file = os.path.join(ROOT, "data", "taxi_zone_lookup.csv")
    raw = add_borough(load_files([tlc_file], per_file=200000, seed=42), zones_file)
    clean_pool = clean_baseline(raw).reset_index(drop=True)

    records = []
    boroughs = ["Queens", "Manhattan", "Brooklyn", "Bronx", "Staten Island"]

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        sample = clean_pool.sample(60000, replace=True, random_state=seed).reset_index(drop=True)
        ref_df = sample.iloc[:15000].reset_index(drop=True)
        eval_df = sample.iloc[15000:].reset_index(drop=True)
        stats = learn_baseline_stats(ref_df)

        # Inject unit_distance at 10% uniformly
        corrupted = eval_df.copy()
        corrupted["_inj"] = 0
        n_corr = int(len(corrupted) * 0.10)
        c_idx = rng.choice(len(corrupted), size=n_corr, replace=False)
        corrupted.loc[c_idx, "trip_distance"] *= 1.609
        corrupted.loc[c_idx, "_inj"] = 1

        flags, _ = run_checks(corrupted, suite="statistical", baseline_stats=stats)

        for b in boroughs:
            mask = corrupted["borough"] == b
            if mask.sum() < 20:
                continue
            y_true_b = corrupted.loc[mask, "_inj"].values.astype(bool)
            y_pred_b = flags[mask].values.astype(bool)

            tp = int((y_true_b & y_pred_b).sum())
            fp = int((~y_true_b & y_pred_b).sum())
            fn = int((y_true_b & ~y_pred_b).sum())
            tn = int((~y_true_b & ~y_pred_b).sum())

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

            records.append({
                "domain": "NYC_TLC",
                "seed": seed,
                "subgroup": b,
                "n_subgroup_rows": int(mask.sum()),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": prec,
                "recall": rec,
                "fpr": fpr
            })

    # 2. Amazon Reviews
    amz_file = os.path.join(ROOT, "data", "amazon_reviews_appliances.parquet")
    meta_file = os.path.join(ROOT, "data", "amazon_meta_appliances.parquet")
    if os.path.exists(amz_file) and os.path.exists(meta_file):
        amz_raw = load_amazon_dataset(amz_file, meta_file, sample_size=80000, seed=42)
        amz_pool = clean_amazon_baseline(amz_raw).reset_index(drop=True)
        brands = ["GE", "Whirlpool", "Frigidaire", "Samsung"]

        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            sample_amz = amz_pool.sample(35000, replace=True, random_state=seed).reset_index(drop=True)
            corr_amz = sample_amz.copy()
            corr_amz["_inj"] = 0
            n_corr = int(len(corr_amz) * 0.10)
            c_idx = rng.choice(len(corr_amz), size=n_corr, replace=False)
            
            orig_ratings = corr_amz.loc[c_idx, "rating"].copy()
            new_ratings = 6.0 - orig_ratings
            corr_amz.loc[c_idx, "rating"] = new_ratings
            changed = orig_ratings != new_ratings
            corr_amz.loc[corr_amz.index[c_idx][changed], "_inj"] = 1

            flags_amz, _ = run_amazon_checks(corr_amz, suite="statistical")

            for br in brands:
                mask = corr_amz["store"] == br
                if mask.sum() < 20:
                    continue
                y_true_br = corr_amz.loc[mask, "_inj"].values.astype(bool)
                y_pred_br = flags_amz[mask].values.astype(bool)

                tp = int((y_true_br & y_pred_br).sum())
                fp = int((~y_true_br & y_pred_br).sum())
                fn = int((y_true_br & ~y_pred_br).sum())
                tn = int((~y_true_br & ~y_pred_br).sum())

                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

                records.append({
                    "domain": "Amazon_Reviews",
                    "seed": seed,
                    "subgroup": br,
                    "n_subgroup_rows": int(mask.sum()),
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "precision": prec,
                    "recall": rec,
                    "fpr": fpr
                })

    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] F6 complete! Saved {len(df_out)} rows to {out_csv}")
    return df_out

if __name__ == "__main__":
    run_f6_subgroups(n_seeds=20)
