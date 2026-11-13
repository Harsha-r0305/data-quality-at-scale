"""E3: Subgroup Dose-Response Benchmark.
Evaluates downstream ML degradation across within-subgroup corruption rates:
{5%, 10%, 25%, 50%, 83%, 100%}.
Subgroups:
- NYC TLC: Queens, Queens (no airport/flat-fare), Manhattan, Brooklyn, Bronx.
- Amazon Reviews: GE, Whirlpool, Frigidaire, Samsung.
Outputs tidy CSV to results/v2/e3_subgroup_dose_response.csv.
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import load_files, add_borough, clean_baseline, make_features, TARGET
from amazon_common import (
    load_amazon_data,
    clean_baseline as clean_amazon_baseline,
    make_features as make_amazon_features,
    TARGET as AMAZON_TARGET,
    SUBGROUP_COL as AMAZON_SUBGROUP_COL
)
from amazon_inject_errors import inject_amazon_errors

# Airport zone IDs: JFK = 132, LaGuardia = 138
AIRPORT_ZONES = {132, 138}


def fit_and_eval_tlc(train_df, test_df, seed):
    """Train HistGradientBoostingRegressor and return predictions on test_df."""
    train_clean = train_df[train_df[TARGET].notna()].copy()
    m = make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingRegressor(max_iter=60, early_stopping=True, random_state=seed)
    )
    m.fit(make_features(train_clean), train_clean[TARGET])
    preds = m.predict(make_features(test_df))
    return preds


def fit_and_eval_amazon(train_df, test_df, seed):
    """Train HistGradientBoostingRegressor and return predictions on Amazon test_df."""
    train_clean = train_df[train_df[AMAZON_TARGET].notna()].copy()
    m = make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingRegressor(max_iter=40, early_stopping=True, random_state=seed)
    )
    m.fit(make_amazon_features(train_clean), train_clean[AMAZON_TARGET])
    preds = m.predict(make_amazon_features(test_df))
    return preds


def run_e3_doseresponse(n_seeds=20):
    print("=" * 80)
    print(f" [E3] RUNNING SUBGROUP DOSE-RESPONSE BENCHMARK ({n_seeds} SEEDS)")
    print("=" * 80)

    out_dir = os.path.join(ROOT, "results", "v2")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "e3_subgroup_dose_response.csv")

    dose_rates = [0.05, 0.10, 0.25, 0.50, 0.83, 1.00]
    records = []

    # -----------------------------------------------------------------
    # Part 1: NYC TLC Subgroup Dose-Response
    # -----------------------------------------------------------------
    print("\n--- Part 1: NYC TLC Borough Subgroups ---")
    tlc_file = os.path.join(ROOT, "data", "yellow_tripdata_2023-01.parquet")
    zones_file = os.path.join(ROOT, "data", "taxi_zone_lookup.csv")

    raw = add_borough(load_files([tlc_file], per_file=250000, seed=42), zones_file)
    if "RatecodeID" not in raw.columns:
        raw["RatecodeID"] = 1.0
    clean_pool = clean_baseline(raw).reset_index(drop=True)

    # Flag airport trips
    is_airport = (
        (clean_pool["RatecodeID"] == 2) |
        (clean_pool["PULocationID"].isin(AIRPORT_ZONES)) |
        (clean_pool["DOLocationID"].isin(AIRPORT_ZONES))
    )
    clean_pool["is_airport"] = is_airport

    tlc_subgroups = ["Queens", "Queens_no_airport", "Manhattan", "Brooklyn", "Bronx"]

    for seed in range(n_seeds):
        # Deterministic 100k sample for training, with separate stratified test set
        rng = np.random.default_rng(seed)
        
        # Test split: ensure adequate representation across boroughs
        test_parts = []
        for b in ["Manhattan", "Queens", "Brooklyn", "Bronx"]:
            b_pool = clean_pool[clean_pool["borough"] == b]
            n_take = min(1000, len(b_pool))
            test_parts.append(b_pool.sample(n=n_take, random_state=seed))
        test = pd.concat(test_parts).reset_index(drop=True)
        test_indices = set(test.index)

        # Remaining pool for training
        train_pool = clean_pool.drop(index=[t for t in test.index if t in clean_pool.index]).reset_index(drop=True)
        train_clean = train_pool.sample(n=min(80000, len(train_pool)), replace=True, random_state=seed).reset_index(drop=True)

        # Precompute clean baseline model
        base_preds = fit_and_eval_tlc(train_clean, test, seed)
        base_mae_all = float(mean_absolute_error(test[TARGET], base_preds))
        
        # Subgroup clean baselines
        subgroup_test_masks = {
            "Queens": test["borough"] == "Queens",
            "Queens_no_airport": (test["borough"] == "Queens") & (~test["is_airport"]),
            "Manhattan": test["borough"] == "Manhattan",
            "Brooklyn": test["borough"] == "Brooklyn",
            "Bronx": test["borough"] == "Bronx"
        }
        
        base_subgroup_maes = {}
        for sg, mask in subgroup_test_masks.items():
            if mask.sum() > 0:
                base_subgroup_maes[sg] = float(mean_absolute_error(test.loc[mask, TARGET], base_preds[mask]))
            else:
                base_subgroup_maes[sg] = np.nan

        # Iterate through subgroups and dose rates
        for sg in tlc_subgroups:
            # Training subgroup mask
            if sg == "Queens":
                train_sg_mask = train_clean["borough"] == "Queens"
            elif sg == "Queens_no_airport":
                train_sg_mask = (train_clean["borough"] == "Queens") & (~train_clean["is_airport"])
            elif sg == "Manhattan":
                train_sg_mask = train_clean["borough"] == "Manhattan"
            elif sg == "Brooklyn":
                train_sg_mask = train_clean["borough"] == "Brooklyn"
            elif sg == "Bronx":
                train_sg_mask = train_clean["borough"] == "Bronx"

            sg_indices = np.flatnonzero(train_sg_mask.values)
            n_sg = len(sg_indices)

            for rate in dose_rates:
                corrupted = train_clean.copy()
                corrupted["_inj"] = 0
                n_corrupt = int(n_sg * rate)
                
                if n_corrupt > 0:
                    corr_idx = rng.choice(sg_indices, size=n_corrupt, replace=False)
                    corrupted.loc[corr_idx, "trip_distance"] *= 1.609
                    corrupted.loc[corr_idx, "_inj"] = 1

                # Train model on corrupted data
                pred_corr = fit_and_eval_tlc(corrupted, test, seed)
                corr_mae_all = float(mean_absolute_error(test[TARGET], pred_corr))
                dmae_all = ((corr_mae_all - base_mae_all) / base_mae_all) * 100.0

                test_mask = subgroup_test_masks[sg]
                n_test_sg = int(test_mask.sum())
                if n_test_sg > 0:
                    corr_mae_sg = float(mean_absolute_error(test.loc[test_mask, TARGET], pred_corr[test_mask]))
                    base_mae_sg = base_subgroup_maes[sg]
                    dmae_sg = ((corr_mae_sg - base_mae_sg) / base_mae_sg) * 100.0 if base_mae_sg > 0 else 0.0
                else:
                    corr_mae_sg = np.nan
                    dmae_sg = np.nan

                records.append({
                    "domain": "NYC_TLC",
                    "seed": seed,
                    "subgroup": sg,
                    "dose_rate": rate,
                    "n_train_subgroup": n_sg,
                    "n_corrupted": n_corrupt,
                    "n_test_subgroup": n_test_sg,
                    "clean_mae_all": base_mae_all,
                    "corrupted_mae_all": corr_mae_all,
                    "dmae_all_pct": dmae_all,
                    "clean_mae_subgroup": base_subgroup_maes[sg],
                    "corrupted_mae_subgroup": corr_mae_sg,
                    "dmae_subgroup_pct": dmae_sg
                })

        if (seed + 1) % 5 == 0 or seed == 0:
            print(f" -> TLC dose-response seed {seed+1}/{n_seeds} completed.")

    # -----------------------------------------------------------------
    # Part 2: Amazon Reviews Subgroup Dose-Response
    # -----------------------------------------------------------------
    print("\n--- Part 2: Amazon Reviews Brand Subgroups ---")
    amz_rev = os.path.join(ROOT, "data", "amazon_reviews_appliances.parquet")
    amz_meta = os.path.join(ROOT, "data", "amazon_meta_appliances.parquet")
    df_amz = load_amazon_data(amz_rev, amz_meta, sample=50000, seed=42)
    clean_amz_pool = clean_amazon_baseline(df_amz).reset_index(drop=True)

    amazon_brands = ["GE", "Whirlpool", "Frigidaire", "Samsung"]

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        sample = clean_amz_pool.sample(35000, replace=True, random_state=seed).reset_index(drop=True)
        test = sample.sample(frac=0.2, random_state=seed)
        train_clean = sample.drop(test.index).reset_index(drop=True)
        test = test.reset_index(drop=True)

        base_preds = fit_and_eval_amazon(train_clean, test, seed)
        base_mae_all = float(mean_absolute_error(test[AMAZON_TARGET], base_preds))

        base_brand_maes = {}
        for brand in amazon_brands:
            b_mask = test[AMAZON_SUBGROUP_COL] == brand
            if b_mask.sum() > 0:
                base_brand_maes[brand] = float(mean_absolute_error(test.loc[b_mask, AMAZON_TARGET], base_preds[b_mask]))
            else:
                base_brand_maes[brand] = np.nan

        for brand in amazon_brands:
            train_b_mask = train_clean[AMAZON_SUBGROUP_COL] == brand
            brand_indices = np.flatnonzero(train_b_mask.values)
            n_brand = len(brand_indices)

            for rate in dose_rates:
                corrupted = train_clean.copy()
                corrupted["_inj"] = 0
                n_corrupt = int(n_brand * rate)

                if n_corrupt > 0:
                    corr_idx = rng.choice(brand_indices, size=n_corrupt, replace=False)
                    orig_ratings = corrupted.loc[corr_idx, "rating"].values
                    # Flip 5->1, 4->2, 2->4, 1->5, 3->3
                    new_ratings = 6.0 - orig_ratings
                    corrupted.loc[corr_idx, "rating"] = new_ratings
                    corrupted.loc[corr_idx, "_inj"] = (orig_ratings != new_ratings).astype(int)

                pred_corr = fit_and_eval_amazon(corrupted, test, seed)
                corr_mae_all = float(mean_absolute_error(test[AMAZON_TARGET], pred_corr))
                dmae_all = ((corr_mae_all - base_mae_all) / base_mae_all) * 100.0

                test_mask = test[AMAZON_SUBGROUP_COL] == brand
                n_test_brand = int(test_mask.sum())
                if n_test_brand > 0:
                    corr_mae_brand = float(mean_absolute_error(test.loc[test_mask, AMAZON_TARGET], pred_corr[test_mask]))
                    base_mae_brand = base_brand_maes[brand]
                    dmae_brand = ((corr_mae_brand - base_mae_brand) / base_mae_brand) * 100.0 if base_mae_brand > 0 else 0.0
                else:
                    corr_mae_brand = np.nan
                    dmae_brand = np.nan

                records.append({
                    "domain": "Amazon_Reviews",
                    "seed": seed,
                    "subgroup": brand,
                    "dose_rate": rate,
                    "n_train_subgroup": n_brand,
                    "n_corrupted": n_corrupt,
                    "n_test_subgroup": n_test_brand,
                    "clean_mae_all": base_mae_all,
                    "corrupted_mae_all": corr_mae_all,
                    "dmae_all_pct": dmae_all,
                    "clean_mae_subgroup": base_brand_maes[brand],
                    "corrupted_mae_subgroup": corr_mae_brand,
                    "dmae_subgroup_pct": dmae_brand
                })

        if (seed + 1) % 5 == 0 or seed == 0:
            print(f" -> Amazon dose-response seed {seed+1}/{n_seeds} completed.")

    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] E3 completed! Saved {len(df_out)} rows to {out_csv}")
    return df_out


if __name__ == "__main__":
    run_e3_doseresponse(n_seeds=20)
