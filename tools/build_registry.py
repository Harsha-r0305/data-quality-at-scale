"""Builds results/v2/registry.json mapping every paper metric to its source CSV file,
number of seeds, and exact statistical aggregation (median, 95% CI, or mean +/- std).
Guarantees zero-fabrication traceability.
"""
import json
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results", "v2")


def build_registry():
    registry = {}

    def ci(arr):
        clean = arr.dropna()
        if len(clean) == 0:
            return (np.nan, np.nan)
        return (float(np.percentile(clean, 2.5)), float(np.percentile(clean, 97.5)))

    # -------------------------------------------------------------
    # E1: Detectability Frontier
    # -------------------------------------------------------------
    f_e1 = os.path.join(RES_DIR, "e1_detectability_frontier.csv")
    if os.path.exists(f_e1):
        df_e1 = pd.read_csv(f_e1)
        # Basic range check on unit_distance c=1.609
        b_1609 = df_e1[(df_e1["domain"] == "NYC_TLC") & (df_e1["suite"] == "basic") & (df_e1["scale_factor_c"] == 1.609)]
        rec_b_1609 = b_1609["recall"].median()
        ci_b = ci(b_1609["recall"])
        analytic_p = b_1609["analytic_prob"].mean()

        registry["e1_tlc_basic_range_recall_c1609"] = {
            "value": round(float(rec_b_1609), 4),
            "formatted": f"{rec_b_1609*100:.1f}%",
            "ci_95": [round(ci_b[0], 4), round(ci_b[1], 4)],
            "source_file": "results/v2/e1_detectability_frontier.csv",
            "stat": "median [95% CI]",
            "n_seeds": len(b_1609)
        }
        registry["e1_tlc_analytic_prob_c1609"] = {
            "value": float(analytic_p),
            "formatted": f"{analytic_p:.6f}",
            "source_file": "results/v2/e1_detectability_frontier.csv",
            "stat": "exact theoretical CDF P(1.609*X > 100)"
        }

        # Statistical tariff check on unit_distance c=1.609
        s_1609 = df_e1[(df_e1["domain"] == "NYC_TLC") & (df_e1["suite"] == "statistical") & (df_e1["scale_factor_c"] == 1.609)]
        rec_s_1609 = s_1609["recall"].median()
        ci_s = ci(s_1609["recall"])
        registry["e1_tlc_stat_tariff_recall_c1609"] = {
            "value": round(float(rec_s_1609), 4),
            "formatted": f"{rec_s_1609*100:.1f}%",
            "ci_95": [round(ci_s[0], 4), round(ci_s[1], 4)],
            "source_file": "results/v2/e1_detectability_frontier.csv",
            "stat": "median [95% CI]",
            "n_seeds": len(s_1609)
        }

    # -------------------------------------------------------------
    # E2: Stronger Baselines
    # -------------------------------------------------------------
    f_e2 = os.path.join(RES_DIR, "e2_stronger_baselines.csv")
    if os.path.exists(f_e2):
        df_e2 = pd.read_csv(f_e2)
        modes = df_e2["corruption_mode"].unique()
        methods = df_e2["method"].unique()
        for b in methods:
            for m in modes:
                sub = df_e2[(df_e2["method"] == b) & (df_e2["corruption_mode"] == m)]
                if len(sub) > 0:
                    med_rec = sub["recall"].median()
                    med_prec = sub["precision"].median()
                    med_fpr = sub["fpr"].median()
                    registry[f"e2_{b}_{m}_recall"] = {
                        "value": round(float(med_rec), 4),
                        "formatted": f"{med_rec*100:.1f}%",
                        "source_file": "results/v2/e2_stronger_baselines.csv",
                        "n_seeds": len(sub)
                    }
                    registry[f"e2_{b}_{m}_precision"] = {
                        "value": round(float(med_prec), 4) if not np.isnan(med_prec) else None,
                        "formatted": f"{med_prec*100:.1f}%" if not np.isnan(med_prec) else "n/a",
                        "source_file": "results/v2/e2_stronger_baselines.csv",
                        "n_seeds": len(sub)
                    }
                    registry[f"e2_{b}_{m}_fpr"] = {
                        "value": round(float(med_fpr), 4),
                        "formatted": f"{med_fpr*100:.2f}%",
                        "source_file": "results/v2/e2_stronger_baselines.csv",
                        "n_seeds": len(sub)
                    }

    # -------------------------------------------------------------
    # E3: Subgroup Dose-Response
    # -------------------------------------------------------------
    f_e3 = os.path.join(RES_DIR, "e3_subgroup_dose_response.csv")
    if os.path.exists(f_e3):
        df_e3 = pd.read_csv(f_e3)
        for sg in ["Queens", "Queens_no_airport", "Manhattan", "Brooklyn", "Bronx"]:
            sub = df_e3[(df_e3["domain"] == "NYC_TLC") & (df_e3["subgroup"] == sg) & (df_e3["dose_rate"] == 1.0)]
            if len(sub) > 0:
                med_dmae = sub["dmae_subgroup_pct"].median()
                ci_dmae = ci(sub["dmae_subgroup_pct"])
                registry[f"e3_tlc_{sg}_dmae_pct_dose100"] = {
                    "value": round(float(med_dmae), 2),
                    "formatted": f"{med_dmae:+.1f}%",
                    "ci_95": [round(ci_dmae[0], 2), round(ci_dmae[1], 2)],
                    "source_file": "results/v2/e3_subgroup_dose_response.csv",
                    "n_seeds": len(sub)
                }

        for brand in ["GE", "Whirlpool", "Frigidaire", "Samsung"]:
            sub = df_e3[(df_e3["domain"] == "Amazon_Reviews") & (df_e3["subgroup"] == brand) & (df_e3["dose_rate"] == 1.0)]
            if len(sub) > 0:
                med_dmae = sub["dmae_subgroup_pct"].median()
                ci_dmae = ci(sub["dmae_subgroup_pct"])
                registry[f"e3_amz_{brand}_dmae_pct_dose100"] = {
                    "value": round(float(med_dmae), 2) if not np.isnan(med_dmae) else None,
                    "formatted": f"{med_dmae:+.1f}%" if not np.isnan(med_dmae) else "n/a",
                    "ci_95": [round(ci_dmae[0], 2), round(ci_dmae[1], 2)] if not np.isnan(ci_dmae[0]) else None,
                    "source_file": "results/v2/e3_subgroup_dose_response.csv",
                    "n_seeds": len(sub)
                }

    # -------------------------------------------------------------
    # E5: Remediation Strategy Comparison
    # -------------------------------------------------------------
    f_e5 = os.path.join(RES_DIR, "e5_remediation_comparison.csv")
    if os.path.exists(f_e5):
        df_e5 = pd.read_csv(f_e5)
        for scen in ["subgroup_queens", "uniform_all"]:
            sub_scen = df_e5[df_e5["scenario"] == scen]
            for rem in sub_scen["remediation"].unique():
                sub = sub_scen[sub_scen["remediation"] == rem]
                mae_col = "mae_queens" if scen == "subgroup_queens" else "mae_all"
                med_mae = sub[mae_col].median()
                med_fp = sub["clean_discarded_pct"].median()
                med_fn = sub["corrupt_retained_pct"].median()
                registry[f"e5_{scen}_{rem}_mae"] = {
                    "value": round(float(med_mae), 3),
                    "formatted": f"${med_mae:.3f}",
                    "source_file": "results/v2/e5_remediation_comparison.csv",
                    "n_seeds": len(sub)
                }
                registry[f"e5_{scen}_{rem}_clean_discarded_pct"] = {
                    "value": round(float(med_fp), 2),
                    "formatted": f"{med_fp:.1f}%",
                    "source_file": "results/v2/e5_remediation_comparison.csv",
                    "n_seeds": len(sub)
                }
                registry[f"e5_{scen}_{rem}_corrupt_retained_pct"] = {
                    "value": round(float(med_fn), 2),
                    "formatted": f"{med_fn:.1f}%",
                    "source_file": "results/v2/e5_remediation_comparison.csv",
                    "n_seeds": len(sub)
                }

    # -------------------------------------------------------------
    # E6: Scaling Benchmarks
    # -------------------------------------------------------------
    f_e6 = os.path.join(RES_DIR, "e6_scaling_benchmarks.csv")
    if os.path.exists(f_e6):
        df_e6 = pd.read_csv(f_e6)
        scales = df_e6["scale_target"].unique()
        for sc in scales:
            sub = df_e6[df_e6["scale_target"] == sc]
            med_val_tp = sub["val_throughput_rows_sec"].median()
            med_train_tp = sub["train_throughput_rows_sec"].median()
            med_mae = sub["test_mae_all"].median()
            sc_str = f"{int(sc/1e6)}M" if sc >= 1e6 else f"{int(sc/1e3)}k"
            if sc == 108_870_632:
                sc_str = "108.87M"

            registry[f"e6_scale_{sc_str}_val_throughput"] = {
                "value": round(float(med_val_tp), 1),
                "formatted": f"{med_val_tp:,.0f} rows/s",
                "source_file": "results/v2/e6_scaling_benchmarks.csv",
                "n_seeds": len(sub)
            }
            registry[f"e6_scale_{sc_str}_train_throughput"] = {
                "value": round(float(med_train_tp), 1),
                "formatted": f"{med_train_tp:,.0f} rows/s",
                "source_file": "results/v2/e6_scaling_benchmarks.csv",
                "n_seeds": len(sub)
            }
            registry[f"e6_scale_{sc_str}_test_mae"] = {
                "value": round(float(med_mae), 4),
                "formatted": f"${med_mae:.4f}",
                "source_file": "results/v2/e6_scaling_benchmarks.csv",
                "n_seeds": len(sub)
            }

    # -------------------------------------------------------------
    # E7: Engine Fairness & Duplicate Leakage
    # -------------------------------------------------------------
    f_e7_eng = os.path.join(RES_DIR, "e7_engine_comparison.csv")
    if os.path.exists(f_e7_eng):
        df_e7 = pd.read_csv(f_e7_eng)
        for _, row in df_e7.iterrows():
            eng = row["engine"]
            mode = row["mode"]
            scale = int(row["scale_n"])
            tp = row["throughput_rows_sec"]
            mem = row["peak_memory_mb"]
            speedup = row["speedup_vs_ge"]
            registry[f"e7_engine_{eng}_{scale}_{mode}_throughput"] = {
                "value": round(float(tp), 1),
                "formatted": f"{tp:,.0f} rows/s",
                "source_file": "results/v2/e7_engine_comparison.csv"
            }
            registry[f"e7_engine_{eng}_{scale}_{mode}_memory"] = {
                "value": round(float(mem), 2),
                "formatted": f"{mem:.2f} MB",
                "source_file": "results/v2/e7_engine_comparison.csv"
            }
            registry[f"e7_engine_{eng}_{scale}_{mode}_speedup"] = {
                "value": round(float(speedup), 2),
                "formatted": f"{speedup:.2f}x",
                "source_file": "results/v2/e7_engine_comparison.csv"
            }

    f_e7_dup = os.path.join(RES_DIR, "e7_duplicate_leakage.csv")
    if os.path.exists(f_e7_dup):
        df_dup = pd.read_csv(f_e7_dup)
        for _, row in df_dup.iterrows():
            sz = int(row["chunk_size"])
            leak = row["leakage_rate_pct"]
            rec = row["detection_recall_pct"]
            registry[f"e7_dup_leakage_chunk_{sz}"] = {
                "value": round(float(leak), 2),
                "formatted": f"{leak:.1f}%",
                "source_file": "results/v2/e7_duplicate_leakage.csv"
            }
            registry[f"e7_dup_recall_chunk_{sz}"] = {
                "value": round(float(rec), 2),
                "formatted": f"{rec:.1f}%",
                "source_file": "results/v2/e7_duplicate_leakage.csv"
            }

    # -------------------------------------------------------------
    # E8: Natural Anomalies & Model Impact
    # -------------------------------------------------------------
    f_e8_imp = os.path.join(RES_DIR, "e8_natural_model_impact.csv")
    if os.path.exists(f_e8_imp):
        df_imp = pd.read_csv(f_e8_imp)
        for _, row in df_imp.iterrows():
            sg = row["subgroup"]
            imp = row["dmae_improvement_pct"]
            registry[f"e8_natural_improvement_{sg}"] = {
                "value": round(float(imp), 2),
                "formatted": f"{imp:+.1f}%",
                "source_file": "results/v2/e8_natural_model_impact.csv"
            }

    f_e8_ov = os.path.join(RES_DIR, "e8_natural_overlap.csv")
    if os.path.exists(f_e8_ov):
        df_ov = pd.read_csv(f_e8_ov)
        for _, row in df_ov.iterrows():
            cat = str(row["violation_count_category"])
            pct = row["pct_of_all_108M_rows"]
            registry[f"e8_natural_overlap_cat_{cat}_pct"] = {
                "value": round(float(pct), 4),
                "formatted": f"{pct:.2f}%",
                "source_file": "results/v2/e8_natural_overlap.csv"
            }

    # -------------------------------------------------------------
    # E4: Alarm Gap (when ready)
    # -------------------------------------------------------------
    f_e4 = os.path.join(RES_DIR, "e4_alarm_gap_grid.csv")
    if os.path.exists(f_e4):
        df_e4 = pd.read_csv(f_e4)
        agg_e4 = df_e4.groupby(["subgroup_share", "within_subgroup_corruption_rate"]).agg(
            dmae_all=("dmae_all_pct", "median"),
            dmae_sg=("dmae_subgroup_pct", "median"),
            alarm_gap=("is_alarm_gap", lambda x: np.mean(x) >= 0.5)
        ).reset_index()

        gap_cells = agg_e4[agg_e4["alarm_gap"]]
        registry["e4_total_grid_cells"] = len(agg_e4)
        registry["e4_alarm_gap_cells"] = len(gap_cells)

        # Silent boundary: maximum subgroup dMAE where citywide dMAE < 5%
        silent_cells = agg_e4[agg_e4["dmae_all"] < 5.0]
        if len(silent_cells) > 0:
            max_silent_sg = silent_cells["dmae_sg"].max()
            registry["e4_max_subgroup_dmae_under_silent_global"] = {
                "value": round(float(max_silent_sg), 2),
                "formatted": f"+{max_silent_sg:.1f}%",
                "source_file": "results/v2/e4_alarm_gap_grid.csv",
                "stat": "max median subgroup dMAE where global dMAE < 5%"
            }

        # Subgroup share = 0.098 (natural Queens share ~9.8%) at 50% within-subgroup corruption
        q_50 = df_e4[(df_e4["subgroup_share"] == 0.098) & (df_e4["within_subgroup_corruption_rate"] == 0.50)]
        if len(q_50) > 0:
            med_all_50 = q_50["dmae_all_pct"].median()
            ci_all_50 = ci(q_50["dmae_all_pct"])
            med_sg_50 = q_50["dmae_subgroup_pct"].median()
            ci_sg_50 = ci(q_50["dmae_subgroup_pct"])
            registry["e4_share098_corr50_global_dmae"] = {
                "value": round(float(med_all_50), 2),
                "formatted": f"+{med_all_50:.1f}%",
                "ci_95": [round(ci_all_50[0], 2), round(ci_all_50[1], 2)],
                "source_file": "results/v2/e4_alarm_gap_grid.csv",
                "n_seeds": len(q_50)
            }
            registry["e4_share098_corr50_subgroup_dmae"] = {
                "value": round(float(med_sg_50), 2),
                "formatted": f"+{med_sg_50:.1f}%",
                "ci_95": [round(ci_sg_50[0], 2), round(ci_sg_50[1], 2)],
                "source_file": "results/v2/e4_alarm_gap_grid.csv",
                "n_seeds": len(q_50)
            }

    # Save registry to results/v2/registry.json
    out_json = os.path.join(RES_DIR, "registry.json")
    with open(out_json, "w") as f:
        json.dump(registry, f, indent=2)

    print(f"[SUCCESS] Registry built with {len(registry)} tracked numbers at:\n -> {out_json}")
    return registry


if __name__ == "__main__":
    build_registry()
