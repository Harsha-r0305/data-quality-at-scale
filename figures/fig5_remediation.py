"""Fig 5: Remediation Strategy Pareto Frontier.
Plots Subgroup MAE (lower is better) vs. % Clean Rows Discarded (False Positive Cost, lower is better)
under controlled conditions across 8 remediation strategies:
1. Untreated
2. Batch Reject
3. Random Drop Control
4. Range Quarantine
5. Statistical Quarantine
6. Oracle Quarantine
7. Quarantine + Repair (Inversion: / 1.609)
8. Quarantine + Repair (Conditional Median Imputation)
Reads strictly from results/v2/e5_remediation_comparison.csv.
Outputs to paper/figures/fig5_remediation.pdf and figures/fig5_remediation.pdf.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "results", "v2", "e5_remediation_comparison.csv")
OUT_DIR = os.path.join(ROOT, "paper", "figures")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def plot_fig5_remediation():
    df = pd.read_csv(CSV_PATH)

    # Global IEEE typography
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 8.5
    plt.rcParams["axes.labelsize"] = 9.0
    plt.rcParams["xtick.labelsize"] = 8.0
    plt.rcParams["ytick.labelsize"] = 8.0
    plt.rcParams["legend.fontsize"] = 7.5

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=300)

    # Color & marker configuration for methods
    styles = {
        "Untreated": {"color": "#7f7f7f", "marker": "X", "label": "Untreated (Corrupted)"},
        "Batch_Reject": {"color": "#D55E00", "marker": "s", "label": "Batch Reject (All)"},
        "Random_Drop_Control": {"color": "#CC79A7", "marker": "v", "label": "Random Drop Control"},
        "Range_Quarantine": {"color": "#E69F00", "marker": "^", "label": "Range Quarantine"},
        "Statistical_Quarantine": {"color": "#0072B2", "marker": "o", "label": "Statistical Quarantine"},
        "Oracle_Quarantine": {"color": "#009E73", "marker": "*", "label": "Oracle Quarantine"},
        "Repair_Inversion": {"color": "#56B4E9", "marker": "D", "label": "Quarantine + Invert"},
        "Repair_Median_Impute": {"color": "#F0E442", "marker": "P", "label": "Quarantine + Impute"}
    }

    # -------------------------------------------------------------
    # Panel (a): Subgroup Queens Corruption (50% Within Queens)
    # -------------------------------------------------------------
    df_sg = df[df["scenario"] == "subgroup_queens"].copy()
    agg_sg = df_sg.groupby("remediation").agg(
        mae_med=("mae_queens", "median"),
        mae_p025=("mae_queens", lambda x: np.percentile(x, 2.5)),
        mae_p975=("mae_queens", lambda x: np.percentile(x, 97.5)),
        fp_med=("clean_discarded_pct", "median"),
        fp_p025=("clean_discarded_pct", lambda x: np.percentile(x, 2.5)),
        fp_p975=("clean_discarded_pct", lambda x: np.percentile(x, 97.5))
    ).reset_index()

    for _, row in agg_sg.iterrows():
        rem = row["remediation"]
        cfg = styles.get(rem, {"color": "black", "marker": "o", "label": rem})
        ax1.errorbar(
            row["fp_med"], row["mae_med"],
            xerr=[[row["fp_med"] - row["fp_p025"]], [row["fp_p975"] - row["fp_med"]]],
            yerr=[[row["mae_med"] - row["mae_p025"]], [row["mae_p975"] - row["mae_med"]]],
            fmt=cfg["marker"], color=cfg["color"], ecolor=cfg["color"],
            markersize=7, elinewidth=1.2, capsize=3, label=cfg["label"]
        )

    ax1.set_xlabel("Clean Rows Discarded (%) [False Positive Cost]")
    ax1.set_ylabel("Queens Subgroup MAE ($)")
    ax1.set_title("(a) Subgroup Corruption (Queens)", fontsize=9.0, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # -------------------------------------------------------------
    # Panel (b): Uniform Dataset Corruption (10% Uniform)
    # -------------------------------------------------------------
    df_uni = df[df["scenario"] == "uniform_all"].copy()
    agg_uni = df_uni.groupby("remediation").agg(
        mae_med=("mae_all", "median"),
        mae_p025=("mae_all", lambda x: np.percentile(x, 2.5)),
        mae_p975=("mae_all", lambda x: np.percentile(x, 97.5)),
        fp_med=("clean_discarded_pct", "median"),
        fp_p025=("clean_discarded_pct", lambda x: np.percentile(x, 2.5)),
        fp_p975=("clean_discarded_pct", lambda x: np.percentile(x, 97.5))
    ).reset_index()

    for _, row in agg_uni.iterrows():
        rem = row["remediation"]
        cfg = styles.get(rem, {"color": "black", "marker": "o", "label": rem})
        ax2.errorbar(
            row["fp_med"], row["mae_med"],
            xerr=[[row["fp_med"] - row["fp_p025"]], [row["fp_p975"] - row["fp_med"]]],
            yerr=[[row["mae_med"] - row["mae_p025"]], [row["mae_p975"] - row["mae_med"]]],
            fmt=cfg["marker"], color=cfg["color"], ecolor=cfg["color"],
            markersize=7, elinewidth=1.2, capsize=3
        )

    ax2.set_xlabel("Clean Rows Discarded (%) [False Positive Cost]")
    ax2.set_ylabel("Overall Dataset MAE ($)")
    ax2.set_title("(b) Uniform Dataset Corruption (10%)", fontsize=9.0, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)

    # Single unified legend placed outside / below or inside Panel (a)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=4, frameon=True)

    plt.tight_layout(rect=[0, 0.12, 1, 1])

    out_paper = os.path.join(OUT_DIR, "fig5_remediation.pdf")
    out_fig = os.path.join(FIG_DIR, "fig5_remediation.pdf")
    plt.savefig(out_paper, bbox_inches="tight")
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()
    print(f"[SUCCESS] Fig 5 generated:\n -> {out_paper}\n -> {out_fig}")


if __name__ == "__main__":
    plot_fig5_remediation()
