"""Fig 2: Detectability Frontier Benchmark.
Generates publication-quality vector PDF plotting empirical detection recall alongside
the theoretical analytic CDF P(c * X > U) across scale factors c in {1.05 to 100}.
Reads strictly from results/v2/e1_detectability_frontier.csv.
Outputs to paper/figures/fig2_frontier.pdf and figures/fig2_frontier.pdf.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "results", "v2", "e1_detectability_frontier.csv")
OUT_DIR = os.path.join(ROOT, "paper", "figures")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def plot_fig2_frontier():
    df = pd.read_csv(CSV_PATH)

    # Global IEEE styling
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 8.5
    plt.rcParams["axes.labelsize"] = 9.0
    plt.rcParams["xtick.labelsize"] = 8.0
    plt.rcParams["ytick.labelsize"] = 8.0
    plt.rcParams["legend.fontsize"] = 8.0

    # Colorblind-safe Okabe-Ito colors
    c_basic = "#0072B2"      # Blue
    c_stat = "#D55E00"       # Vermillion / Orange
    c_analytic = "#000000"   # Black dashed
    c_amz_stat = "#009E73"   # Green

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), dpi=300)

    # -------------------------------------------------------------
    # Panel (a): NYC TLC Mobility Unit Distance Multiplier Frontier
    # -------------------------------------------------------------
    tlc = df[df["domain"] == "NYC_TLC"].copy()
    scales_tlc = sorted(tlc["scale_factor_c"].unique())

    # Groupby scale & suite for median and 95% bootstrap / quantile CI
    grp = tlc.groupby(["suite", "scale_factor_c"])["recall"].agg(
        median="median",
        p025=lambda x: np.percentile(x, 2.5),
        p975=lambda x: np.percentile(x, 97.5)
    ).reset_index()

    # Analytic curve
    analytic_tlc = tlc.groupby("scale_factor_c")["analytic_prob"].mean().reset_index()

    # Plot Analytic CDF
    ax1.plot(
        analytic_tlc["scale_factor_c"], analytic_tlc["analytic_prob"],
        color=c_analytic, linestyle="--", linewidth=1.5, label="Analytic $P(c \\cdot X > 100)$"
    )

    # Plot Basic Suite
    b_data = grp[grp["suite"] == "basic"].sort_values("scale_factor_c")
    ax1.plot(
        b_data["scale_factor_c"], b_data["median"],
        color=c_basic, marker="o", markersize=4, linewidth=1.5, label="Basic Range (Empirical)"
    )
    ax1.fill_between(
        b_data["scale_factor_c"], b_data["p025"], b_data["p975"],
        color=c_basic, alpha=0.18
    )

    # Plot Statistical Suite
    s_data = grp[grp["suite"] == "statistical"].sort_values("scale_factor_c")
    ax1.plot(
        s_data["scale_factor_c"], s_data["median"],
        color=c_stat, marker="s", markersize=4, linewidth=1.5, label="Statistical Suite (Bivariate)"
    )
    ax1.fill_between(
        s_data["scale_factor_c"], s_data["p025"], s_data["p975"],
        color=c_stat, alpha=0.18
    )

    # Annotation for the Unit Shift Blindspot (c = 1.609)
    ax1.axvline(1.609, color="#666666", linestyle=":", linewidth=1.0)
    ax1.annotate(
        "mi $\\to$ km ($c=1.609$)\nBasic $\\approx$ 0% | Stat $\\approx$ 48%",
        xy=(1.609, 0.48), xytext=(2.6, 0.60),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
        fontsize=7.5, fontweight="semibold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF9E6", edgecolor="#D55E00", lw=0.8)
    )

    ax1.set_xscale("log")
    ax1.set_xlabel("Unit Distance Scale Factor $c$ (log scale)")
    ax1.set_ylabel("Detection Recall (True Positive Rate)")
    ax1.set_title("(a) NYC TLC: Unit Distance Frontier", fontsize=9.0, fontweight="bold")
    ax1.set_ylim(-0.02, 1.05)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)

    # -------------------------------------------------------------
    # Panel (b): Amazon Reviews Rating Shift & Scale Frontier
    # -------------------------------------------------------------
    amz = df[df["domain"] == "Amazon_Reviews"].copy()
    grp_amz = amz.groupby(["suite", "scale_factor_c"])["recall"].agg(
        median="median",
        p025=lambda x: np.percentile(x, 2.5),
        p975=lambda x: np.percentile(x, 97.5)
    ).reset_index()

    analytic_amz = amz.groupby("scale_factor_c")["analytic_prob"].mean().reset_index()

    # Plot Analytic curve
    ax2.plot(
        analytic_amz["scale_factor_c"], analytic_amz["analytic_prob"],
        color=c_analytic, linestyle="--", linewidth=1.5, label="Analytic $P(c \\cdot R \\notin [1, 5])$"
    )

    # Plot Basic Suite
    b_amz = grp_amz[grp_amz["suite"] == "basic"].sort_values("scale_factor_c")
    ax2.plot(
        b_amz["scale_factor_c"], b_amz["median"],
        color=c_basic, marker="o", markersize=4, linewidth=1.5, label="Basic Range (Empirical)"
    )
    ax2.fill_between(
        b_amz["scale_factor_c"], b_amz["p025"], b_amz["p975"],
        color=c_basic, alpha=0.18
    )

    # Plot Statistical Suite
    s_amz = grp_amz[grp_amz["suite"] == "statistical"].sort_values("scale_factor_c")
    ax2.plot(
        s_amz["scale_factor_c"], s_amz["median"],
        color=c_amz_stat, marker="^", markersize=4, linewidth=1.5, label="Statistical (Sentiment/Catalog)"
    )
    ax2.fill_between(
        s_amz["scale_factor_c"], s_amz["p025"], s_amz["p975"],
        color=c_amz_stat, alpha=0.18
    )

    # Annotation for subtle scale factor c=1.0 (rating inversion analogue within [1, 5])
    ax2.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0)
    ax2.annotate(
        "Subtle Scale / Inversion\nBasic: 0.0% | Stat: 65.6%",
        xy=(1.0, 0.65), xytext=(1.4, 0.40),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
        fontsize=7.5, fontweight="semibold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#E6F4EA", edgecolor="#009E73", lw=0.8)
    )

    ax2.set_xscale("log")
    ax2.set_xlabel("Rating Scale Factor $c$ (log scale)")
    ax2.set_ylabel("Detection Recall (True Positive Rate)")
    ax2.set_title("(b) Amazon Reviews: Rating Frontier", fontsize=9.0, fontweight="bold")
    ax2.set_ylim(-0.02, 1.05)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    plt.tight_layout(pad=0.5)
    p1 = os.path.join(OUT_DIR, "fig2_frontier.pdf")
    p2 = os.path.join(FIG_DIR, "fig2_frontier.pdf")
    plt.savefig(p1, format="pdf", bbox_inches="tight")
    plt.savefig(p2, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"[SUCCESS] Saved Fig 2 Detectability Frontier to {p1} and {p2}")


if __name__ == "__main__":
    plot_fig2_frontier()
