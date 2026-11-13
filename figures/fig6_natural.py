"""Fig 6: Real-World Natural Anomaly Dynamics across 108.87M Trips.
Panel (a): Spatio-temporal violation rate heatmap across 36 months (2021-2023) and NYC boroughs.
Panel (b): Downstream ML impact (% MAE change) after quarantining natural anomalies across boroughs.
Reads strictly from results/v2/e8_natural_anomalies_full.csv and results/v2/e8_natural_model_impact.csv.
Outputs to paper/figures/fig6_natural.pdf and figures/fig6_natural.pdf.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_FULL = os.path.join(ROOT, "results", "v2", "e8_natural_anomalies_full.csv")
CSV_IMPACT = os.path.join(ROOT, "results", "v2", "e8_natural_model_impact.csv")
OUT_DIR = os.path.join(ROOT, "paper", "figures")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def plot_fig6_natural():
    df_full = pd.read_csv(CSV_FULL)
    df_impact = pd.read_csv(CSV_IMPACT)

    # Global IEEE typography
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 8.5
    plt.rcParams["axes.labelsize"] = 9.0
    plt.rcParams["xtick.labelsize"] = 8.0
    plt.rcParams["ytick.labelsize"] = 8.0
    plt.rcParams["legend.fontsize"] = 8.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), dpi=300, gridspec_kw={"width_ratios": [1.4, 1.0]})

    # -------------------------------------------------------------
    # Panel (a): Spatio-Temporal Natural Anomaly Rate (Heatmap)
    # -------------------------------------------------------------
    # Aggregate across vendors to get total trips & violations per month x borough
    boroughs = ["Manhattan", "Queens", "Brooklyn", "Bronx", "Staten Island"]
    df_filtered = df_full[df_full["borough"].isin(boroughs)].copy()

    agg = df_filtered.groupby(["borough", "month"]).agg(
        total=("total_trips", "sum"),
        viol=("any_viol_count", "sum")
    ).reset_index()
    agg["viol_rate"] = (agg["viol"] / agg["total"]) * 100.0

    pivot = agg.pivot(index="borough", columns="month", values="viol_rate")
    pivot = pivot.reindex(boroughs)

    months = pivot.columns.tolist()
    matrix = pivot.values

    # Plot Heatmap using imshow with colorblind-safe sequential colormap
    im = ax1.imshow(matrix, aspect="auto", cmap="viridis", interpolation="nearest", vmin=0, vmax=60)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Violation Rate (%)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5)

    ax1.set_yticks(np.arange(len(boroughs)))
    ax1.set_yticklabels(boroughs)
    
    # Show every 6th month label on x-axis
    x_ticks = np.arange(0, len(months), 6)
    x_labels = [months[i] for i in x_ticks]
    ax1.set_xticks(x_ticks)
    ax1.set_xticklabels(x_labels, rotation=30, ha="right")
    ax1.set_xlabel("Observation Month (2021-2023)")
    ax1.set_title("(a) Spatio-Temporal Anomaly Rate (108.87M Rows)", fontsize=9.0, fontweight="bold")

    # -------------------------------------------------------------
    # Panel (b): Downstream Subgroup Degradation vs Improvement
    # -------------------------------------------------------------
    # Positive dmae_improvement_pct means MAE decreased (improved accuracy)
    # Negative means MAE increased (worse accuracy)
    order = ["ALL", "Manhattan", "Queens", "Brooklyn", "Bronx"]
    df_imp = df_impact.set_index("subgroup").reindex(order).reset_index()

    colors = ["#0072B2" if val >= 0 else "#D55E00" for val in df_imp["dmae_improvement_pct"]]
    bars = ax2.bar(
        df_imp["subgroup"], df_imp["dmae_improvement_pct"],
        color=colors, edgecolor="black", linewidth=0.8, width=0.55
    )

    ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_ylabel("MAE Improvement (%)", fontsize=9.0)
    ax2.set_title("(b) Post-Quarantine Downstream Impact", fontsize=9.0, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6, axis="y")

    # Direct value labels on bars
    for bar, val in zip(bars, df_imp["dmae_improvement_pct"]):
        y_pos = bar.get_height() + (0.8 if val >= 0 else -2.2)
        ax2.annotate(
            f"{val:+.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, y_pos),
            ha="center", va="bottom" if val >= 0 else "top",
            fontsize=7.5, fontweight="bold"
        )

    ax2.set_ylim(-20, 25)
    ax2.tick_params(axis="x", rotation=25)

    plt.tight_layout()

    out_paper = os.path.join(OUT_DIR, "fig6_natural.pdf")
    out_fig = os.path.join(FIG_DIR, "fig6_natural.pdf")
    plt.savefig(out_paper, bbox_inches="tight")
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()
    print(f"[SUCCESS] Fig 6 generated:\n -> {out_paper}\n -> {out_fig}")


if __name__ == "__main__":
    plot_fig6_natural()
