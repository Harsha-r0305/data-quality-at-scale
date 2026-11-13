"""Fig 4: Alarm-Gap Analysis Benchmark.
Panel (a): Global Citywide dMAE (%) across Subgroup Share x Within-Subgroup Corruption Rate,
           with contour at +5% alert threshold.
Panel (b): Queens Subgroup dMAE (%) across the same grid, marking the critical "Alarm Gap" regime
           (Subgroup dMAE >= 20% while Global dMAE < 5%).
Reads strictly from results/v2/e4_alarm_gap_grid.csv.
Outputs to paper/figures/fig4_alarmgap.pdf and figures/fig4_alarmgap.pdf.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "results", "v2", "e4_alarm_gap_grid.csv")
OUT_DIR = os.path.join(ROOT, "paper", "figures")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def plot_fig4_alarmgap():
    df = pd.read_csv(CSV_PATH)

    # Global IEEE typography
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 8.5
    plt.rcParams["axes.labelsize"] = 9.0
    plt.rcParams["xtick.labelsize"] = 8.0
    plt.rcParams["ytick.labelsize"] = 8.0
    plt.rcParams["legend.fontsize"] = 8.0

    # Aggregate over 20 seeds (median)
    agg = df.groupby(["subgroup_share", "within_subgroup_corruption_rate"]).agg(
        dmae_all=("dmae_all_pct", "median"),
        dmae_sg=("dmae_subgroup_pct", "median"),
        alarm_gap=("is_alarm_gap", lambda x: np.mean(x) >= 0.5)
    ).reset_index()

    shares = sorted(agg["subgroup_share"].unique())
    rates = sorted(agg["within_subgroup_corruption_rate"].unique())

    pivot_all = agg.pivot(index="subgroup_share", columns="within_subgroup_corruption_rate", values="dmae_all").reindex(shares)
    pivot_sg = agg.pivot(index="subgroup_share", columns="within_subgroup_corruption_rate", values="dmae_sg").reindex(shares)
    pivot_gap = agg.pivot(index="subgroup_share", columns="within_subgroup_corruption_rate", values="alarm_gap").reindex(shares)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), dpi=300)

    # -------------------------------------------------------------
    # Panel (a): Citywide dMAE (%)
    # -------------------------------------------------------------
    im1 = ax1.imshow(
        pivot_all.values, aspect="auto", cmap="Blues",
        origin="lower", interpolation="nearest", vmin=0, vmax=25
    )
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("Global $\\Delta$MAE (%)", fontsize=8.5)
    cbar1.ax.tick_params(labelsize=7.5)

    ax1.set_xticks(np.arange(len(rates)))
    ax1.set_xticklabels([f"{int(r*100)}%" for r in rates], rotation=30)
    ax1.set_yticks(np.arange(len(shares)))
    ax1.set_yticklabels([f"{s*100:.1f}%" for s in shares])
    ax1.set_xlabel("Within-Subgroup Corruption Rate")
    ax1.set_ylabel("Subgroup Volume Share")
    ax1.set_title("(a) Global Citywide $\\Delta$MAE (%)", fontsize=9.0, fontweight="bold")

    # Annotate values and mark >= 5% contour boundary
    for i in range(len(shares)):
        for j in range(len(rates)):
            val = pivot_all.values[i, j]
            txt_color = "white" if val > 12 else "black"
            ax1.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=6.8, color=txt_color)

    # -------------------------------------------------------------
    # Panel (b): Queens Subgroup dMAE (%) with Alarm Gap Overlay
    # -------------------------------------------------------------
    im2 = ax2.imshow(
        pivot_sg.values, aspect="auto", cmap="Oranges",
        origin="lower", interpolation="nearest", vmin=0, vmax=60
    )
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("Subgroup $\\Delta$MAE (%)", fontsize=8.5)
    cbar2.ax.tick_params(labelsize=7.5)

    ax2.set_xticks(np.arange(len(rates)))
    ax2.set_xticklabels([f"{int(r*100)}%" for r in rates], rotation=30)
    ax2.set_yticks(np.arange(len(shares)))
    ax2.set_yticklabels([f"{s*100:.1f}%" for s in shares])
    ax2.set_xlabel("Within-Subgroup Corruption Rate")
    ax2.set_ylabel("Subgroup Volume Share")
    ax2.set_title("(b) Queens Subgroup $\\Delta$MAE (Alarm Gap)", fontsize=9.0, fontweight="bold")

    # Annotate values and highlight Alarm Gap cells
    for i in range(len(shares)):
        for j in range(len(rates)):
            val = pivot_sg.values[i, j]
            is_gap = pivot_gap.values[i, j]
            txt_color = "white" if val > 30 else "black"
            
            if is_gap:
                # Add bold red/vermillion border box around alarm gap cells
                rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False,
                                     edgecolor="#D55E00", linewidth=2.0, linestyle="--")
                ax2.add_patch(rect)
                ax2.text(j, i, f"{val:.1f}%\n[GAP]", ha="center", va="center",
                         fontsize=6.2, fontweight="bold", color="#7A0000")
            else:
                ax2.text(j, i, f"{val:.1f}%", ha="center", va="center",
                         fontsize=6.8, color=txt_color)

    plt.tight_layout()

    out_paper = os.path.join(OUT_DIR, "fig4_alarmgap.pdf")
    out_fig = os.path.join(FIG_DIR, "fig4_alarmgap.pdf")
    plt.savefig(out_paper, bbox_inches="tight")
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()
    print(f"[SUCCESS] Fig 4 generated:\n -> {out_paper}\n -> {out_fig}")


if __name__ == "__main__":
    plot_fig4_alarmgap()
