"""Fig 3: Subgroup Dose-Response Benchmark.
Panel (a): NYC TLC Borough Subgroups (Queens, Queens [no airport], Manhattan, Brooklyn, Bronx)
           and Citywide dMAE across within-subgroup corruption rates {5% to 100%}.
Panel (b): Amazon Reviews Brands (GE, Whirlpool, Frigidaire, Samsung) and Catalog-wide dMAE.
Displays empirical median and 95% bootstrap / percentile confidence interval bands across 20 seeds.
Reads strictly from results/v2/e3_subgroup_dose_response.csv.
Outputs to paper/figures/fig3_doseresponse.pdf and figures/fig3_doseresponse.pdf.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "results", "v2", "e3_subgroup_dose_response.csv")
OUT_DIR = os.path.join(ROOT, "paper", "figures")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def plot_fig3_doseresponse():
    df = pd.read_csv(CSV_PATH)

    # Global IEEE typography
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 8.5
    plt.rcParams["axes.labelsize"] = 9.0
    plt.rcParams["xtick.labelsize"] = 8.0
    plt.rcParams["ytick.labelsize"] = 8.0
    plt.rcParams["legend.fontsize"] = 7.5

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=300)

    # -------------------------------------------------------------
    # Panel (a): NYC TLC Boroughs
    # -------------------------------------------------------------
    tlc = df[df["domain"] == "NYC_TLC"].copy()

    # Borough styling
    tlc_styles = {
        "Queens": {"color": "#D55E00", "marker": "o", "label": "Queens (All)", "ls": "-"},
        "Queens_no_airport": {"color": "#E69F00", "marker": "s", "label": "Queens (Excl. Airport)", "ls": "--"},
        "Manhattan": {"color": "#0072B2", "marker": "^", "label": "Manhattan", "ls": "-"},
        "Brooklyn": {"color": "#009E73", "marker": "D", "label": "Brooklyn", "ls": "-"},
        "Bronx": {"color": "#CC79A7", "marker": "v", "label": "Bronx", "ls": "-"}
    }

    rates = sorted(tlc["dose_rate"].unique())
    rate_pct = [r * 100 for r in rates]

    for sg, cfg in tlc_styles.items():
        sub = tlc[tlc["subgroup"] == sg]
        agg = sub.groupby("dose_rate")["dmae_subgroup_pct"].agg(
            med="median",
            p025=lambda x: np.percentile(x, 2.5),
            p975=lambda x: np.percentile(x, 97.5)
        ).reindex(rates)

        ax1.plot(rate_pct, agg["med"], marker=cfg["marker"], color=cfg["color"],
                 linestyle=cfg["ls"], linewidth=1.5, markersize=5, label=cfg["label"])
        ax1.fill_between(rate_pct, agg["p025"], agg["p975"], color=cfg["color"], alpha=0.15)

    # Plot citywide dMAE for Queens corruption as reference
    q_sub = tlc[tlc["subgroup"] == "Queens"]
    agg_all = q_sub.groupby("dose_rate")["dmae_all_pct"].agg(med="median").reindex(rates)
    ax1.plot(rate_pct, agg_all["med"], color="black", linestyle=":", linewidth=1.5, label="Citywide $\\Delta$MAE (Queens Inj)")

    ax1.set_xlabel("Within-Subgroup Corruption Rate (%)")
    ax1.set_ylabel("Subgroup $\\Delta$MAE (%)")
    ax1.set_title("(a) Urban Mobility: NYC TLC Boroughs", fontsize=9.0, fontweight="bold")
    ax1.set_xlim(0, 105)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", frameon=True)

    # -------------------------------------------------------------
    # Panel (b): Amazon Reviews Brands
    # -------------------------------------------------------------
    amz = df[df["domain"] == "Amazon_Reviews"].copy()

    amz_styles = {
        "GE": {"color": "#D55E00", "marker": "o", "label": "GE", "ls": "-"},
        "Whirlpool": {"color": "#0072B2", "marker": "s", "label": "Whirlpool", "ls": "-"},
        "Frigidaire": {"color": "#009E73", "marker": "^", "label": "Frigidaire", "ls": "-"},
        "Samsung": {"color": "#CC79A7", "marker": "D", "label": "Samsung", "ls": "-"}
    }

    rates_amz = sorted(amz["dose_rate"].unique())
    rate_amz_pct = [r * 100 for r in rates_amz]

    for brand, cfg in amz_styles.items():
        sub = amz[amz["subgroup"] == brand]
        agg = sub.groupby("dose_rate")["dmae_subgroup_pct"].agg(
            med="median",
            p025=lambda x: np.percentile(x, 2.5),
            p975=lambda x: np.percentile(x, 97.5)
        ).reindex(rates_amz)

        ax2.plot(rate_amz_pct, agg["med"], marker=cfg["marker"], color=cfg["color"],
                 linestyle=cfg["ls"], linewidth=1.5, markersize=5, label=cfg["label"])
        ax2.fill_between(rate_amz_pct, agg["p025"], agg["p975"], color=cfg["color"], alpha=0.15)

    # Plot catalog-wide dMAE for GE corruption as reference
    ge_sub = amz[amz["subgroup"] == "GE"]
    agg_amz_all = ge_sub.groupby("dose_rate")["dmae_all_pct"].agg(med="median").reindex(rates_amz)
    ax2.plot(rate_amz_pct, agg_amz_all["med"], color="black", linestyle=":", linewidth=1.5, label="Catalog $\\Delta$MAE (GE Inj)")

    ax2.set_xlabel("Within-Subgroup Corruption Rate (%)")
    ax2.set_ylabel("Subgroup $\\Delta$MAE (%)")
    ax2.set_title("(b) E-Commerce: Amazon Reviews Brands", fontsize=9.0, fontweight="bold")
    ax2.set_xlim(0, 105)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()

    out_paper = os.path.join(OUT_DIR, "fig3_doseresponse.pdf")
    out_fig = os.path.join(FIG_DIR, "fig3_doseresponse.pdf")
    plt.savefig(out_paper, bbox_inches="tight")
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()
    print(f"[SUCCESS] Fig 3 generated:\n -> {out_paper}\n -> {out_fig}")


if __name__ == "__main__":
    plot_fig3_doseresponse()
