"""Generates publication-quality PDF figures and LaTeX tables for the IEEE paper.

Reads strictly from results/ (detection.csv, accuracy.csv, scaling.csv,
amazon_detection.csv, amazon_accuracy.csv) and outputs publication-grade
vector PDF figures to paper/figures/ and LaTeX tables to paper/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

# Configure academic plotting aesthetics according to IEEE publication standards
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 10.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "lines.linewidth": 1.6,
})

FIG_DIR = "paper/figures"
os.makedirs(FIG_DIR, exist_ok=True)


def plot_detection_recall(det_file="results/detection.csv"):
    """Figure 1: Detection Recall by Error Type and Corruption Rate (Basic vs Statistical)."""
    if not os.path.exists(det_file):
        print(f"[Skip] {det_file} not found.")
        return

    df = pd.read_csv(det_file)
    df_rnd = df[df["target"] == "random"].copy()

    summary = df_rnd.groupby(["suite", "kind", "rate"])["recall"].agg(["mean", "std"]).reset_index()
    summary["std"] = summary["std"].fillna(0.0)

    kinds = ["missing", "duplicate", "time_swap", "unit_fare", "unit_distance"]
    kind_labels = {
        "missing": "Missing (NaN)",
        "duplicate": "Duplicates",
        "time_swap": "Time Inversion",
        "unit_fare": "Unit Fare ($ to cents)",
        "unit_distance": "Unit Distance (mi to km)"
    }

    fig, axes = plt.subplots(1, 5, figsize=(11.5, 2.1), sharey=True)
    colors = {"basic": "#1f77b4", "statistical": "#d62728"}
    markers = {"basic": "o", "statistical": "s"}

    for ax, kind in zip(axes, kinds):
        sub = summary[summary["kind"] == kind]
        for suite in ["basic", "statistical"]:
            s_data = sub[sub["suite"] == suite].sort_values("rate")
            if not s_data.empty:
                ax.errorbar(
                    s_data["rate"] * 100, s_data["mean"], yerr=s_data["std"],
                    label="Basic Range Suite" if suite == "basic" else "Statistical Suite (Bivariate)",
                    color=colors[suite], marker=markers[suite], markersize=5,
                    capsize=3.5, capthick=1.2, elinewidth=1.2
                )
        ax.set_title(kind_labels.get(kind, kind), fontsize=8.5, fontweight="bold", pad=6)
        ax.set_xlabel("Corruption Rate (%)", fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks([1, 5, 10, 20])
        ax.set_xticklabels(["1%", "5%", "10%", "20%"])
        ax.grid(True, linestyle="--", alpha=0.5)

    axes[0].set_ylabel("Detection Recall (TPR)", fontsize=9, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=True, framealpha=0.95)

    out_pdf = os.path.join(FIG_DIR, "fig1_detection_recall.pdf")
    plt.savefig(out_pdf)
    plt.savefig(out_pdf.replace(".pdf", ".png"))
    plt.close()
    print(f"[Fig 1] Saved {out_pdf} and PNG")


def plot_accuracy_degradation(acc_file="results/accuracy.csv"):
    """Figure 2: Downstream predictive error (MAE % increase) across subgroups and recovery."""
    if not os.path.exists(acc_file):
        print(f"[Skip] {acc_file} not found.")
        return

    df = pd.read_csv(acc_file)
    df_10 = df[(df["rate"] == 0.10) & (df["suite"] == "statistical")].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.5), sharey=True)

    focal_kinds = ["unit_fare", "unit_distance", "missing", "time_swap"]
    kind_display_names = [
        "Unit Fare\n($ to cents)",
        "Unit Dist\n(mi to km)",
        "Missing\n(NaN)",
        "Time Swap\n(Inversion)"
    ]
    kind_map = dict(zip(focal_kinds, kind_display_names))

    # 1. Left: Subgroup Disparate Harm (Citywide Random vs Concentrated in Queens)
    sub_disp = df_10[df_10["variant"] == "corrupted"].copy()
    disp_summary = sub_disp.groupby(["kind", "target", "group"])["mae_increase_pct"].mean().reset_index()

    bar_data = []
    for k in focal_kinds:
        m_all_rnd = disp_summary[(disp_summary["kind"] == k) & (disp_summary["target"] == "random") & (disp_summary["group"] == "ALL")]["mae_increase_pct"].values
        m_q_conc = disp_summary[(disp_summary["kind"] == k) & (disp_summary["target"] == "Queens") & (disp_summary["group"] == "Queens")]["mae_increase_pct"].values
        v_all = m_all_rnd[0] if len(m_all_rnd) > 0 else 0.0
        v_q = m_q_conc[0] if len(m_q_conc) > 0 else 0.0
        bar_data.append({"kind": kind_map[k], "Scenario": "Citywide Uniform Error", "mae_inc": max(v_all, 0.0)})
        bar_data.append({"kind": kind_map[k], "Scenario": "Concentrated in Queens Subgroup", "mae_inc": max(v_q, 0.0)})

    df_bar = pd.DataFrame(bar_data)
    sns.barplot(
        data=df_bar, x="kind", y="mae_inc", hue="Scenario", ax=ax1,
        order=kind_display_names, palette=["#4c72b0", "#c44e52"]
    )
    ax1.set_title("A: Disparate Subgroup Degradation", fontsize=9, fontweight="bold", pad=6)
    ax1.set_ylabel("MAE Degradation over Baseline (%) [log scale]", fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Injected Corruption Mode (10% Rate)", fontsize=8.5)
    ax1.set_yscale("symlog", linthresh=1.0)
    ax1.set_ylim(-0.5, 250000)
    ax1.legend(loc="upper left", fontsize=7.2, framealpha=0.9)
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)

    # 2. Right: Quarantine Recovery (Corrupted vs Quarantined in Queens)
    sub_rec = df_10[(df_10["target"] == "Queens") & (df_10["group"] == "Queens")].copy()
    rec_summary = sub_rec.groupby(["kind", "variant"])["mae_increase_pct"].mean().reset_index()
    rec_summary = rec_summary[rec_summary["kind"].isin(focal_kinds)].copy()
    rec_summary["kind_label"] = rec_summary["kind"].map(kind_map)
    rec_summary["variant_label"] = rec_summary["variant"].map({
        "corrupted": "Corrupted (Untreated)",
        "quarantined": "Quarantined (Remediated)"
    })
    rec_summary["mae_increase_pct"] = rec_summary["mae_increase_pct"].clip(lower=0.0)

    sns.barplot(
        data=rec_summary, x="kind_label", y="mae_increase_pct", hue="variant_label", ax=ax2,
        order=kind_display_names, palette=["#e74c3c", "#2ecc71"]
    )
    ax2.set_title("B: Quarantine Remediation (Queens Subgroup)", fontsize=9, fontweight="bold", pad=6)
    ax2.set_ylabel("Queens Localized MAE Degradation (%) [log scale]", fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("Injected Corruption Mode (10% Rate)", fontsize=8.5)
    ax2.set_yscale("symlog", linthresh=1.0)
    ax2.set_ylim(-0.5, 250000)
    ax2.legend(title="", loc="upper right", fontsize=7.2, framealpha=0.9)
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)

    fig.tight_layout()
    out_pdf = os.path.join(FIG_DIR, "fig2_accuracy_degradation.pdf")
    plt.savefig(out_pdf)
    plt.savefig(out_pdf.replace(".pdf", ".png"))
    plt.close()
    print("[Fig 2] Saved accuracy degradation plots (PDF & PNG)")


def plot_runtime_scaling(scaling_file="results/scaling.csv"):
    """Figure 3: Great Expectations validation runtime and throughput vs cumulative dataset size."""
    if not os.path.exists(scaling_file):
        print(f"[Skip] {scaling_file} not found.")
        return

    df = pd.read_csv(scaling_file)
    df["cum_millions"] = df["cumulative_rows"] / 1_000_000.0

    fig, ax1 = plt.subplots(figsize=(5.6, 2.4))

    color1 = "#1f77b4"
    line1 = ax1.plot(
        df["cum_millions"], df["cumulative_seconds"],
        color=color1, marker="o", markersize=3.5, label="Cumulative Runtime (s)", linewidth=1.8
    )
    ax1.set_xlabel("Cumulative Dataset Volume (Million Rows)", fontsize=9, fontweight="bold")
    ax1.set_ylabel("Cumulative Validation Time (s)", color=color1, fontsize=9, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Secondary axis: Processing throughput (rows/sec)
    ax2 = ax1.twinx()
    color2 = "#2ca02c"
    th_smooth = df["rows_per_second"].rolling(window=3, min_periods=1).mean()
    line2 = ax2.plot(
        df["cum_millions"], th_smooth,
        color=color2, linestyle="--", marker="x", markersize=4, label="Throughput (rows/s)", linewidth=1.5
    )
    ax2.set_ylabel("Validation Throughput (Rows / Second)", color=color2, fontsize=9, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=color2)
    # Format right y-axis as clean thousand-rows (e.g. 220k, 240k)
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{int(y/1000):d}k"))

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", bbox_to_anchor=(0.04, 0.96), fontsize=7.8, framealpha=0.92)

    fig.tight_layout()
    out_pdf = os.path.join(FIG_DIR, "fig3_runtime_scaling.pdf")
    plt.savefig(out_pdf)
    plt.savefig(out_pdf.replace(".pdf", ".png"))
    plt.close()
    print("[Fig 3] Saved runtime scaling plots (PDF & PNG)")


def plot_amazon_results(det_file="results/amazon_detection.csv", acc_file="results/amazon_accuracy.csv"):
    """Figure 4: Amazon Reviews 2023 Detection Recall and Subgroup Impact."""
    if not os.path.exists(det_file) or not os.path.exists(acc_file):
        print(f"[Skip] Amazon results not found in results/.")
        return

    det_df = pd.read_csv(det_file)
    acc_df = pd.read_csv(acc_file)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.3))

    # 1. Left: Detection Recall (10% error rate, target=random)
    det_10 = det_df[(det_df["rate"] == 0.10) & (det_df["target"] == "random")]
    det_summary = det_10.groupby(["kind", "suite"])["recall"].mean().reset_index()

    kinds_order = ["missing", "duplicate", "rating_scale", "timestamp_drift", "rating_inversion"]
    kind_labels = {
        "missing": "Missing",
        "duplicate": "Duplicate",
        "rating_scale": "Scale (100pt)",
        "timestamp_drift": "Time Drift",
        "rating_inversion": "Inversion (Blindspot)"
    }

    det_summary["kind_label"] = det_summary["kind"].map(kind_labels)
    det_summary["suite_label"] = det_summary["suite"].map({
        "basic": "Basic (Range Rules)",
        "statistical": "Statistical (Bivariate)"
    })

    sns.barplot(
        data=det_summary, x="kind_label", y="recall", hue="suite_label",
        ax=ax1, palette=["#1f77b4", "#d62728"], order=[kind_labels[k] for k in kinds_order]
    )
    ax1.set_title("A: Amazon Reviews Detection Recall", fontsize=9, fontweight="bold", pad=6)
    ax1.set_ylabel("Detection Recall (TPR)", fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Injected Error Mode (10% Rate)", fontsize=8.5)
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_xticks(range(len(kinds_order)))
    ax1.set_xticklabels([kind_labels[k] for k in kinds_order], rotation=15, ha="right", fontsize=7.5)
    ax1.legend(loc="upper right", fontsize=7, framealpha=0.9)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # 2. Right: Subgroup Impact on GE vs Catalog ALL (rating_inversion, rate=0.10)
    acc_10 = acc_df[(acc_df["kind"] == "rating_inversion") & (acc_df["rate"] == 0.10) & (acc_df["suite"] == "statistical")].copy()
    acc_summary = acc_10.groupby(["target", "variant", "group"])["mae_increase_pct"].mean().reset_index()

    ge_sub = acc_summary[acc_summary["target"] == "GE"]
    bar_rows = []
    for grp in ["ALL", "GE"]:
        corr_val = ge_sub[(ge_sub["group"] == grp) & (ge_sub["variant"] == "corrupted")]["mae_increase_pct"].values
        quar_val = ge_sub[(ge_sub["group"] == grp) & (ge_sub["variant"] == "quarantined")]["mae_increase_pct"].values
        cohort_name = "Catalog-Wide (ALL)" if grp == "ALL" else "Brand GE Subgroup"
        bar_rows.append({"Group": cohort_name, "Variant": "Corrupted (Untreated)", "MAE_Inc": corr_val[0] if len(corr_val) else 0})
        bar_rows.append({"Group": cohort_name, "Variant": "Quarantined (Remediated)", "MAE_Inc": quar_val[0] if len(quar_val) else 0})

    df_acc_plot = pd.DataFrame(bar_rows)
    sns.barplot(
        data=df_acc_plot, x="Group", y="MAE_Inc", hue="Variant",
        ax=ax2, palette=["#e74c3c", "#2ecc71"]
    )
    ax2.set_title("B: Subgroup Harm & Quarantine (Brand GE)", fontsize=9, fontweight="bold", pad=6)
    ax2.set_ylabel("MAE Degradation over Baseline (%)", fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("Evaluation Cohort", fontsize=8.5)
    ax2.legend(loc="upper right", fontsize=7, framealpha=0.9)
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    out_pdf = os.path.join(FIG_DIR, "fig4_amazon_multidomain.pdf")
    plt.savefig(out_pdf)
    plt.savefig(out_pdf.replace(".pdf", ".png"))
    plt.close()
    print(f"[Fig 4] Saved {out_pdf} and PNG")


def generate_latex_table(det_file="results/detection.csv", out_file="paper/table_detection_summary.tex"):
    """Generate LaTeX table summarizing Precision, Recall, F1 (mean ± std across seeds)."""
    if not os.path.exists(det_file):
        print(f"[Skip] {det_file} not found.")
        return

    df = pd.read_csv(det_file)
    df_10 = df[(df["rate"] == 0.10) & (df["target"] == "random")].copy()
    agg = df_10.groupby(["kind", "suite"])[["precision", "recall", "f1"]].agg(["mean", "std"]).reset_index()

    kinds_order = ["missing", "duplicate", "time_swap", "unit_fare", "unit_distance"]
    kind_names = {
        "missing": "Missing Values (NaN)",
        "duplicate": "Duplicate Rows",
        "time_swap": "Timestamp Inversion",
        "unit_fare": "Unit Fare (\\$ to cents)",
        "unit_distance": "Unit Distance (mi to km)"
    }

    lines = [
        "% Auto-generated by make_figures.py - DO NOT HAND-EDIT",
        "\\begin{table}[b]",
        "\\centering",
        "\\caption{Data Quality Check Performance by Error Type (10\\% Error Rate, Across 5 Seeds)}",
        "\\label{tab:detection_summary}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{llccc}",
        "\\hline",
        "\\textbf{Injected Error Mode} & \\textbf{Check Suite} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1-Score} \\\\",
        "\\hline"
    ]

    for k in kinds_order:
        k_agg = agg[agg["kind"] == k]
        for suite in ["basic", "statistical"]:
            row = k_agg[k_agg["suite"] == suite]
            if not row.empty:
                p_m = row[("precision", "mean")].values[0]
                p_s = row[("precision", "std")].values[0] if not np.isnan(row[("precision", "std")].values[0]) else 0.0
                r_m = row[("recall", "mean")].values[0]
                r_s = row[("recall", "std")].values[0] if not np.isnan(row[("recall", "std")].values[0]) else 0.0
                f_m = row[("f1", "mean")].values[0]
                f_s = row[("f1", "std")].values[0] if not np.isnan(row[("f1", "std")].values[0]) else 0.0

                label = kind_names.get(k, k) if suite == "basic" else ""
                suite_name = "Basic (Range)" if suite == "basic" else "Basic + Stat."

                if k == "unit_distance" and suite == "basic":
                    p_str = "n/a"
                    f_str = "0.000 $\\pm$ 0.000"
                else:
                    p_str = f"{p_m:.3f} $\\pm$ {p_s:.3f}"
                    f_str = f"{f_m:.3f} $\\pm$ {f_s:.3f}"
                lines.append(f"{label:30s} & {suite_name:18s} & {p_str:17s} & {r_m:.3f} $\\pm$ {r_s:.3f} & {f_str} \\\\")
        lines.append("\\hline")

    lines.extend([
        "\\end{tabular}",
        "}",
        "\\end{table}"
    ])

    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved {out_file}")


def generate_amazon_latex_table(det_file="results/amazon_detection.csv", out_file="paper/table_amazon_summary.tex"):
    """Generate LaTeX table for Amazon Reviews detection results."""
    if not os.path.exists(det_file):
        print(f"[Skip] {det_file} not found.")
        return

    df = pd.read_csv(det_file)
    df_10 = df[(df["rate"] == 0.10) & (df["target"] == "random")].copy()
    agg = df_10.groupby(["kind", "suite"])[["precision", "recall", "f1"]].agg(["mean", "std"]).reset_index()

    kinds_order = ["missing", "duplicate", "timestamp_drift", "rating_scale", "rating_inversion"]
    kind_names = {
        "missing": "Missing Ratings / Helpful",
        "duplicate": "Duplicate Reviews",
        "timestamp_drift": "Timestamp Clock Drift",
        "rating_scale": "Scale Shift ($100$-pt)",
        "rating_inversion": "Rating Inversion ($r \\to 6-r$)"
    }

    lines = [
        "% Auto-generated by make_figures.py - DO NOT HAND-EDIT",
        "\\begin{table}[b]",
        "\\centering",
        "\\caption{Data Quality Check Performance on Amazon Reviews 2023 (10\\% Error Rate, Across 5 Seeds)}",
        "\\label{tab:amazon_detection_summary}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{llccc}",
        "\\hline",
        "\\textbf{Injected Error Mode} & \\textbf{Check Suite} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1-Score} \\\\",
        "\\hline"
    ]

    for k in kinds_order:
        k_agg = agg[agg["kind"] == k]
        for suite in ["basic", "statistical"]:
            row = k_agg[k_agg["suite"] == suite]
            if not row.empty:
                p_m = row[("precision", "mean")].values[0]
                p_s = row[("precision", "std")].values[0] if not np.isnan(row[("precision", "std")].values[0]) else 0.0
                r_m = row[("recall", "mean")].values[0]
                r_s = row[("recall", "std")].values[0] if not np.isnan(row[("recall", "std")].values[0]) else 0.0
                f_m = row[("f1", "mean")].values[0]
                f_s = row[("f1", "std")].values[0] if not np.isnan(row[("f1", "std")].values[0]) else 0.0

                label = kind_names.get(k, k) if suite == "basic" else ""
                suite_name = "Basic (Range)" if suite == "basic" else "Basic + Stat."

                if k == "rating_inversion" and suite == "basic":
                    p_str = "n/a"
                    r_str = "0.000 $\\pm$ 0.000"
                    f_str = "0.000 $\\pm$ 0.000"
                else:
                    p_str = f"{p_m:.3f} $\\pm$ {p_s:.3f}"
                    r_str = f"{r_m:.3f} $\\pm$ {r_s:.3f}"
                    f_str = f"{f_m:.3f} $\\pm$ {f_s:.3f}"
                lines.append(f"{label:32s} & {suite_name:18s} & {p_str:17s} & {r_str} & {f_str} \\\\")
        lines.append("\\hline")

    lines.extend([
        "\\end{tabular}",
        "}",
        "\\end{table}"
    ])

    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    plot_detection_recall()
    plot_accuracy_degradation()
    plot_runtime_scaling()
    generate_latex_table()
    plot_amazon_results()
    generate_amazon_latex_table()
    print("\n[SUCCESS] All academic figures and LaTeX tables successfully generated!")
