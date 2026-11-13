"""Fig 7: Computational Scalability Benchmark (100k -> 108.87M Rows).
Single-column publication-grade vector figure (strictly no dual axes):
Panel (a): Wall-Clock Execution Runtime (s) across scale N.
Panel (b): Processing Throughput (Million rows/sec) across scale N.
Reads strictly from results/v2/e6_scaling_benchmarks.csv.
Outputs to paper/figures/fig7_scaling.pdf and figures/fig7_scaling.pdf.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "results", "v2", "e6_scaling_benchmarks.csv")
OUT_DIR = os.path.join(ROOT, "paper", "figures")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def plot_fig7_scaling():
    df = pd.read_csv(CSV_PATH)

    # Single-column IEEE typography
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 7.5
    plt.rcParams["axes.labelsize"] = 8.0
    plt.rcParams["xtick.labelsize"] = 7.2
    plt.rcParams["ytick.labelsize"] = 7.2
    plt.rcParams["legend.fontsize"] = 7.0

    # Aggregate across seeds
    agg = df.groupby("scale_target").agg(
        val_sec_med=("val_elapsed_sec", "median"),
        train_sec_med=("train_elapsed_sec", "median"),
        val_tp_med=("val_throughput_rows_sec", "median"),
        train_tp_med=("train_throughput_rows_sec", "median")
    ).reset_index()

    scales_m = agg["scale_target"] / 1e6
    x_labels = ["100k", "1M", "10M", "50M", "108.9M"]
    x_pos = np.arange(len(scales_m))

    # Single-column 3.45 inches wide, 3.8 inches high
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.45, 3.8), dpi=300)

    # Colorblind-safe Okabe-Ito colors
    c_val = "#0072B2"    # Blue
    c_train = "#D55E00"  # Vermillion

    # -------------------------------------------------------------
    # Panel (a): Latency vs Scale N
    # -------------------------------------------------------------
    ax1.plot(x_pos, agg["val_sec_med"], marker="o", color=c_val, linewidth=1.3, markersize=4.5, label="Streaming Val")
    ax1.plot(x_pos, agg["train_sec_med"], marker="s", color=c_train, linewidth=1.3, markersize=4.5, label="GPU Model Train")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("Execution Time (s)")
    ax1.set_title("(a) Pipeline Runtime Scaling", fontsize=8.2, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.85)

    # Annotate final values at 108.9M
    val_max = agg["val_sec_med"].iloc[-1]
    train_max = agg["train_sec_med"].iloc[-1]
    ax1.annotate(f"{val_max:.1f}s", xy=(x_pos[-1], val_max), xytext=(-28, 4), textcoords="offset points",
                 fontsize=6.8, fontweight="bold", color=c_val)
    ax1.annotate(f"{train_max:.1f}s", xy=(x_pos[-1], train_max), xytext=(-28, -10), textcoords="offset points",
                 fontsize=6.8, fontweight="bold", color=c_train)

    # -------------------------------------------------------------
    # Panel (b): Throughput (M rows/s)
    # -------------------------------------------------------------
    val_tp_m = agg["val_tp_med"] / 1e6
    train_tp_m = agg["train_tp_med"] / 1e6

    ax2.plot(x_pos, val_tp_m, marker="o", color=c_val, linewidth=1.3, markersize=4.5, label="Validation")
    ax2.plot(x_pos, train_tp_m, marker="s", color=c_train, linewidth=1.3, markersize=4.5, label="GPU Training")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlabel("Dataset Scale ($N$ Rows)")
    ax2.set_ylabel("Throughput (M rows/s)")
    ax2.set_title("(b) Processing Throughput", fontsize=8.2, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.85)

    # Annotate validation throughput plateau
    ax2.annotate(f"{val_tp_m.iloc[-1]:.2f}M/s", xy=(x_pos[-1], val_tp_m.iloc[-1]), xytext=(-35, 5),
                 textcoords="offset points", fontsize=6.8, fontweight="bold", color=c_val)

    plt.tight_layout(pad=0.8)

    out_paper = os.path.join(OUT_DIR, "fig7_scaling.pdf")
    out_fig = os.path.join(FIG_DIR, "fig7_scaling.pdf")
    plt.savefig(out_paper, bbox_inches="tight")
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()
    print(f"[SUCCESS] Fig 7 single-column generated:\n -> {out_paper}\n -> {out_fig}")


if __name__ == "__main__":
    plot_fig7_scaling()
