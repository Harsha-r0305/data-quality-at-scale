"""Fig 1: End-to-End Pipeline Architecture Diagram (Prettified v5 - Pixel-Perfect).
Publication-grade vector architecture diagram matching IEEE conference standards.
"""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "paper", "figures")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def generate_pipeline_figure():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

    # 7.16 inches wide (IEEE double column), 3.05 inches high
    fig, ax = plt.subplots(figsize=(7.16, 3.05), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Clean, modern, accessible color scheme
    PALETTE = {
        "ingest": {
            "card_bg": "#F8FAFC", "border": "#334E68", "header_bg": "#334E68",
            "header_txt": "#FFFFFF", "body_txt": "#102A43"
        },
        "tier1": {
            "card_bg": "#FFF5F5", "border": "#B91C1C", "header_bg": "#B91C1C",
            "header_txt": "#FFFFFF", "body_txt": "#450A0A"
        },
        "tier2": {
            "card_bg": "#F0FDF4", "border": "#15803D", "header_bg": "#15803D",
            "header_txt": "#FFFFFF", "body_txt": "#052E16"
        },
        "model": {
            "card_bg": "#FAF5FF", "border": "#6B21A8", "header_bg": "#6B21A8",
            "header_txt": "#FFFFFF", "body_txt": "#2E1065"
        },
        "leakage": {
            "card_bg": "#FFF7ED", "border": "#C2410C", "header_bg": "#C2410C",
            "header_txt": "#FFFFFF", "body_txt": "#431407"
        },
        "quarantine": {
            "card_bg": "#FEFCE8", "border": "#A16207", "header_bg": "#A16207",
            "header_txt": "#FFFFFF", "body_txt": "#422006"
        },
        "audit": {
            "card_bg": "#FDF2F8", "border": "#9D174D", "header_bg": "#9D174D",
            "header_txt": "#FFFFFF", "body_txt": "#500724"
        }
    }

    def draw_card(x, y, w, h, style_key, title, tag, items):
        style = PALETTE[style_key]
        # Main card body
        card = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=1.6",
            facecolor=style["card_bg"], edgecolor=style["border"], linewidth=1.1,
            zorder=2
        )
        ax.add_patch(card)

        # Header bar
        hh = 11.2
        header = patches.FancyBboxPatch(
            (x, y + h - hh), w, hh,
            boxstyle="round,pad=0.0,rounding_size=1.6",
            facecolor=style["header_bg"], edgecolor=style["border"], linewidth=1.1,
            zorder=3
        )
        ax.add_patch(header)
        # Flatten bottom corners of header
        flat = patches.Rectangle(
            (x, y + h - hh), w, hh * 0.45,
            facecolor=style["header_bg"], edgecolor="none", zorder=3.1
        )
        ax.add_patch(flat)

        # Header title
        ax.text(
            x + w / 2, y + h - hh * 0.36, title,
            ha="center", va="center", color=style["header_txt"],
            fontweight="bold", fontsize=6.8, zorder=4
        )
        # Header tag
        if tag:
            ax.text(
                x + w / 2, y + h - hh * 0.74, tag,
                ha="center", va="center", color="#E2E8F0",
                fontweight="normal", fontsize=5.1, zorder=4
            )

        # Body items
        n = len(items)
        if n > 0:
            usable = h - hh - 2.5
            dy = usable / n
            for i, line in enumerate(items):
                item_y = y + h - hh - 1.2 - (i + 0.5) * dy
                ax.text(
                    x + 1.2, item_y, line,
                    ha="left", va="center", color=style["body_txt"],
                    fontsize=5.0, zorder=4
                )

    # 4 Main Columns:
    # Canvas width = 100.
    W = 21.6
    GAP = 3.8
    x1 = 2.0
    x2 = x1 + W + GAP      # 27.4
    x3 = x2 + W + GAP      # 52.8
    x4 = x3 + W + GAP      # 78.2

    H_TOP = 40.5
    Y_TOP = 56.5

    H_BOT = 38.0
    Y_BOT = 2.5

    # 1. Operational Ingestion
    draw_card(
        x1, Y_TOP, W, H_TOP, "ingest",
        "Data Ingestion", "132.6M Raw Records",
        [
            r"$\bullet$ NYC TLC: 108.9M trips",
            r"$\bullet$ Amazon Reviews: 23.8M",
            r"$\bullet$ Spatio-temporal mobility",
            r"$\bullet$ Continuous streaming ETL",
            r"$\bullet$ Unvalidated raw batches"
        ]
    )

    # 2. Tier 1: Range Gate
    draw_card(
        x2, Y_TOP, W, H_TOP, "tier1",
        "Tier 1: Range Gate", "Unary Schema Validation",
        [
            r"$\bullet$ Schema types & Non-Null",
            r"$\bullet$ Min/max range intervals",
            r"$\bullet$ Chronological timestamps",
            r"$\bullet$ Tuple deduplication",
            r"$\bullet$ Catches null & range errors"
        ]
    )

    # 3. Tier 2: Statistical Gate
    draw_card(
        x3, Y_TOP, W, H_TOP, "tier2",
        "Tier 2: Statistical Gate", "Bivariate Domain Constraints",
        [
            r"$\bullet$ Tariff floor ($r_{\mathrm{eff}} \geq \$3.20$)",
            r"$\bullet$ Velocity bound ($v \leq 55$ mph)",
            r"$\bullet$ Zone-pair median distance",
            r"$\bullet$ VADER sentiment polarity",
            r"$\bullet$ Catalog rating divergence"
        ]
    )

    # 4. Model Training
    draw_card(
        x4, Y_TOP, W, H_TOP, "model",
        "Model Training", "Downstream ML Pipeline",
        [
            r"$\bullet$ HistGradientBoosting",
            r"$\bullet$ GPU XGBoost (external mem)",
            r"$\bullet$ Bounded VRAM ($\leq 1.8$ GB)",
            r"$\bullet$ Throughput: 222k rows/s",
            r"$\bullet$ Continuous fare prediction"
        ]
    )

    # Clean Horizontal Flow Connectors (Top Row)
    # Arrow 1: Ingestion -> Tier 1
    ax.annotate(
        "", xy=(x2 - 0.3, Y_TOP + H_TOP * 0.50), xytext=(x1 + W + 0.3, Y_TOP + H_TOP * 0.50),
        arrowprops=dict(
            arrowstyle="-|>", lw=1.3, color="#334E68", mutation_scale=10,
            shrinkA=0.5, shrinkB=0.5
        ),
        zorder=5
    )

    # Arrow 2: Tier 1 -> Tier 2
    ax.annotate(
        "", xy=(x3 - 0.3, Y_TOP + H_TOP * 0.50), xytext=(x2 + W + 0.3, Y_TOP + H_TOP * 0.50),
        arrowprops=dict(
            arrowstyle="-|>", lw=1.3, color="#15803D", mutation_scale=10,
            shrinkA=0.5, shrinkB=0.5
        ),
        zorder=5
    )

    # Arrow 3: Tier 2 -> Model
    ax.annotate(
        "", xy=(x4 - 0.3, Y_TOP + H_TOP * 0.50), xytext=(x3 + W + 0.3, Y_TOP + H_TOP * 0.50),
        arrowprops=dict(
            arrowstyle="-|>", lw=1.3, color="#6B21A8", mutation_scale=10,
            shrinkA=0.5, shrinkB=0.5
        ),
        zorder=5
    )

    # Bottom Row Cards:
    # Under Tier 1: Silent Leakage Blindspot
    draw_card(
        x2, Y_BOT, W, H_BOT, "leakage",
        "Silent Blindspot", "0.0% Recall (Undetected)",
        [
            r"$\bullet$ Unit Shift (mi $\to$ km, $\times 1.609$)",
            r"$\bullet$ Rating Flip ($r \to 6 - r$)",
            r"$\bullet$ Values pass coarse ranges",
            r"  $P(1.609 \cdot X > 100) \approx 0.002\%$",
            r"$\bullet$ Silent gradient distortion"
        ]
    )

    # Under Tier 2: Row-Level Quarantine & Automated Repair
    draw_card(
        x3, Y_BOT, W, H_BOT, "quarantine",
        "Quarantine & Repair", "Automated Remediation",
        [
            r"$\bullet$ Flagged rows quarantined",
            r"$\bullet$ Avoids batch pipeline halts",
            r"$\bullet$ Repair: dist $\div 1.609$ (oracle)",
            r"$\bullet$ Restores Queens MAE (\$2.79)",
            r"$\bullet$ Clean loss bounded $\leq 4.3\%$"
        ]
    )

    # Under Model: Subgroup Audit Gate
    draw_card(
        x4, Y_BOT, W, H_BOT, "audit",
        "Subgroup Audit Gate", "Disaggregated Monitoring",
        [
            r"$\bullet$ Borough & brand MAE audit",
            r"$\bullet$ Decouples airport flat fares",
            r"$\bullet$ Resolves silent Alarm Gap",
            r"$\bullet$ Local $+64\%$ Queens surge",
            r"$\bullet$ Bypasses $+5\%$ global alarm"
        ]
    )

    # Vertical Flow Connectors
    cx2 = x2 + W / 2
    cx3 = x3 + W / 2
    cx4 = x4 + W / 2

    # Tier 1 -> Silent Leakage (Dashed red arrow)
    ax.annotate(
        "", xy=(cx2, Y_BOT + H_BOT), xytext=(cx2, Y_TOP),
        arrowprops=dict(
            arrowstyle="-|>", lw=1.2, color="#B91C1C", linestyle="--",
            mutation_scale=9, shrinkA=0.5, shrinkB=0.5
        ),
        zorder=5
    )
    ax.text(
        cx2, (Y_TOP + Y_BOT + H_BOT) / 2, "Undetected Leakage\n(0.0% Recall)",
        ha="center", va="center", color="#B91C1C", fontsize=4.8, fontweight="bold",
        zorder=6,
        bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.3", facecolor="#FFF5F5", edgecolor="#B91C1C", linewidth=0.5)
    )

    # Tier 2 -> Quarantine & Repair (Solid green arrow)
    ax.annotate(
        "", xy=(cx3, Y_BOT + H_BOT), xytext=(cx3, Y_TOP),
        arrowprops=dict(
            arrowstyle="-|>", lw=1.2, color="#15803D", linestyle="-",
            mutation_scale=9, shrinkA=0.5, shrinkB=0.5
        ),
        zorder=5
    )
    ax.text(
        cx3, (Y_TOP + Y_BOT + H_BOT) / 2, "Flagged Anomaly\n(48%--66% Recall)",
        ha="center", va="center", color="#15803D", fontsize=4.8, fontweight="bold",
        zorder=6,
        bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.3", facecolor="#F0FDF4", edgecolor="#15803D", linewidth=0.5)
    )

    # Model -> Subgroup Audit Gate (Solid purple arrow)
    ax.annotate(
        "", xy=(cx4, Y_BOT + H_BOT), xytext=(cx4, Y_TOP),
        arrowprops=dict(
            arrowstyle="-|>", lw=1.2, color="#6B21A8", linestyle="-",
            mutation_scale=9, shrinkA=0.5, shrinkB=0.5
        ),
        zorder=5
    )
    ax.text(
        cx4, (Y_TOP + Y_BOT + H_BOT) / 2, "Disaggregated\nSpatio-Temporal Audit",
        ha="center", va="center", color="#6B21A8", fontsize=4.8, fontweight="bold",
        zorder=6,
        bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.3", facecolor="#FAF5FF", edgecolor="#6B21A8", linewidth=0.5)
    )

    p1 = os.path.join(OUT_DIR, "fig1_pipeline.pdf")
    p2 = os.path.join(FIG_DIR, "fig1_pipeline.pdf")
    p_png = os.path.join(ROOT, "demo_pipeline_prettified.png")
    plt.savefig(p1, format="pdf", bbox_inches="tight")
    plt.savefig(p2, format="pdf", bbox_inches="tight")
    plt.savefig(p_png, format="png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SUCCESS] Saved perfected Fig 1 Pipeline Diagram to {p1}, {p2}, and {p_png}")


if __name__ == "__main__":
    generate_pipeline_figure()
