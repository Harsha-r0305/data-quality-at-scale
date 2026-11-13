"""Builds a high-impact, academic, 10-slide PowerPoint presentation (.pptx)
for the Data Quality at Scale project.
"""
import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def create_deck(output_pptx="presentation_data_quality_at_scale.pptx"):
    prs = Presentation()
    # 16:9 Widescreen standard
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6] # blank

    # Color Palette
    NAVY_DARK = RGBColor(15, 23, 42)       # #0f172a (Slide 1 background / headers)
    NAVY_PRIMARY = RGBColor(30, 58, 138)   # #1e3a8a (Primary accent)
    SLATE_GRAY = RGBColor(71, 85, 105)     # #475569 (Subtitles)
    LIGHT_BG = RGBColor(248, 250, 252)     # #f8fafc (Card background)
    BORDER_COLOR = RGBColor(226, 232, 240) # #e2e8f0 (Card border)
    WHITE = RGBColor(255, 255, 255)
    RED_ACCENT = RGBColor(225, 29, 72)     # #e11d48 (Error / Degradation)
    GREEN_ACCENT = RGBColor(13, 148, 136)  # #0d9488 (Recovery / Accuracy)
    GOLD_ACCENT = RGBColor(217, 119, 6)    # #d97706 (Highlights)

    def add_header(slide, title_text, category_text="TOPIC 28: DATA QUALITY AT SCALE", dark=False):
        # Category badge
        tx_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.5), Inches(0.35))
        tf = tx_box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = category_text.upper()
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = GOLD_ACCENT if dark else NAVY_PRIMARY

        # Title
        tx_box2 = slide.shapes.add_textbox(Inches(0.8), Inches(0.7), Inches(11.5), Inches(0.6))
        tf2 = tx_box2.text_frame
        tf2.word_wrap = True
        p2 = tf2.paragraphs[0]
        p2.text = title_text
        p2.font.size = Pt(22)
        p2.font.bold = True
        p2.font.color.rgb = WHITE if dark else NAVY_DARK

    def add_card(slide, left, top, width, height, bg_color=LIGHT_BG, border_color=BORDER_COLOR):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        shape.fill.solid()
        shape.fill.fore_color.rgb = bg_color
        shape.line.color.rgb = border_color
        shape.line.width = Pt(1)
        return shape

    def add_notes(slide, notes_text):
        notes_slide = slide.notes_slide
        tf = notes_slide.notes_text_frame
        tf.text = notes_text

    # =========================================================================
    # SLIDE 1: TITLE SLIDE (Dark Navy)
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = NAVY_DARK
    bg1.line.color.rgb = NAVY_DARK

    # Badge
    b_box = s1.shapes.add_textbox(Inches(1.0), Inches(1.5), Inches(11.3), Inches(0.4))
    b_tf = b_box.text_frame
    p = b_tf.paragraphs[0]
    p.text = "RESEARCH DEFENSE & PROJECT PRESENTATION | TOPIC 28".upper()
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = GOLD_ACCENT

    # Main Title
    t_box = s1.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(11.3), Inches(1.8))
    t_tf = t_box.text_frame
    t_tf.word_wrap = True
    p = t_tf.paragraphs[0]
    p.text = "Data Quality at Scale:"
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p2 = t_tf.add_paragraph()
    p2.text = "Auditing Semantic Blind Spots & Subgroup ML Degradation"
    p2.font.size = Pt(32)
    p2.font.bold = True
    p2.font.color.rgb = RGBColor(96, 165, 250) # Light blue

    # Subtitle
    sub_box = s1.shapes.add_textbox(Inches(1.0), Inches(4.0), Inches(11.3), Inches(1.0))
    sub_tf = sub_box.text_frame
    sub_tf.word_wrap = True
    p = sub_tf.paragraphs[0]
    p.text = "Dual-Domain Empirical Validation across 108.87M NYC TLC Taxi Records & 23.75M Amazon Reviews"
    p.font.size = Pt(16)
    p.font.color.rgb = RGBColor(203, 213, 225)

    # Key Stat Badges along bottom
    stats = [
        ("108.87 Million", "NYC Taxi Records (36 Mos)"),
        ("23.75 Million", "Amazon Reviews 2023"),
        ("0.0% vs 96.3%", "Range vs Stat. Recall"),
        ("+118,828%", "Queens Subgroup MAE Surge"),
    ]
    for i, (b_top, b_sub) in enumerate(stats):
        add_card(s1, Inches(1.0 + i * 2.85), Inches(5.4), Inches(2.7), Inches(1.3), bg_color=RGBColor(30, 41, 59), border_color=RGBColor(51, 65, 85))
        s_box = s1.shapes.add_textbox(Inches(1.1 + i * 2.85), Inches(5.5), Inches(2.5), Inches(1.1))
        stf = s_box.text_frame
        stf.word_wrap = True
        p_val = stf.paragraphs[0]
        p_val.text = b_top
        p_val.font.size = Pt(17)
        p_val.font.bold = True
        p_val.font.color.rgb = GREEN_ACCENT if "%" in b_top else WHITE
        p_lbl = stf.add_paragraph()
        p_lbl.text = b_sub
        p_lbl.font.size = Pt(11)
        p_lbl.font.color.rgb = RGBColor(148, 163, 184)

    add_notes(s1, "Welcome professors and evaluators. Today I am presenting our project: Data Quality at Scale: Auditing Semantic Blind Spots and Subgroup Machine Learning Degradation. In this work, we audit modern data validation architectures on over 132 million real-world production records across urban mobility and e-commerce, discovering critical blind spots in standard industry checks.")

    # =========================================================================
    # SLIDE 2: MOTIVATION & THE INDUSTRIAL PROBLEM
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_header(s2, "Motivation: The Silent Vulnerability of Modern ML Pipelines")

    # Card 1: The Status Quo
    add_card(s2, Inches(0.8), Inches(1.5), Inches(5.6), Inches(5.3))
    c1_box = s2.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.2), Inches(4.9))
    tf1 = c1_box.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "1. Industry Reliance on Univariate Rules"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = NAVY_PRIMARY

    points1 = [
        ("Static Boundary Checks:", "Production data teams heavily rely on simple range thresholds (e.g. fare >= 0, distance <= 100 miles, rating in [1, 5])."),
        ("The Semantic Blind Spot:", "When upstream sensor or unit conversion failures happen (e.g., miles recorded as km), values remain within boundary limits and silently bypass validation."),
        ("No Cross-Feature Context:", "Single-column rules have no knowledge of physical or economic reality—ignoring that an 8-mile trip cannot take 2 minutes or cost $500.")
    ]
    for b_title, b_desc in points1:
        p_t = tf1.add_paragraph()
        p_t.space_before = Pt(12)
        p_t.text = f"• {b_title} "
        p_t.font.bold = True
        p_t.font.size = Pt(13)
        p_t.font.color.rgb = NAVY_DARK
        r = p_t.add_run()
        r.text = b_desc
        r.font.bold = False
        r.font.size = Pt(12)
        r.font.color.rgb = SLATE_GRAY

    # Card 2: The Subgroup Masking Problem
    add_card(s2, Inches(6.8), Inches(1.5), Inches(5.7), Inches(5.3))
    c2_box = s2.shapes.add_textbox(Inches(7.0), Inches(1.7), Inches(5.3), Inches(4.9))
    tf2 = c2_box.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "2. Aggregates Mask Subgroup Disaster"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = RED_ACCENT

    points2 = [
        ("The Illusion of Global Safety:", "Enterprise dashboards monitor overall average loss (RMSE/MAE). If citywide error rises by only 5%, the model is shipped to production."),
        ("Disparate Demographic Harm:", "Data corruptions are rarely uniform—sensor glitches, vendor outages, and regional network errors cluster in specific geographic or demographic cohorts."),
        ("Catastrophic Local Breakdown:", "While global loss looks acceptable, models completely break for vulnerable subgroups—creating severe fairness, financial, and operational liabilities.")
    ]
    for b_title, b_desc in points2:
        p_t = tf2.add_paragraph()
        p_t.space_before = Pt(12)
        p_t.text = f"• {b_title} "
        p_t.font.bold = True
        p_t.font.size = Pt(13)
        p_t.font.color.rgb = NAVY_DARK
        r = p_t.add_run()
        r.text = b_desc
        r.font.bold = False
        r.font.size = Pt(12)
        r.font.color.rgb = SLATE_GRAY

    add_notes(s2, "Slide 2 establishes why this research matters. The software and data engineering industry relies overwhelmingly on univariate range rules like checking if trip distance is between 0 and 100 miles. But real-world data corruption is rarely just negative numbers or extreme outliers—it involves unit conversion bugs and regional sensor drift. Furthermore, when evaluation is done only on global averages, localized harm to specific communities is completely masked.")

    # =========================================================================
    # SLIDE 3: DUAL MASSIVE DATASETS & BENCHMARK METHODOLOGY
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_header(s3, "Dual-Domain Real-World Datasets & Experimental Pipeline")

    # Domain A Card
    add_card(s3, Inches(0.8), Inches(1.5), Inches(5.6), Inches(4.2))
    a_box = s3.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.2), Inches(3.8))
    atf = a_box.text_frame
    atf.word_wrap = True
    p = atf.paragraphs[0]
    p.text = "Dataset A: NYC TLC Yellow Taxi (Urban Mobility)"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = NAVY_PRIMARY

    taxi_details = [
        ("Temporal Scope:", "3 Full Years (36 Monthly Parquet files, 2021–2023)"),
        ("Volume:", "108,867,522 real taxi records (2.76 GB compressed)"),
        ("Key Attributes:", "Pickup/dropoff timestamps, trip distance, fare amount, RatecodeID, PULocationID, DOLocationID"),
        ("Downstream ML Task:", "Predicting trip fare / duration via Gradient Boosting across boroughs (Manhattan vs. Queens).")
    ]
    for t_k, t_v in taxi_details:
        pt = atf.add_paragraph()
        pt.space_before = Pt(8)
        pt.text = f"• {t_k} "
        pt.font.bold = True
        pt.font.size = Pt(12)
        pt.font.color.rgb = NAVY_DARK
        r = pt.add_run()
        r.text = t_v
        r.font.bold = False
        r.font.size = Pt(11)
        r.font.color.rgb = SLATE_GRAY

    # Domain B Card
    add_card(s3, Inches(6.8), Inches(1.5), Inches(5.7), Inches(4.2))
    b_box = s3.shapes.add_textbox(Inches(7.0), Inches(1.7), Inches(5.3), Inches(3.8))
    btf = b_box.text_frame
    btf.word_wrap = True
    p = btf.paragraphs[0]
    p.text = "Dataset B: Amazon Reviews 2023 (E-Commerce)"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = NAVY_PRIMARY

    amz_details = [
        ("Corpus Scope:", "Appliance category reviews & complete product metadata"),
        ("Volume:", "23,754,682 reviews, 2,130,000 unique products (6.2 GB)"),
        ("Key Attributes:", "Rating (1–5), helpful count, verified purchase, review timestamp, brand name, catalog stats"),
        ("Downstream ML Task:", "E-Commerce recommendation & rating prediction across specific brands (e.g., General Electric).")
    ]
    for t_k, t_v in amz_details:
        pt = btf.add_paragraph()
        pt.space_before = Pt(8)
        pt.text = f"• {t_k} "
        pt.font.bold = True
        pt.font.size = Pt(12)
        pt.font.color.rgb = NAVY_DARK
        r = pt.add_run()
        r.text = t_v
        r.font.bold = False
        r.font.size = Pt(11)
        r.font.color.rgb = SLATE_GRAY

    # Bottom Pipeline Ribbon
    add_card(s3, Inches(0.8), Inches(5.9), Inches(11.7), Inches(1.1), bg_color=NAVY_DARK, border_color=NAVY_DARK)
    pipe_box = s3.shapes.add_textbox(Inches(1.0), Inches(6.0), Inches(11.3), Inches(0.9))
    ptf = pipe_box.text_frame
    ptf.word_wrap = True
    p = ptf.paragraphs[0]
    p.text = "END-TO-END PIPELINE: Raw Ingestion (108.87M rows) ──> Controlled Corruption Injection (5 seeds) ──> Data Quality Validation (GE) ──> Automated Quarantine ──> Downstream Regressor (HistGradientBoosting)"
    p.font.size = Pt(11.5)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p_sub = ptf.add_paragraph()
    p_sub.text = "Rigorous Protocol: Suite validation verified on full 108.87M rows; injection and ML experiments on N = 100,000 batches with 5 seeds."
    p_sub.font.size = Pt(10.5)
    p_sub.font.color.rgb = RGBColor(148, 163, 184)

    add_notes(s3, "On Slide 3, we detail our experimental scale. Rather than using toy synthetic benchmarks, we tested on two massive real-world production datasets totaling over 132 million records. Dataset A is the NYC Taxi dataset spanning 3 full years from 2021 to 2023 with 108.87 million rows. Dataset B is Amazon Reviews 2023 containing 23.75 million reviews. We designed an end-to-end pipeline from chunked ingestion to systematic error injection, validation, quarantine, and downstream gradient boosting evaluation.")

    # =========================================================================
    # SLIDE 4: SYSTEMATIC ERROR INJECTIONS (5 FAILURE MODES)
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_header(s4, "Systematic Error Injection: 5 Realistic Failure Modes")

    cards_data = [
        ("Missing Values (NaN)", "STRUCTURAL", "Simulates sensor connection drops, null JSON payloads, and ingestion serialization faults.", "Columns: passenger_count, helpful_vote | Imputation bias distortion"),
        ("Duplicate Records", "STRUCTURAL", "Simulates message replay attacks, idempotent pipeline re-runs, and network retries.", "Exact tuple duplication at rate alpha | Over-weights frequent paths"),
        ("Timestamp Inversions", "TEMPORAL", "Simulates clock drift, out-of-order event streaming, and negative duration anomalies.", "Swaps pickup & dropoff timestamps | Violates chronological causality"),
        ("Unit Fare ($ to Cents)", "NUMERICAL", "Simulates currency & denomination mismatch when financial microservices shift $ to cents.", "Multiplies fare_amount by 100 ($15 -> $1500) | Extreme gradient shock"),
        ("Unit Distance & Inversion", "SEMANTIC (BLIND SPOT)", "Simulates unit mismatch (miles to km, x1.609) and sentiment fraud (rating r -> 6 - r).", "Corrupted values stay strictly within legal range! Undetected by range checks!")
    ]

    for i, (title, cat, desc, detail) in enumerate(cards_data):
        top_pos = Inches(1.5 + i * 1.05)
        is_highlight = (i == 4)
        c_bg = RGBColor(254, 242, 242) if is_highlight else LIGHT_BG
        c_border = RED_ACCENT if is_highlight else BORDER_COLOR
        add_card(s4, Inches(0.8), top_pos, Inches(11.7), Inches(0.95), bg_color=c_bg, border_color=c_border)
        
        tbox = s4.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.08), Inches(11.3), Inches(0.8))
        tf = tbox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = f"{i+1}. {title} "
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = RED_ACCENT if is_highlight else NAVY_PRIMARY
        
        run_badge = p.add_run()
        run_badge.text = f" [{cat}] "
        run_badge.font.size = Pt(10)
        run_badge.font.bold = True
        run_badge.font.color.rgb = GOLD_ACCENT if not is_highlight else RED_ACCENT
        
        run_desc = p.add_run()
        run_desc.text = f" — {desc}"
        run_desc.font.size = Pt(11.5)
        run_desc.font.color.rgb = SLATE_GRAY
        
        p2 = tf.add_paragraph()
        p2.text = detail
        p2.font.size = Pt(10.5)
        p2.font.color.rgb = NAVY_DARK if is_highlight else SLATE_GRAY
        p2.font.bold = is_highlight

    add_notes(s4, "Slide 4 explains the five data quality failure modes we injected. The first three are structural errors commonly studied: missing data, duplicate records, and timestamp inversions. The fourth is a large numerical error where dollars are converted to cents. But the fifth is our critical research focus: semantic unit errors and rating inversions. When miles are converted to kilometers, an 8-mile trip becomes 12.87 km, which easily passes standard range checks. In Amazon reviews, rating inversion turns 5-star praise into 1-star complaints while staying within the valid 1-to-5 range.")

    # =========================================================================
    # SLIDE 5: DATA QUALITY ARCHITECTURE (BASIC VS STATISTICAL)
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_header(s5, "Validation Architecture: Great Expectations Rule Design")

    # Basic Suite Card
    add_card(s5, Inches(0.8), Inches(1.5), Inches(5.6), Inches(5.3))
    b_box = s5.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.2), Inches(4.9))
    btf = b_box.text_frame
    btf.word_wrap = True
    p = btf.paragraphs[0]
    p.text = "Suite 1: Basic (Univariate Rules)"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = NAVY_PRIMARY

    basic_rules = [
        ("Range Bounding:", "expect_column_values_to_be_between(\n  'trip_distance', min_value=0, max_value=100)"),
        ("Non-Null Constraints:", "expect_column_values_to_not_be_null(\n  ['fare_amount', 'trip_distance'])"),
        ("Non-Negative Fares:", "expect_column_values_to_be_between(\n  'fare_amount', min_value=0, max_value=500)"),
        ("Evaluation Latency:", "Fast execution (~0.4s per 100k rows) but completely blind to cross-column relationships.")
    ]
    for r_k, r_v in basic_rules:
        pt = btf.add_paragraph()
        pt.space_before = Pt(10)
        pt.text = f"• {r_k}\n"
        pt.font.bold = True
        pt.font.size = Pt(12)
        pt.font.color.rgb = NAVY_DARK
        run = pt.add_run()
        run.text = r_v
        run.font.size = Pt(11)
        run.font.color.rgb = SLATE_GRAY

    # Statistical Suite Card
    add_card(s5, Inches(6.8), Inches(1.5), Inches(5.7), Inches(5.3))
    s_box = s5.shapes.add_textbox(Inches(7.0), Inches(1.7), Inches(5.3), Inches(4.9))
    stf = s_box.text_frame
    stf.word_wrap = True
    p = stf.paragraphs[0]
    p.text = "Suite 2: Statistical & Bivariate Rules"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = GREEN_ACCENT

    stat_rules = [
        ("Tariff Consistency Envelope:", "Enforces economic coupling: T_min(d) <= fare <= T_max(d).\nConditions on RatecodeID to prevent JFK flat-fare ($52/$70) false alarms."),
        ("Kinematic Speed Limit:", "Enforces physical realism: speed = distance / duration <= 65 mph (rejects instantaneous teleportation)."),
        ("Empirical Bayes Catalog Priors:", "For Amazon reviews: computes product catalog distribution; flags ratings that deviate significantly from verified customer priors."),
        ("Zero Leakage Guarantee:", "Reference thresholds derived strictly from disjoint reference batches (D_ref disjoint from D_test).")
    ]
    for r_k, r_v in stat_rules:
        pt = stf.add_paragraph()
        pt.space_before = Pt(8)
        pt.text = f"• {r_k}\n"
        pt.font.bold = True
        pt.font.size = Pt(12)
        pt.font.color.rgb = NAVY_DARK
        run = pt.add_run()
        run.text = r_v
        run.font.size = Pt(11)
        run.font.color.rgb = SLATE_GRAY

    add_notes(s5, "Slide 5 contrasts our two check suites implemented in Great Expectations. The Basic Suite uses standard univariate schema rules like trip distance between 0 and 100 miles. The Statistical Suite incorporates domain physics and economics. In NYC taxi, it calculates the kinematic speed to ensure no trip travels faster than 65 mph, and checks the tariff consistency envelope conditioned on RatecodeID so flat-fare airport trips are handled properly without false positives. In Amazon reviews, it uses empirical Bayes priors from product catalog histories.")

    # =========================================================================
    # SLIDE 6: EMPIRICAL FINDING 1: DETECTION RECALL (FIGURE 1 & 4A)
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_header(s6, "Finding 1: Detection Recall & The 0.0% Blind Spot")

    # Add Figure 1 Image
    fig1_path = "paper/figures/fig1_detection_recall.png"
    if os.path.exists(fig1_path):
        s6.shapes.add_picture(fig1_path, Inches(0.8), Inches(1.5), width=Inches(7.2))

    # Metrics Card on Right
    add_card(s6, Inches(8.3), Inches(1.5), Inches(4.2), Inches(5.3))
    m_box = s6.shapes.add_textbox(Inches(8.5), Inches(1.7), Inches(3.8), Inches(4.9))
    mtf = m_box.text_frame
    mtf.word_wrap = True
    p = mtf.paragraphs[0]
    p.text = "Key Empirical Metrics"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = NAVY_PRIMARY

    findings = [
        ("Structural Errors:", "100% Recall for both Basic & Statistical suites on Missing, Duplicate, and Time Inversion."),
        ("Unit Fare Shift ($500+):", "100% Recall (cents push values far past the $500 ceiling)."),
        ("THE BLIND SPOT (Unit Distance):", "Basic Suite = EXACTLY 0.0% RECALL across all 5 seeds and all rates (1% to 20%)."),
        ("Statistical Suite Breakthrough:", "96.3% Recall on unit distance via kinematic and tariff envelope bounds!"),
        ("Cross-Domain (Amazon Reviews):", "Basic Suite = 0.0% Recall on rating inversion ($r -> 6-r$); Statistical Suite catches 65.6%!")
    ]
    for fk, fv in findings:
        pt = mtf.add_paragraph()
        pt.space_before = Pt(8)
        pt.text = f"• {fk} "
        pt.font.bold = True
        pt.font.size = Pt(11.5)
        pt.font.color.rgb = RED_ACCENT if "BLIND SPOT" in fk else NAVY_DARK
        run = pt.add_run()
        run.text = fv
        run.font.bold = False
        run.font.size = Pt(11)
        run.font.color.rgb = SLATE_GRAY

    add_notes(s6, "Slide 6 presents our first major empirical finding, depicted in Figure 1. Both basic and statistical checks achieve 100% recall on missing values, duplicates, and extreme fare shifts. But notice the fifth panel: for unit distance errors (miles logged as kilometers), the Basic Suite has exactly 0.0% recall across every error rate. Because the transformed numbers stay under 100 miles, range rules miss every single corrupted trip. In contrast, our statistical suite catches 96.3% of them with high precision.")

    # =========================================================================
    # SLIDE 7: EMPIRICAL FINDING 2: SCALABILITY & LINEAR RUNTIME (FIGURE 2)
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_header(s7, "Finding 2: Big Data Scalability (108.87 Million Rows)")

    # Add Figure 2 Image
    fig2_path = "paper/figures/fig2_runtime_scaling.png"
    if os.path.exists(fig2_path):
        s7.shapes.add_picture(fig2_path, Inches(0.8), Inches(1.5), width=Inches(6.6))

    # Metrics Card on Right
    add_card(s7, Inches(7.7), Inches(1.5), Inches(4.8), Inches(5.3))
    s_box = s7.shapes.add_textbox(Inches(7.9), Inches(1.7), Inches(4.4), Inches(4.9))
    stf = s_box.text_frame
    stf.word_wrap = True
    p = stf.paragraphs[0]
    p.text = "Throughput & Scaling Audit"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = NAVY_PRIMARY

    scale_stats = [
        ("Linear O(N) Complexity:", "Validation runtime scales strictly linearly across all 36 monthly partitions from 1M to 108.87M rows."),
        ("Great Expectations Benchmark:", "Validates all 108.87M records in 443.85 seconds (~7.4 minutes), sustaining ~245,000 rows/second."),
        ("Vectorized Engine Comparison:", "Polars/PyArrow columnar scan validates the same 108.87M rows in 7.09 seconds (15.36M rows/s)."),
        ("Bounded Memory Footprint:", "Peak RAM strictly constrained between 250 MB and 450 MB via partitioned chunked execution (prevents OOM)."),
        ("Production Feasibility:", "Enables continuous CI/CD data auditing inside real-world hourly ELT pipelines.")
    ]
    for sk, sv in scale_stats:
        pt = stf.add_paragraph()
        pt.space_before = Pt(8)
        pt.text = f"• {sk} "
        pt.font.bold = True
        pt.font.size = Pt(11.5)
        pt.font.color.rgb = GREEN_ACCENT if "Benchmark" in sk or "Vectorized" in sk else NAVY_DARK
        run = pt.add_run()
        run.text = sv
        run.font.bold = False
        run.font.size = Pt(11)
        run.font.color.rgb = SLATE_GRAY

    add_notes(s7, "Slide 7 addresses pipeline scalability. We ran our complete validation suite over the entire 36-month NYC Taxi dataset containing 108.87 million rows. As Figure 2 shows, execution is strictly linear O(N). Great Expectations validates the entire 108 million records in 443.85 seconds—under 7.5 minutes—sustaining 245,000 rows per second. When offloaded to Polars, the vectorized scan takes only 7.09 seconds at 15.36 million rows per second. Memory is bounded under 450 MB, proving this is fully production-ready.")

    # =========================================================================
    # SLIDE 8: EMPIRICAL FINDING 3: DISPARATE SUBGROUP HARM (FIGURE 3A)
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_header(s8, "Finding 3: Aggregates Understate Localized Subgroup Damage")

    # Add Figure 3 Image
    fig3_path = "paper/figures/fig3_accuracy_degradation.png"
    if os.path.exists(fig3_path):
        s8.shapes.add_picture(fig3_path, Inches(0.8), Inches(1.5), width=Inches(7.2))

    # Metrics Card on Right
    add_card(s8, Inches(8.3), Inches(1.5), Inches(4.2), Inches(5.3))
    d_box = s8.shapes.add_textbox(Inches(8.5), Inches(1.7), Inches(3.8), Inches(4.9))
    dtf = d_box.text_frame
    dtf.word_wrap = True
    p = dtf.paragraphs[0]
    p.text = "Subgroup Disparity Analysis"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = RED_ACCENT

    harm_points = [
        ("The Core Phenomenon:", "'Aggregates Understate Localized Damage' — evaluating models only on citywide loss conceals catastrophic localized failures."),
        ("Unit Fare Explosion:", "Citywide uniform error increases MAE by +89.5%, but concentrating errors in Queens drives Queens MAE up by +118,828%!"),
        ("Unit Distance Asymmetry:", "Queens trip distance MAE surges by +153.1% (reaching +281.95% to +402.5% across seeds), while Manhattan remains insulated at +4.11%!"),
        ("Amazon Brand GE Harms:", "Rating inversion on GE appliances increases GE recommendation error by +44.1%, while overall catalog MAE only rises +8.4%!")
    ]
    for hk, hv in harm_points:
        pt = dtf.add_paragraph()
        pt.space_before = Pt(8)
        pt.text = f"• {hk} "
        pt.font.bold = True
        pt.font.size = Pt(11.5)
        pt.font.color.rgb = NAVY_DARK
        run = pt.add_run()
        run.text = hv
        run.font.bold = False
        run.font.size = Pt(11)
        run.font.color.rgb = SLATE_GRAY

    add_notes(s8, "Slide 8 shows our most striking machine learning finding: aggregates understate localized damage. When errors are distributed uniformly across New York City, citywide MAE rises moderately. But when errors are concentrated in a specific borough like Queens, Queens error explodes—by 153% for distance errors, and over 118,000% for fare errors. Yet Manhattan remains practically unaffected at +4.1%. In Amazon reviews, rating poisoning on GE products degrades GE error by 44.1% while catalog-wide error only budges 8.4%. If an engineer only looks at global loss, they will deploy a model that catastrophically harms a specific community or brand.")

    # =========================================================================
    # SLIDE 9: EMPIRICAL FINDING 4: AUTOMATED QUARANTINE REMEDIATION
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_header(s9, "Finding 4: Automated Quarantine Restores Model Reliability")

    # Add Demo Result Image (Live Demonstration Card)
    demo_path = "demo_result.png"
    if os.path.exists(demo_path):
        s9.shapes.add_picture(demo_path, Inches(0.8), Inches(1.5), width=Inches(7.2))

    # Metrics Card on Right
    add_card(s9, Inches(8.3), Inches(1.5), Inches(4.2), Inches(5.3))
    q_box = s9.shapes.add_textbox(Inches(8.5), Inches(1.7), Inches(3.8), Inches(4.9))
    qtf = q_box.text_frame
    qtf.word_wrap = True
    p = qtf.paragraphs[0]
    p.text = "Quarantine Remediation"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = GREEN_ACCENT

    quar_points = [
        ("The Quarantine Pattern:", "Flagged records are automatically isolated upstream before model ingestion, protecting gradient boosting trees from distorted splits."),
        ("NYC Fare Recovery:", "Quarantine reduces Queens fare prediction from $3,363 back to $4.72 (>99.9% recovery to baseline)."),
        ("NYC Distance Recovery:", "Reduces excess Queens MAE from +153.1% down to +56.8% (63.0% recovery)."),
        ("Amazon 100% Brand Recovery:", "Restores Brand GE prediction MAE from 1.053 stars straight back to 0.730 stars (-0.1% parity with baseline)."),
        ("Data Loss Tradeoff:", "Zero clean records discarded on basic checks; bounded ~24% false quarantine on semantic checks.")
    ]
    for qk, qv in quar_points:
        pt = qtf.add_paragraph()
        pt.space_before = Pt(8)
        pt.text = f"• {qk} "
        pt.font.bold = True
        pt.font.size = Pt(11.5)
        pt.font.color.rgb = GREEN_ACCENT if "Recovery" in qk else NAVY_DARK
        run = pt.add_run()
        run.text = qv
        run.font.bold = False
        run.font.size = Pt(11)
        run.font.color.rgb = SLATE_GRAY

    add_notes(s9, "Slide 9 presents the solution: Automated Quarantine. Instead of letting corrupted batches poison the training corpus, our statistical checks act as an upstream circuit breaker. As demonstrated in this live pipeline output, quarantining flagged records reduces Queens fare prediction error from $3,363 back down to $4.72—a greater than 99.9% recovery. For Amazon reviews, Brand GE error is restored completely back to baseline at 0.730 stars.")

    # =========================================================================
    # SLIDE 10: CONCLUSION & INDUSTRIAL RECOMMENDATIONS
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_header(s10, "Summary: 3 Engineering Rules for Production ML Systems")

    recs = [
        ("Rule 1: Ban Solo Range Checks in Ingestion Pipelines",
         "Univariate rules (e.g. distance in [0, 100]) provide an illusion of safety while missing 100% of unit conversion errors. Always couple them with bivariate physical and economic invariants (speed limits, tariff bounds, catalog priors).",
         NAVY_PRIMARY),
        ("Rule 2: Never Evaluate ML Models Solely on Global Aggregate Loss",
         "Global average metrics systematically mask localized demographic, regional, or brand-specific failures. Mandatory cohort slicing (e.g. evaluating Queens separately from Manhattan) is essential for AI safety and fairness.",
         RED_ACCENT),
        ("Rule 3: Enforce Automated Upstream Data Quarantine",
         "Treat data validation as an active circuit breaker rather than a passive logger. Automatically diverting flagged batches to quarantine stores prevents model poisoning, recovering 63% to 99.9% of predictive accuracy without retraining overhead.",
         GREEN_ACCENT)
    ]

    for i, (rtitle, rdesc, rcolor) in enumerate(recs):
        top_pos = Inches(1.5 + i * 1.55)
        add_card(s10, Inches(0.8), top_pos, Inches(11.7), Inches(1.4), bg_color=LIGHT_BG, border_color=BORDER_COLOR)
        rbox = s10.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.1), Inches(11.3), Inches(1.2))
        rtf = rbox.text_frame
        rtf.word_wrap = True
        p = rtf.paragraphs[0]
        p.text = rtitle
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = rcolor
        p2 = rtf.add_paragraph()
        p2.space_before = Pt(4)
        p2.text = rdesc
        p2.font.size = Pt(11.5)
        p2.font.color.rgb = SLATE_GRAY

    # Bottom Footer Card
    add_card(s10, Inches(0.8), Inches(6.3), Inches(11.7), Inches(0.7), bg_color=NAVY_DARK, border_color=NAVY_DARK)
    fbox = s10.shapes.add_textbox(Inches(1.0), Inches(6.35), Inches(11.3), Inches(0.55))
    ftf = fbox.text_frame
    p = ftf.paragraphs[0]
    p.text = "DELIVERABLES READY: Strictly 6-Page IEEE Paper | 19/19 Unit Tests Passing | Complete Open-Source Benchmark & Demos"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = WHITE

    add_notes(s10, "To conclude, our research delivers three concrete engineering rules for production machine learning: First, ban solo range checks and enforce bivariate invariants. Second, never evaluate models solely on global loss—always audit subgroup slices. Third, deploy automated upstream quarantine circuit breakers. All code, check suites, and the strictly 6-page IEEE paper are fully validated and reproducible. Thank you, and I look forward to your questions.")

    # Save
    prs.save(output_pptx)
    print(f"[Success] Created presentation: {output_pptx}")
    
    # Also save a copy to the user's Downloads folder
    dl_copy = os.path.expanduser(r"~\Downloads\Data_Quality_at_Scale_Presentation.pptx")
    try:
        prs.save(dl_copy)
        print(f"[Success] Saved user download copy: {dl_copy}")
    except Exception as e:
        print(f"[Warning] Could not save to downloads: {e}")

if __name__ == "__main__":
    create_deck()
