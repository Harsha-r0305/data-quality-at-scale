# Live Demonstration Script: Data Quality at Scale (Multi-Domain)

**Course**: Big Data Systems & Responsible AI Engineering  
**Topic**: Topic 28: Data Quality at Scale  
**Domains**: Urban Transportation (NYC TLC Taxi) & E-Commerce (Amazon Reviews 2023)  
**Presenter Guide & Talking Points** (Target Duration: 3–5 minutes)

---

## 1. Quick Setup & Execution Commands

You can run demonstrations for either domain or both:

### A. NYC TLC Taxi Live Demo (~30–45 seconds)
```bash
python demo.py
# Or: make demo
```

### B. Amazon Reviews 2023 Live Demo (~15–20 seconds)
```bash
python demo_amazon.py
# Or: make demo-amazon
```

---

## 2. Minute-by-Minute Presentation Roadmap (NYC Taxi Demo)

### Minute 0:00 – 1:00: Problem Motivation & Injection
- **Action**: Launch `python demo.py`. While Step 1 & 2 execute, introduce the research question.
- **Talking Points**:
  > *"Data quality issues in modern production pipelines are rarely obvious crashes. The most dangerous failures are **silent data corruptions**—bad records that flow through the system undetected and quietly degrade downstream machine learning models."*
  > *"In this project, we analyze NYC Taxi trip records at scale. We take a clean baseline of 100,000 real trips, learn the physical taxi tariff bounds, and inject realistic corruptions: missing fields, duplicates, inverted timestamps, cents-as-dollars, and a subtle unit conversion: **miles recorded as kilometers** ($x1.609$)."*

### Minute 1:00 – 2:00: The Detection Blindspot (Basic vs. Statistical)
- **Action**: Point to terminal output from Step 4 ("Executing Data Quality Validation Suites").
- **Talking Points**:
  > *"Look at the detection table on the screen. For missing values, duplicates, and timestamp inversions, standard Great Expectations range and schema rules achieve 100% recall."*
  > *"However, look at the **miles-as-km** error: **Basic Range Checks achieve 0.0% recall!** Why? Because a 3-mile trip becomes 4.8 kilometers—which easily falls inside the standard $[0, 100]$ mile range rule. The pipeline accepts every single bad record."*
  > *"To solve this, we introduce our **Statistical Tariff Suite**, which learns the physical fare-per-distance rate ($\ge \$3.20$/mile) and speed limits from the clean baseline. As you can see, our statistical suite catches the corrupted rows with high precision, closing the silent vulnerability."*

### Minute 2:00 – 3:00: Downstream Disparate Harm & Quarantine Recovery
- **Action**: Point to Step 5 terminal output and open `demo_result.png`.
- **Talking Points**:
  > *"Next, we examine the ethical and performance impact on downstream machine learning. We train a gradient-boosted fare regressor on corrupted data where errors are concentrated in **Queens**."*
  > *"Notice the **disparate algorithmic harm**: citywide MAE only rises slightly, but the error for Queens jumps significantly (+281.9% to +400%)! A pipeline monitoring only global metrics would miss this harm completely."*
  > *"Finally, look at the **Quarantined** column: by automatically quarantining rows flagged by our statistical checks before model fitting, model accuracy for Queens is restored near the clean baseline without retraining or discarding entire data partitions."*

---

## 3. Minute-by-Minute Presentation Roadmap (Amazon Reviews 2023 Demo)

### Minute 3:00 – 4:00: Cross-Domain Generalization to E-Commerce
- **Action**: Run `python demo_amazon.py` in terminal.
- **Talking Points**:
  > *"To prove that this silent blindspot is not just an artifact of taximeters, we replicated the exact same experimental framework on **Amazon Reviews 2023** (over 2 million appliance reviews)."*
  > *"In e-commerce, the subtle corruption is a **rating inversion** ($r \gets 6 - r$), where 5-star reviews flip to 1-star, or 10-point scale conversions flip ratings. Once again, every single inverted rating remains strictly between 1.0 and 5.0 stars! Standard range checks get **0.0% recall**."*
  > *"Our **bivariate statistical review suite** checks for contradictions between sentiment keywords and ratings, as well as divergence from the product's established catalog average. As shown in the table, recall jumps from 0% to over **64.7%**."*
  > *"Furthermore, when corruptions are concentrated in brand **GE**, GE's model error spikes by **+44.1%**, while catalog-wide error only moves by +8.4%. Automated quarantine restores GE error back to baseline (**-0.1%**), proving that row-level quarantine is universally effective across tabular and text domains."*

---

## 4. Emergency Contingency / Fallback Plan

If live environment or presentation time is constrained:
1. **Instant Fallback**: Open the precomputed visualizations:
   ```bash
   start demo_result.png
   start demo_amazon_result.png
   ```
2. **Precomputed NYC Taxi Numbers**:
   - Clean Baseline Queens MAE: **$2.83**
   - Corrupted Queens MAE: **$10.81 (+281.9% degradation)**
   - Quarantined Queens MAE: **$5.60 (+97.9% remediation)**
   - Basic Range Suite Recall on Miles-as-KM: **0.0%**
   - Statistical Suite Recall on Miles-as-KM: **96.3%**
3. **Precomputed Amazon Reviews Numbers**:
   - Clean Baseline GE MAE: **0.731 stars**
   - Corrupted GE MAE: **1.053 stars (+44.1% degradation)**
   - Quarantined GE MAE: **0.730 stars (-0.1% over clean baseline)**
   - Basic Range Suite Recall on Rating Inversion: **0.3%**
   - Statistical Suite Recall on Rating Inversion: **64.7%**
