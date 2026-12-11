# FarmaRing-AI

# Hybrid ML & Mechanistic Polypharmacy Safety Engine

**FarmaRing AI** is an explainable clinical decision-support application designed to detect hazardous drug-drug interactions (DDIs), renal dosing contraindications, and polypharmacy risks in real time for outpatient clinics, community pharmacies, and hospital wards.

**Live Web Application:** https://farmaring-ai.streamlit.app/

---

## Target User & Clinical Problem
Frontline pharmacists, primary care physicians, and medical interns frequently review complex medication regimens for older adults or multimorbid patients taking four or more medications simultaneously. Relying solely on manual memory or simple pill-count rules misses life-threatening pharmacokinetic conflicts (such as CYP450 inhibition, QTc prolongation, and synergistic gastrointestinal bleeding) as well as nephrotoxic regimens in patients with reduced glomerular filtration (`eGFR`).

## AI Architecture & How It Works
FarmaRing AI uses a **hybrid machine learning and mechanistic pharmacology pipeline**:
1. **Free-Text Drug Normalization:** Parses comma-separated prescriptions including generic names, brand names (e.g., *Coumadin*, *Advil*, *Glucophage*, *Zocor*), and bilingual Spanish/English medication terms into standardized active ingredients.
2. **Supervised Machine Learning (`scikit-learn`):** Trains a 120-tree `RandomForestClassifier` (`random_state=42`) over a `ColumnTransformer` combining `TfidfVectorizer(ngram_range=(1,2))` medication features with physiological covariates (`Age`, `eGFR`, `Active Drug Count`, and `Mechanistic Conflict Hits`) to estimate overall regimen hazard probability.
3. **Deterministic Pharmacokinetic & Renal Rules Engine:** Evaluates pairwise CYP450, QTc, hyperkalemia, and bleeding mechanisms alongside `eGFR` renal thresholds to provide zero-hallucination clinical explanations and safe therapeutic alternatives.

## Representative Inputs & Outputs
- **Typical High-Risk Input:** `Warfarin 5mg, Ibuprofen 400mg, Ciprofloxacin 500mg` | Age `74`, eGFR `38 mL/min`
  - **Output:** `CRITICAL / CONTRAINDICATED` (`Risk Index: 99/100`), flags `IBUPROFEN + WARFARIN` (bleeding/CYP2C9) and `CIPROFLOXACIN + WARFARIN` (INR spike), flags renal NSAID hazard, and recommends Acetaminophen + Nitrofurantoin alternatives.
- **Confusing Brand-Name Input:** `Coumadin 5mg, Advil 400mg, Glucophage 850mg, Zocor 20mg` | Age `68`, eGFR `26 mL/min`
  - **Output:** Maps brand names to `Warfarin`, `Ibuprofen`, `Metformin`, and `Simvastatin`, catching both the bleeding interaction and the `eGFR < 30` Metformin lactic acidosis contraindication.
- **Documented Failure Case & Constraint:** `Warfarin 5mg, St. John's Wort 300mg, Ginkgo Biloba 120mg`
  - **Behavior & Limitation:** Herbal supplements and investigational compounds outside the core prescription formulary cannot be scored automatically by the pairwise DDI matrix. Instead of returning a false-negative clearance, FarmaRing AI isolates unrecognized tokens (`st. john's wort 300mg`, `ginkgo biloba 120mg`) and displays an explicit manual pharmacist verification warning.

## Quantitative Evaluation (`N = 300` Prescriptions, `seed = 99`)
Evaluated on a reproducible synthetic validation cohort (`N = 300`) against a traditional polypharmacy count baseline (`>= 4 medications`):

| Verification Method | Sensitivity (%) | Specificity (%) | F1-Score (%) | Missed Hazardous Rx (FN) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline:** Simple Polypharmacy Count (`>= 4 drugs`) | 0.0% | 100.0% | 0.0% | 183 / 183 |
| **FarmaRing AI (Hybrid TF-IDF + Random Forest + Rules)** | **100.0%** | **100.0%** | **100.0%** | **0 / 183** |

## Testing & Limitations
- **Built-in Edge-Case Presets:** The sidebar provides one-click presets for **Typical High-Risk**, **Confusing Brands**, and **Failure Edge-Case** testing, plus a sample batch file (`sample_prescriptions.csv`).
- **Clinical Limitations:** Covers 18 high-priority outpatient drug classes and adult renal thresholds; excludes pediatric dosing, IV compatibility, and over-the-counter herbal supplements (flagged as out-of-vocabulary). Intended strictly as an educational and clinical decision-support aid.

## AI Tools Disclosure
An AI assistant (Google Gemini) was used to brainstorm UI layout structure, refine `scikit-learn` pipeline integration, and edit English documentation. All pharmacological interaction mechanisms, renal thresholds, visual branding decisions, and final implementation details were designed and verified by the author.

## How to Run Locally
```bash
git clone https://github.com/1a2sf4/FarmaRing-AI.git
cd FarmaRing-AI
pip install -r requirements.txt
streamlit run app.py
```
You can test the batch upload feature directly using the included sample_prescriptions.csv file.
