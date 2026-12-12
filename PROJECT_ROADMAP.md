# Project Roadmap & Team Workflow

## 1. Project Overview
This project implements an end-to-end **Rating-Sentiment Contradiction Detection System** for Amazon Customer Reviews. The system identifies discrepancies between numerical star ratings and textual review content (e.g., high star ratings paired with negative feedback, or vice versa) and extracts the underlying causes of these inconsistencies.

### Label Construction Strategy
Because the raw dataset lacks ground-truth contradiction labels, evaluation and training rely on two curated datasets:
* **Synthetic Contradiction Dataset (10,000 samples):** Constructed from verified consistent reviews using controlled perturbations (rating inversion, subtle rating shifts, and headline-body swaps) to enable supervised training and quantitative benchmarking.
* **Gold Standard Evaluation Set (200 samples):** Manually annotated real-world reviews extracted from the original dataset to validate real-world precision.

---

## 2. Technical Pipeline

1. **Data Engineering & Synthetic Generation:**
   * Schema standardization, text normalization (preserving negation cues and punctuation for transformer models), and generation of balanced training/validation/test splits.
2. **Modeling & Benchmarking:**
   * **Baseline Model:** `TF-IDF` + `Logistic Regression` using rating residual thresholds ($\Delta = |r - \hat{r}| \ge \tau$).
   * **Track A — Expected Rating Residual (`RoBERTa`):** Predicts expected rating $\hat{r}$ from review text alone and measures divergence from the user-submitted rating $r$.
   * **Track B — Context-Aware Fusion (`RoBERTa`):** Jointly encodes `[Star Rating | Headline | Review Body]` to capture sarcasm and intra-review contradictions.
   * **Hybrid Ensemble:** Combines Track A residual scores and Track B classification probabilities into a unified contradiction score.
3. **Root-Cause Topic Modeling:**
   * Applies the trained ensemble across the full dataset to isolate real-world contradictions, followed by **BERTopic** clustering to categorize recurring failure modes (e.g., shipping issues, packaging defects, sizing mismatches).
4. **Application Deployment:**
   * A multi-tab **Streamlit** interface supporting single-review diagnostics, batch CSV analysis, and dataset-level topic insights.

---

## 3. Team Responsibilities & Deliverables

| Member | Notebook (`notebooks/`) | Source Module (`src/`) | Core Engineering Scope | Final Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **Member 1** | `01_eda_and_cleaning.ipynb` | `preprocessing.py` | Data cleaning pipelines, EDA visualizations (`reports/figures/`), and Synthetic Dataset generation | Repository documentation (`README.md`) and final presentation slides |
| **Member 2** | `02_baseline_ml_models.ipynb` | `train_baseline.py` | Baseline (`TF-IDF` + `LR`) implementation, Track A (`RoBERTa` Residual) fine-tuning, and threshold tuning | Core `streamlit_app.py` architecture and **Live Tester** tab |
| **Member 3** | `03_transformer_sentiment.ipynb` | `train_transformer.py` | Track B (`RoBERTa` Fusion) fine-tuning, Hybrid Ensemble calibration, and comparative model benchmarking | **Batch CSV Analyzer** tab in Streamlit |
| **Member 4** | `04_topic_modeling_summarization.ipynb` | `inference.py` | Full-dataset inference, **BERTopic** root-cause extraction, and rule-based explanation engine | Unified `ContradictionDetector` class and **Dataset Insights** tab in Streamlit |

* **Shared Validation Task:** Each team member annotates 50 real-world reviews to compile the 200-sample Gold Standard evaluation set.

---

## 4. Collaboration & Git Workflow

### Integration Protocol
* **Initial Sample Release:** Member 1 provides a 2,000-row preprocessed sample early in development so all downstream modeling and UI modules can be built and tested in parallel prior to full-scale training.
* **Large Artifact Storage:** Raw datasets (`.csv`) and trained model weights are excluded from Git via `.gitignore` and distributed through the shared Google Drive directory.

### Version Control Rules
Direct commits to `main` are prohibited. All development must follow the feature-branch workflow off `dev`:

```bash
# 1. Sync with the development branch
git checkout dev
git pull origin dev

# 2. Create a dedicated feature branch
git checkout -b feature/<task-name>

# 3. Commit and push changes
git add .
git commit -m "Concise description of changes"
git push origin feature/<task-name>