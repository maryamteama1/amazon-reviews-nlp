# Amazon Reviews: Rating–Sentiment Contradiction Detection

An end-to-end NLP project that detects inconsistencies between Amazon customer star ratings and the sentiment or content of their written reviews.

The project combines traditional machine learning, transformer-based models, hybrid prediction, and topic modeling to identify and analyze contradictory customer feedback.

## Table of Contents

1. Problem Statement
2. Project Workflow
3. Dataset and Labeling
4. Implemented Techniques
5. Modeling Architecture
6. Experiments and Results
7. Topic Modeling and Root-Cause Analysis
8. Streamlit Application
9. Repository Structure
10. Installation and Usage
11. Artifacts and Data Management
12. Limitations and Future Work

---

## 1. Problem Statement

Amazon reviews contain two complementary signals:

- **Star Rating:** The numerical score submitted by the customer (1–5).
- **Review Content:** The headline and written review describing the customer's experience.

These signals do not always agree.

Examples:
- A strongly negative review with a 5-star rating.
- A positive review with a 1-star rating.
- A headline whose meaning conflicts with the review body.

The project aims to:

- Detect rating–text contradictions.
- Compare traditional ML and transformer-based approaches.
- Combine multiple model predictions into a hybrid contradiction-risk score.
- Discover recurring themes among contradictory reviews.

## 2. Project Workflow

The project consists of four main stages:

1. **Data Preparation:** Cleaning and inspecting Amazon reviews, preparing sentiment-related fields, and generating synthetic contradiction examples.
2. **Traditional ML Baselines:** Using TF-IDF and n-gram features with Logistic Regression and Linear SVM.
3. **Transformer Modeling:** Training RoBERTa models for expected-rating prediction and contradiction classification.
4. **Inference and Root-Cause Analysis:** Combining model outputs, detecting contradictions, and discovering recurring topics using BERTopic.

## 3. Dataset and Labeling

The project uses the Amazon Fine Food Reviews dataset, containing approximately **568,454 reviews**.

Important features:

| Column | Description |
|---|---|
| Score | Original customer rating (1–5) |
| Summary | Review headline |
| Text | Full review body |
| ProductId | Product identifier |
| UserId | Customer identifier |
| Time | Review timestamp |

### Data Preparation

The preparation workflow includes:

- Missing-value inspection and handling.
- Duplicate inspection and filtering.
- Rating and sentiment analysis.
- Light and deep text cleaning.
- Train, validation, and test preparation.
- Creation of a separate real-review sample.

Sentiment categories:

| Rating | Sentiment |
|---|---|
| 1–2 | Negative |
| 3 | Neutral |
| 4–5 | Positive |

### Synthetic Contradiction Generation

Since the original dataset does not contain ground-truth contradiction labels, controlled synthetic examples are generated.

The baseline experiment uses a balanced dataset of **10,000 samples**:

| Split | Samples |
|---|---:|
| Training | 8,000 |
| Validation | 1,000 |
| Testing | 1,000 |
| **Total** | **10,000** |

Three contradiction patterns are considered:

- **Rating Inversion:** Reversing the rating polarity.
- **Rating Shift:** Moving a rating across the positive/negative boundary.
- **Headline Swap:** Replacing a review headline with one associated with an opposing sentiment.

These synthetic labels provide controlled training and evaluation examples but are not human-confirmed labels for naturally occurring contradictions.

## 4. Implemented Techniques

### Text Preprocessing and Feature Extraction

- HTML and URL cleanup.
- Light and deep text cleaning.
- TF-IDF Vectorization.
- Unigrams and Bigrams.
- Review body and headline representations.
- Rating-polarity interaction features.

### Traditional Machine Learning

- Logistic Regression.
- Linear Support Vector Machine (Linear SVM).
- Expected-rating prediction.
- Residual-based contradiction detection.

### Transformer-Based NLP

- RoBERTa fine-tuning.
- Five-class expected-rating prediction.
- Binary contradiction classification.
- Context-aware rating and text fusion.
- Hybrid prediction and calibration.

### Evaluation Techniques

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Macro-F1.
- ROC-AUC.
- PR-AUC.
- Mean Absolute Error (MAE).
- Expected Calibration Error (ECE).
- Confusion Matrix.
- Bootstrap confidence intervals.
- Paired model comparisons.

### Topic Modeling

- Latent Dirichlet Allocation (LDA).
- BERTopic.
- Sentence-Transformer embeddings.
- UMAP dimensionality reduction.
- HDBSCAN clustering.
- CountVectorizer for topic representation.

## 5. Modeling Architecture

The project uses two complementary transformer tracks.

### Track A — Expected Rating Prediction

**Input:** Review body only.

A RoBERTa model predicts a probability distribution over the five possible star ratings.

Instead of using only the most likely rating, the expected rating is calculated:

\[
\hat r = \sum_{k=1}^{5} k \times P(k \mid text)
\]

The rating residual is:

\[
\delta = |r - \hat r|
\]

Where:

- \(r\): Submitted rating.
- \(\hat r\): Expected rating predicted from review text.
- \(\delta\): Difference between submitted and expected ratings.

A validation-selected threshold is used to identify suspicious rating mismatches.

### Track B — Context-Aware Fusion

**Input:** Submitted rating, review headline, and review body.

The input is structured as:

`Rating: 5/5 | Headline: ... | Review: ...`

RoBERTa performs binary classification to predict whether the review contains a rating–text contradiction.

This approach captures contextual information and headline–body mismatches.

### Hybrid Contradiction Detector

The hybrid model combines two signals:

- Normalized rating residual from Track A.
- Contradiction probability from Track B.

A Logistic Regression model combines these signals to generate a final contradiction risk score.

The inference pipeline provides:

- Expected rating.
- Rating residual.
- Track B contradiction probability.
- Final risk score.
- Contradiction prediction.
- Mismatch pattern.
- Human-readable explanation.

## 6. Experiments and Results

### Traditional ML Baseline

Validation results on the balanced synthetic validation set:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.872 | 0.881 | 0.860 | 0.870 | 0.936 | 0.929 |
| **Linear SVM** | **0.878** | **0.886** | **0.868** | **0.877** | **0.937** | **0.930** |

Linear SVM achieved the highest validation F1-score.

### Feature Ablation

Comparison between different feature representations:

| Feature Representation | Accuracy | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| Text + Rating | 0.512 | 0.526 | 0.534 | 0.540 |
| **Text × Rating Polarity** | **0.872** | **0.870** | **0.936** | **0.929** |

Rating-polarity interaction features significantly improved contradiction detection.

### Final Baseline Test Results

| Approach | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Linear SVM** | **0.861** | **0.859** | **0.864** | **0.861** | **0.936** | **0.937** |
| Rating Residual | 0.715 | 0.704 | 0.742 | 0.722 | 0.793 | 0.830 |

The results are measured on the synthetic test set and should not be interpreted as performance on naturally occurring contradictions.

### Transformer Experiments

The transformer experiment notebook includes:

- Track A training and evaluation.
- Track B training and evaluation.
- Hybrid model training.
- Expected-rating MAE evaluation.
- Threshold selection.
- Calibration analysis.
- Comparison with traditional ML baselines.
- Bootstrap confidence intervals.
- Paired bootstrap comparisons.

Transformer metrics are reported through the experiment notebook rather than hard-coded here, so the latest completed run remains the source of truth.

## 7. Topic Modeling and Root-Cause Analysis

Two topic-modeling approaches are included.

### LDA

Latent Dirichlet Allocation is used to explore recurring themes in negative customer reviews.

### BERTopic

BERTopic is used to discover recurring themes among real reviews flagged by the contradiction detector.

The pipeline uses:

- Sentence embeddings from `all-MiniLM-L6-v2`.
- UMAP for dimensionality reduction.
- HDBSCAN for clustering.
- CountVectorizer for topic representation.

The analysis generates:

- Topic summaries.
- Representative review examples.
- Contradiction-pattern breakdowns.
- Topic visualizations.

## 8. Streamlit Application

The project includes a Streamlit interface.

Run it using:

```bash
streamlit run app/streamlit_app.py
```

Current application tabs:

| Tab | Status |
|---|---|
| Live Tester | UI placeholder |
| Batch CSV Analyzer | UI placeholder |
| Dataset Insights | Implemented |

### Dataset Insights

The implemented insights interface supports:

- Dataset summary KPIs.
- Contradiction pattern analysis.
- Topic summaries.
- Visualization display.
- Filtering flagged-review examples.

The complete insights content depends on the generated analysis files being available.

## 9. Repository Structure

```text
amazon-reviews-nlp/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── processed/
│
├── figures/
│
├── models/
│
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb
│   ├── 02_baseline_ml_and_topic_modeling.ipynb
│   ├── 03_transformer_sentiment.ipynb
│   └── 04_topic_modeling_summarization.ipynb
│
├── results/
│
├── src/
│   ├── inference.py
│   ├── preprocessing.py
│   ├── train_baseline.py
│   └── train_transformer.py
│
├── topics/
│
├── ARCHITECTURE.md
├── PROJECT_ROADMAP.md
├── README.md
├── requirements.txt
└── system_architecture_amazon_reviews_nlp.md
```

## 10. Installation and Usage

### Clone the Repository

```bash
git clone https://github.com/maryamteama1/amazon-reviews-nlp.git
cd amazon-reviews-nlp
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Notebooks

1. `01_eda_and_cleaning.ipynb` — Data exploration and preparation.
2. `02_baseline_ml_and_topic_modeling.ipynb` — Traditional ML baselines and LDA.
3. `03_transformer_sentiment.ipynb` — RoBERTa training and hybrid modeling.
4. `04_topic_modeling_summarization.ipynb` — Contradiction inference and BERTopic analysis.

A GPU runtime is recommended for transformer training.

### Run the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

## 11. Artifacts and Data Management

The project generates or uses:

- Prepared and synthetic datasets.
- TF-IDF vectorizers.
- Traditional ML model files.
- RoBERTa model checkpoints and tokenizers.
- Hybrid model parameters.
- Evaluation tables.
- Prediction CSV files.
- LDA and BERTopic outputs.
- Confusion matrices.
- Model comparison plots.
- Calibration plots.
- Topic visualizations.

Large datasets and trained checkpoints may be stored externally rather than committed to GitHub.

The inference pipeline requires the trained transformer model directories and hybrid parameters.

The Dataset Insights interface expects:

- `results/member4_insights_summary.json`
- `results/member4_flagged_sample.csv`
- `topics/member4_bertopic_summary.csv`
- Corresponding `member4_*.png` figures in `figures/`

## 12. Limitations and Future Work

Current limitations:

- Synthetic contradiction labels do not fully represent natural customer behavior.
- A human-annotated real-review evaluation set is still needed.
- Some product overlap across synthetic splits should be considered when interpreting model comparisons.
- TF-IDF models have limited contextual understanding.
- Topic modeling outputs require human interpretation.
- Live Tester and Batch CSV Analyzer still need their inference integration.
- Reproducible execution requires access to external datasets and trained model artifacts.

### Future Improvements

1. Complete Live Tester integration.
2. Complete Batch CSV Analyzer integration.
3. Record the latest transformer and hybrid model benchmarks.
4. Evaluate on a human-annotated real-review dataset.
5. Improve model explainability and prediction visualization.
6. Complete reproducible artifact and environment documentation.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- PyTorch
- Hugging Face Transformers
- RoBERTa
- Sentence-Transformers
- TF-IDF
- Logistic Regression
- Linear SVM
- LDA
- BERTopic
- UMAP
- HDBSCAN
- Streamlit

---

**Project Focus:** Natural Language Processing · Sentiment Analysis · Rating–Sentiment Contradiction Detection · Traditional Machine Learning · Transformer Models · Hybrid Modeling · Topic Modeling · BERTopic · Streamlit
