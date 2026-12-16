# Amazon Reviews: Rating–Sentiment Contradiction Detection

An NLP project that investigates whether Amazon customer reviews' written content agrees with their numerical star ratings, and explores recurring themes in negative customer feedback.

> **Current Status:** The repository currently includes data exploration and preprocessing, traditional machine learning baselines, an expected-rating residual experiment, LDA topic modeling, saved models, evaluation results, and visualizations. Transformer-based models and the Streamlit application are planned but are not implemented in the current repository snapshot.

---

## Table of Contents

- [Problem Overview](#problem-overview)
- [Project Objectives](#project-objectives)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Implemented Models](#implemented-models)
- [Results](#results)
- [Negative Review Topic Analysis](#negative-review-topic-analysis)
- [Visualizations](#visualizations)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
- [Saved Artifacts](#saved-artifacts)
- [Limitations and Future Work](#limitations-and-future-work)

---

## Problem Overview

Customer reviews provide two important types of feedback:

- **Star Rating:** A numerical score from 1 to 5.
- **Review Text:** The customer's written description of their experience.

Sometimes these two signals contradict each other. For example:

- A review contains strongly negative language but has a 5-star rating.
- A review expresses positive opinions but has a 1-star rating.
- A review headline and its body express different sentiments.

This project aims to investigate these inconsistencies using NLP techniques and machine learning models.

It also explores negative customer reviews to identify recurring complaint themes and understand the main reasons behind customer dissatisfaction.

## Project Objectives

1. Explore and preprocess Amazon customer reviews.
2. Construct synthetic examples of rating–sentiment contradictions.
3. Extract textual features using TF-IDF and N-grams.
4. Train and compare traditional machine learning models.
5. Evaluate an expected-rating residual approach.
6. Discover recurring complaint themes using LDA topic modeling.
7. Save trained models, evaluation results, and visualizations.

## Dataset

The project uses an Amazon Customer Reviews dataset containing:

- **568,454 original reviews**
- **10 original columns**

Main columns include:

| Column | Description |
|---|---|
| `Score` | Customer star rating (1–5) |
| `Summary` | Review headline |
| `Text` | Full review text |
| `ProductId` | Product identifier |
| `UserId` | Customer identifier |
| `Time` | Review timestamp |

### Data Cleaning and Preprocessing

The initial EDA and cleaning notebook performs:

- Missing-value analysis.
- Duplicate detection and removal.
- Invalid record filtering.
- Sentiment label creation.
- Text normalization.
- Train, validation, and test splitting.

Sentiment labels are defined as:

| Rating | Sentiment |
|---|---|
| 1–2 | Negative |
| 3 | Neutral |
| 4–5 | Positive |

After the main cleaning stage, the dataset contains approximately **393,871 rows**.

Two text-cleaning approaches are prepared:

**1. Light Cleaning**
- Removes HTML tags.
- Removes URLs.
- Normalizes extra whitespace.
- Preserves punctuation, casing, and stopwords.

**2. Deep Cleaning**
- Converts text to lowercase.
- Removes punctuation and numbers.
- Removes English stopwords.
- Applies lemmatization.

A separate sample of 20,000 real reviews is reserved with its original ratings unchanged.

### Synthetic Contradiction Dataset

Since the original dataset does not contain explicit contradiction labels, controlled synthetic examples are generated.

The traditional ML experiment uses a balanced dataset of 10,000 samples:

| Split | Samples |
|---|---:|
| Training | 8,000 |
| Validation | 1,000 |
| Test | 1,000 |
| **Total** | **10,000** |

Three contradiction patterns are generated:

1. **Rating Inversion:** Switching positive ratings to negative ratings and vice versa.
2. **Rating Shift:** Moving ratings across the positive/negative boundary (2 ↔ 4).
3. **Headline Swap:** Replacing a review headline with one from a review expressing the opposite sentiment.

The synthetic dataset contains equal numbers of consistent and contradictory examples.

These labels are artificially generated for controlled model training and evaluation; they are not human-confirmed labels for naturally occurring contradictions.

---

## Methodology

### 1. Exploratory Data Analysis and Preprocessing

Notebook: `notebooks/01_eda_and_cleaning.ipynb`

This stage includes:

- Dataset inspection.
- Missing-value and duplicate analysis.
- Rating distribution analysis.
- Review length analysis.
- Sentiment label generation.
- Text cleaning.
- Dataset splitting.

### 2. TF-IDF and N-gram Feature Extraction

Notebook: `notebooks/02_baseline_ml_and_topic_modeling.ipynb`

TF-IDF is used to represent review text numerically.

Both unigrams and bigrams are included to capture individual words and short phrases such as:

- `good`
- `not good`
- `very bad`

Main configuration:

| Parameter | Review Body | Headline |
|---|---:|---:|
| Maximum Features | 30,000 | 10,000 |
| N-gram Range | (1, 2) | (1, 2) |
| Minimum Document Frequency | 2 | 2 |
| Maximum Document Frequency | 0.9 | 0.9 |
| Sublinear TF | True | True |

The vectorizers are fitted on the training data only.

### 3. Rating–Text Interaction Features

The project uses rating-polarity interaction features to capture the relationship between review wording and its star rating.

Rating polarity is defined as:

- +1 for ratings 4 and 5.
- -1 for ratings 1 and 2.

The TF-IDF representation is multiplied by this polarity signal.

A plain text-plus-rating representation is also tested for comparison.

### 4. Traditional Machine Learning Models

Two supervised classification models are implemented:

- Logistic Regression
- Linear Support Vector Machine (Linear SVM)

Models are trained using the same feature representation and evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

The validation set is used for model selection, while the test set is reserved for final evaluation.

### 5. Expected Rating Residual Experiment

A separate approach predicts the expected star rating using review text alone.

The absolute difference between the submitted rating and the predicted expected rating is calculated:

`Residual = |Submitted Rating - Expected Rating|`

A review is flagged when its residual reaches a selected threshold.

The threshold is selected using validation data.

This approach uses the review body only, so it cannot detect headline-swap contradictions.

### 6. Topic Modeling with LDA

Latent Dirichlet Allocation (LDA) is applied to 20,000 negative reviews to discover recurring themes.

Different topic counts are evaluated using UMass coherence.

Five topics are selected in the saved experiment.

The topics are interpreted using their keywords and representative reviews.

---

## Implemented Models

| Component | Status |
|---|---|
| TF-IDF and N-gram features | Implemented |
| Rating-polarity interaction features | Implemented |
| Logistic Regression | Implemented |
| Linear SVM | Implemented |
| Expected-rating residual baseline | Implemented |
| LDA topic modeling | Implemented |
| RoBERTa expected-rating model | Planned |
| RoBERTa multimodal fusion model | Planned |
| BERTopic root-cause analysis | Planned |
| Streamlit application | Planned |

---

## Results

### Validation Results

The following results were obtained on the balanced validation set of 1,000 samples.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.872 | 0.881 | 0.860 | 0.870 | 0.936 | 0.929 |
| Linear SVM | **0.878** | **0.886** | **0.868** | **0.877** | **0.937** | **0.930** |

Linear SVM achieved the highest validation F1-score and was selected for final test evaluation.

The difference between the two models is relatively small.

### Feature Ablation Results

The experiment compares two feature representations:

| Feature Representation | Accuracy | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| Text + Rating Side by Side | 0.512 | 0.526 | 0.534 | 0.540 |
| Text × Rating Polarity | **0.872** | **0.870** | **0.936** | **0.929** |

The interaction-based representation significantly improves validation performance compared with simply combining text and rating features side by side.

### Final Test Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Linear SVM | **0.861** | **0.859** | **0.864** | **0.861** | **0.936** | **0.937** |
| Rating Residual (τ = 0.8) | 0.715 | 0.704 | 0.742 | 0.722 | 0.793 | 0.830 |

The Linear SVM achieved the best overall performance on the synthetic test set.

**Important:** These metrics measure performance on artificially generated, balanced contradiction examples. They should not be interpreted as real-world performance on naturally occurring Amazon reviews.

The human-annotated Gold Standard evaluation set described in the project plan has not yet been evaluated in the current baseline notebook.

---

## Negative Review Topic Analysis

LDA identifies five main topics in the negative review sample.

| Topic | Identified Theme |
|---|---|
| 0 | Pet Food & Formula Changes |
| 1 | Ingredients & High Sugar |
| 2 | Coffee, Tea & Beverage Taste |
| 3 | Shipping, Packaging & Pricing |
| 4 | Meal & Sauce Taste/Texture |

### Largest Complaint Groups

| Topic | Number of Reviews | Percentage |
|---|---:|---:|
| Shipping, Packaging & Pricing | 5,358 | 26.8% |
| Coffee, Tea & Beverage Taste | 4,623 | 23.1% |
| Meal & Sauce Taste/Texture | 4,235 | 21.2% |

These topics provide an exploratory overview of recurring themes in negative customer feedback.

Each review is assigned its strongest topic, although one review may contain multiple complaints.

---

## Visualizations

The following figures are included in the repository under the `figures/` directory.

### 1. Data Distribution

![Member 1 Data Distribution](figures/member1_distribution.png)

### 2. Logistic Regression Confusion Matrix

![Logistic Regression Confusion Matrix](figures/confusion_val_Logistic_Regression.png)

### 3. Linear SVM Confusion Matrix

![Linear SVM Confusion Matrix](figures/confusion_val_Linear_SVM.png)

### 4. Model Comparison

![Model Comparison](figures/model_comparison.png)

### 5. Precision–Recall Analysis

![Precision Recall Curve](figures/precision_recall.png)

### 6. Final Test Confusion Matrices

![Test Confusion Matrices](figures/confusion_test.png)

### 7. Rating Residual Threshold

![Residual Threshold](figures/residual_threshold.png)

### 8. Negative Review Topic Distribution

![Topic Distribution](figures/topic_distribution.png)

---

## Repository Structure

```text
amazon-reviews-nlp/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── processed/
│       ├── representative_reviews.csv
│       ├── synthetic_test.csv
│       ├── synthetic_train.csv
│       └── synthetic_val.csv
│
├── figures/
│   ├── confusion_test.png
│   ├── confusion_val_Linear_SVM.png
│   ├── confusion_val_Logistic_Regression.png
│   ├── member1_distribution.png
│   ├── model_comparison.png
│   ├── precision_recall.png
│   ├── residual_threshold.png
│   └── topic_distribution.png
│
├── models/
│   ├── lda_topics.joblib
│   ├── linear_svm.joblib
│   ├── logistic_regression.joblib
│   ├── rating_residual.joblib
│   └── tfidf_vectorizers.joblib
│
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb
│   ├── 02_baseline_ml_and_topic_modeling.ipynb
│   ├── 03_transformer_sentiment.ipynb
│   └── 04_topic_modeling_summarization.ipynb
│
├── results/
│   ├── feature_ablation_val.csv
│   ├── model_comparison_val.csv
│   ├── test_predictions.csv
│   └── test_results.csv
│
├── src/
│   ├── __init__.py
│   ├── inference.py
│   ├── preprocessing.py
│   ├── train_baseline.py
│   └── train_transformer.py
│
├── topics/
│   ├── negative_reviews_with_topics.csv
│   └── topic_keywords.csv
│
├── ARCHITECTURE.md
├── PROJECT_ROADMAP.md
├── README.md
└── system_architecture_amazon_reviews_nlp.md
```

---

## How to Run

### Requirements

The current baseline notebook uses:

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- SciPy
- joblib
- NLTK

### Dataset Setup

1. Obtain the original Amazon customer reviews CSV.
2. Place it in the expected data directory.
3. Run `01_eda_and_cleaning.ipynb`.
4. Make sure the prepared train, validation, test, and real-review CSV files are available in the directory configured by the second notebook.
5. Run `02_baseline_ml_and_topic_modeling.ipynb` from beginning to end.

The second notebook generates the balanced synthetic dataset, trains the traditional models, evaluates their performance, performs the residual experiment, and runs LDA topic modeling.

**Note:** The notebooks currently use local relative paths. You may need to adjust `DATA_DIR` and `OUTPUT_DIR` depending on your environment.

---

## Saved Artifacts

The repository contains:

- Trained Logistic Regression model.
- Trained Linear SVM model.
- TF-IDF vectorizers.
- Expected-rating residual model.
- Trained LDA model.
- Validation and test result CSV files.
- Synthetic test predictions.
- Negative review topic assignments.
- Topic keywords.
- Eight evaluation and analysis figures.

The saved classifier requires the same preprocessing and feature-construction functions used during training.

---

## Limitations and Future Work

### Current Limitations

- Synthetic contradictions do not fully represent real-world review inconsistencies.
- The source reviews are assumed to be consistent when synthetic examples are generated.
- Real-world evaluation using the human-annotated Gold Standard set is still pending.
- Linear TF-IDF models have limited ability to understand sarcasm, mixed opinions, and long-range context.
- Three-star reviews are excluded from the current contradiction-classification experiment.
- LDA topics are exploratory and may combine product categories with complaint causes.

### Planned Improvements

1. Evaluate the models using the human-annotated real-review dataset.
2. Implement RoBERTa-based expected-rating prediction.
3. Implement multimodal fusion using star rating, headline, and review body.
4. Compare traditional topic modeling with BERTopic.
5. Develop an inference and explanation module.
6. Complete the Streamlit application for interactive review analysis and batch processing.
7. Add a complete requirements file and reproducible environment setup.

---

## Project Documentation

- [System Architecture](ARCHITECTURE.md)
- [Project Roadmap](PROJECT_ROADMAP.md)
- [System Architecture Specification](system_architecture_amazon_reviews_nlp.md)
- [EDA and Data Preparation Notebook](notebooks/01_eda_and_cleaning.ipynb)
- [Traditional ML and Topic Modeling Notebook](notebooks/02_baseline_ml_and_topic_modeling.ipynb)

---

**Project Focus:** NLP, Traditional Machine Learning, Sentiment Analysis, Rating–Text Contradiction Detection, and Topic Modeling.
