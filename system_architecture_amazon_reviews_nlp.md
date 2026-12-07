# 🏗️ System Architecture: Amazon Customer Reviews NLP System

This document outlines the technical architecture, data flow, and design decisions behind the **End-to-End Customer Feedback Intelligence System**.

---

## 📐 1. High-Level Architecture Diagram

The following diagram illustrates the complete end-to-end pipeline, from raw data ingestion to interactive deployment. *(Rendered natively by GitHub via Mermaid).*

```mermaid
flowchart TD
    subgraph L1 [Layer 1: Data Ingestion & Storage]
        A[(Amazon_Customer_Reviews.csv)] --> B[Data Validation & Schema Check]
    end

    subgraph L2 [Layer 2: NLP Preprocessing & Feature Engineering]
        B --> C[Text Cleaning: HTML Tags, URLs, Noise Removal]
        C --> D{Target Model Type?}
        D -->|Traditional ML| E[Stopwords Removal + Lemmatization]
        D -->|Transformers| F[Raw Cased/Uncased Context Preservation]
        E --> G[TF-IDF Vectorizer 1-2 N-grams]
        F --> H[Subword Tokenization: RoBERTa / BART]
    end

    subgraph L3 [Layer 3: Core Modeling Engine]
        G --> I[Baseline Classifier: Logistic Regression / Linear SVM]
        H --> J[Fine-Tuned Transformer: RoBERTa-base]
        F --> K[Filter Negative Reviews: 1 & 2 Stars]
        K --> L[Topic Modeling: BERTopic / LDA]
        F --> M[Abstractive Summarizer: BART-large-cnn]
    end

    subgraph L4 [Layer 4: Evaluation & Presentation]
        I & J --> N[Benchmarking: Macro F1-Score & Confusion Matrix]
        L --> O[Top Pain Points & Aspect Insights]
        M --> P[2-Line Product Pros & Cons Summary]
        N & O & P --> Q([Interactive Streamlit Web App])
    end

    style L1 fill:#f0f4f8,stroke:#334e68,stroke-width:2px
    style L2 fill:#e6fffa,stroke:#2c7a7b,stroke-width:2px
    style L3 fill:#ebf8ff,stroke:#2b6cb0,stroke-width:2px
    style L4 fill:#faf5ff,stroke:#6b46c1,stroke-width:2px
```

---

## 🧱 2. Architectural Layers Breakdown

### Layer 1: Data Ingestion & Validation
* **Input Source:** `Amazon_Customer_Reviews.csv` containing customer review texts (`review_body`), headlines (`review_headline`), and star ratings (`star_rating`).
* **Data Hygiene:** Drops missing values (`NaN`), removes duplicate reviews, and maps the 1–5 star ratings into 3 distinct sentiment classes:
  * **Negative:** 1–2 Stars
  * **Neutral:** 3 Stars
  * **Positive:** 4–5 Stars
* **Imbalance Handling:** Addresses the natural skew toward 5-star reviews using **Stratified Splitting**, **Class Weights**, or **Controlled Undersampling** to prevent majority-class bias.

---

### Layer 2: Dual-Track NLP Preprocessing
Because different NLP paradigms require different text representations, our pipeline splits into two specialized preprocessing tracks:

1. **Classical ML Track (`src/preprocessing.py`):**
   * Strips HTML tags (e.g., `<br />`), URLs, and special characters.
   * Applies lowercasing, **Stopword Removal**, and **Lemmatization** to reduce vocabulary dimensionality.
   * Extracts features using **TF-IDF** with `(1, 2)` N-grams to capture local negation phrases (e.g., *"not good"*).

2. **Deep Learning / Transformer Track:**
   * Performs minimal cleaning (removing HTML artifacts and broken encoding only).
   * **Preserves Stopwords and Punctuation**, as self-attention mechanisms in models like RoBERTa rely on full grammatical context to understand negation and sentiment shifts.

---

### Layer 3: Multi-Task Modeling Engine
Rather than relying on a single classifier, the core engine executes three complementary NLP tasks:

| Task | Model / Algorithm | Architectural Rationale |
| :--- | :--- | :--- |
| **1. Baseline Classification** | `TF-IDF` + `Logistic Regression` / `Linear SVM` | Fast, interpretable benchmark to establish a performance floor and perform error analysis. |
| **2. Deep Sentiment Analysis** | `roberta-base` (Fine-tuned) | Captures deep contextual semantics, sarcasm, and complex phrasing that bag-of-words models miss. |
| **3. Pain-Point Extraction** | `BERTopic` (or `LDA`) | Applied exclusively to **Negative Reviews (1–2 Stars)** to cluster complaints into actionable themes (e.g., *Shipping, Battery, Packaging*). |
| **4. Review Summarization** | `facebook/bart-large-cnn` | Condenses dozens of lengthy user reviews into concise, readable executive summaries. |

---

### Layer 4: Evaluation & Deployment
* **Evaluation Framework:** Since customer review datasets are inherently imbalanced, **Macro F1-Score** is used as the primary metric alongside **Confusion Matrices** (to inspect Neutral vs. Negative misclassification) and **ROUGE Scores** (for summarization quality).
* **Interactive UI (`app/streamlit_app.py`):** A lightweight web interface allowing users to:
  1. Test real-time sentiment predictions comparing the Baseline ML model vs. RoBERTa.
  2. Explore discovered complaint topics from negative reviews.
  3. Generate automated summaries for batches of product reviews.

---

## 🔄 3. Repository Code Mapping

To maintain a clean separation between experimentation and production code, the architecture maps directly to our repository structure:

* **`notebooks/`**: Exploratory data analysis (`01`), model experimentation (`02`, `03`), and topic/summarization prototyping (`04`).
* **`src/preprocessing.py`**: Reusable text cleaning pipelines shared across training and inference.
* **`src/train_baseline.py` & `src/train_transformer.py`**: Reproducible training scripts that serialize model weights to `models/`.
* **`src/inference.py`**: Unified prediction wrapper called by the frontend.
* **`app/streamlit_app.py`**: Presentation layer consuming `src/inference.py`.