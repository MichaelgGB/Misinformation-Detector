# 🛡️ Misinformation Detection System - Comprehensive Technical Documentation

**Version**: 2.0  
**Last Updated**: January 21, 2026  
**Author**: Misinformation Detection Research Team

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement & Motivation](#2-problem-statement--motivation)
3. [System Architecture Overview](#3-system-architecture-overview)
4. [Data Strategy & Sources](#4-data-strategy--sources)
5. [Pipeline Stage 1: Data Collection](#5-pipeline-stage-1-data-collection)
6. [Pipeline Stage 2: Data Preprocessing](#6-pipeline-stage-2-data-preprocessing)
7. [Pipeline Stage 3: Feature Engineering](#7-pipeline-stage-3-feature-engineering)
8. [Pipeline Stage 4: Model Training](#8-pipeline-stage-4-model-training)
9. [Pipeline Stage 5: Model Explainability](#9-pipeline-stage-5-model-explainability)
10. [Pipeline Stage 6: Inference & Deployment](#10-pipeline-stage-6-inference--deployment)
11. [Interactive Dashboard](#11-interactive-dashboard)
12. [Google Colab Integration](#12-google-colab-integration)
13. [Evaluation Metrics & Results](#13-evaluation-metrics--results)
14. [Technical Decisions & Justifications](#14-technical-decisions--justifications)
15. [Limitations & Future Work](#15-limitations--future-work)
16. [Frequently Asked Questions (FAQ)](#16-frequently-asked-questions-faq)
17. [References](#17-references)

---

## 1. Executive Summary

### What is this project?

This project implements an **end-to-end machine learning pipeline** for detecting misinformation and fake news in text articles. The system combines classical Natural Language Processing (NLP) techniques with modern deep learning approaches to achieve robust classification performance.

### Key Achievements

| Component | Description |
|-----------|-------------|
| **Hybrid Feature Engineering** | TF-IDF (5,000 features) + Linguistic features (9 dimensions) + DistilBERT embeddings (768 dimensions) |
| **Multi-Model Ensemble** | Logistic Regression, Linear SVM, Random Forest, and Hybrid Neural Network |
| **Weak Supervision** | Snorkel-inspired labeling functions for unlabeled Kenyan news data |
| **Explainability** | SHAP (SHapley Additive exPlanations) for model interpretability |
| **Production Dashboard** | Interactive Streamlit application with dark/light themes |
| **GPU Acceleration** | Google Colab notebook for transformer-based training |

### Dataset Scale

- **Training Data**: ~45,000 labeled articles (Kaggle True.csv + Fake.csv combined)
- **Inference Data**: ~5,800 Kenyan news articles for real-world predictions
- **Balanced Classes**: Approximately 50% credible, 50% suspicious

---

## 2. Problem Statement & Motivation

### 2.1 The Misinformation Crisis

Misinformation spreads **6 times faster** than factual news on social media (MIT Study, 2018). In the Kenyan context, misinformation has been linked to:
- Electoral violence and ethnic tensions
- Public health crises (COVID-19 vaccine hesitancy)
- Economic manipulation through fake business news
- Social destabilization through sensationalized content

### 2.2 Why Automated Detection?

| Challenge | Manual Fact-Checking | Automated Detection |
|-----------|---------------------|---------------------|
| **Speed** | Hours to days | Milliseconds |
| **Scale** | ~100 articles/day | Millions of articles |
| **Consistency** | Human bias | Algorithmic consistency |
| **Cost** | High labor costs | One-time development |
| **24/7 Operation** | Limited | Continuous monitoring |

### 2.3 Project Objectives

1. **Primary**: Build an accurate classifier to distinguish credible news from misinformation
2. **Secondary**: Create explainable predictions that journalists can understand
3. **Tertiary**: Deploy a real-time monitoring system for Kenyan news sources
4. **Research**: Investigate transfer learning from global fake news datasets to Kenyan context

### 2.4 Research Questions

1. Can models trained on Western fake news datasets transfer to African news contexts?
2. What linguistic features are most indicative of misinformation?
3. How do transformer embeddings compare to classical TF-IDF features?
4. Can weak supervision effectively label unlabeled news articles?

---

## 3. System Architecture Overview

### 3.1 High-Level Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        MISINFORMATION DETECTION PIPELINE                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                               │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌────────────┐ │
│  │    STAGE 1   │    │    STAGE 2   │    │    STAGE 3   │    │   STAGE 4  │ │
│  │     Data     │───▶│    Prepro-   │───▶│   Feature    │───▶│   Model    │ │
│  │  Collection  │    │   cessing    │    │ Engineering  │    │  Training  │ │
│  └──────────────┘    └──────────────┘    └──────────────┘    └────────────┘ │
│         │                   │                   │                   │        │
│         ▼                   ▼                   ▼                   ▼        │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌────────────┐ │
│  │  RSS Feeds   │    │ Text Cleaning│    │   TF-IDF     │    │ Logistic   │ │
│  │  Web Scraping│    │ Tokenization │    │  Linguistic  │    │ Regression │ │
│  │  SQLite DB   │    │ Lemmatization│    │  Transformer │    │ SVM, RF    │ │
│  │              │    │ Weak Labels  │    │  Embeddings  │    │ Hybrid NN  │ │
│  └──────────────┘    └──────────────┘    └──────────────┘    └────────────┘ │
│                                                                               │
│  ┌──────────────┐    ┌──────────────┐                                        │
│  │    STAGE 5   │    │    STAGE 6   │                                        │
│  │  Explain-    │───▶│  Dashboard   │                                        │
│  │   ability    │    │  & Inference │                                        │
│  └──────────────┘    └──────────────┘                                        │
│         │                   │                                                 │
│         ▼                   ▼                                                 │
│  ┌──────────────┐    ┌──────────────┐                                        │
│  │    SHAP      │    │  Streamlit   │                                        │
│  │ Feature Imp. │    │ Real-time    │                                        │
│  │ Local Interp.│    │ Predictions  │                                        │
│  └──────────────┘    └──────────────┘                                        │
│                                                                               │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Technology Stack

| Layer | Technology | Why This Choice? |
|-------|------------|------------------|
| **Language** | Python 3.9+ | Industry standard for ML/NLP |
| **Data Processing** | Pandas, NumPy | Fast vectorized operations |
| **NLP** | NLTK, TextBlob | Mature, well-documented libraries |
| **Classical ML** | Scikit-learn | Robust implementations, easy to use |
| **Deep Learning** | PyTorch, Transformers | Flexible, strong GPU support |
| **Visualization** | Plotly, Streamlit | Interactive, web-based |
| **Explainability** | SHAP | State-of-the-art interpretability |

### 3.3 File Structure

```
Misinformation-Detector/
│
├── orchestrator.py              # 🎯 Master pipeline controller
├── data_collection.py           # Stage 1: RSS feed collection
├── preprocessing.py             # Stage 2: Text preprocessing + weak supervision
├── feature_engineering.py       # Stage 3: Feature extraction
├── model_training.py            # Stage 4: Model training
├── explainability.py            # Stage 5: SHAP explanations
├── dashboard.py                 # Stage 6: Streamlit dashboard
│
├── Misinformation_Detector_Colab.ipynb  # GPU training notebook
│
├── True.csv                     # Kaggle real news (23,481 articles)
├── Fake.csv                     # Kaggle fake news (21,417 articles)
├── training_data.csv            # Combined training data
├── kenyan_news_master.csv       # Kenyan news for inference
│
├── models/                      # Saved model files
│   ├── logistic_regression.pkl
│   ├── svm.pkl
│   ├── random_forest.pkl
│   ├── tfidf_vectorizer.pkl
│   └── baseline_results.json
│
├── features_*/                  # Extracted features
│   ├── classical_features.npz
│   ├── labels.npy
│   └── metadata.json
│
├── explanations/                # SHAP outputs
│   ├── logistic_regression_shap_values.npy
│   └── random_forest_shap_values.npy
│
├── logs/                        # Execution logs
└── requirements.txt             # Dependencies
```

---

## 4. Data Strategy & Sources

### 4.1 Training Data: Kaggle Fake News Dataset

**Source**: Kaggle "Fake and Real News Dataset"  
**URL**: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

| File | Articles | Label | Description |
|------|----------|-------|-------------|
| `True.csv` | 23,481 | Real (0) | Reuters news articles |
| `Fake.csv` | 21,417 | Fake (1) | Various unreliable sources |
| **Total** | **44,898** | **Balanced** | ~52% fake, ~48% real |

**Why This Dataset?**

1. **Large Scale**: 45K articles provide sufficient training data
2. **Balanced Classes**: Prevents model bias toward majority class
3. **Diverse Topics**: Politics, world news, business
4. **Ground Truth Labels**: Human-verified labels
5. **Industry Standard**: Widely used benchmark for comparison

**Data Columns**:
- `title`: Article headline
- `text`: Full article body
- `subject`: News category (politics, world news, etc.)
- `date`: Publication date

### 4.2 Inference Data: Kenyan News Collection

**Source**: Live RSS feeds from Kenyan news outlets  
**File**: `kenyan_news_master.csv`  
**Articles**: ~5,800+

#### Source Categories

**High Credibility Sources** (Established Media):
| Source | Feed URL | Type |
|--------|----------|------|
| The Standard | standardmedia.co.ke | National newspaper |
| Business Daily | businessdailyafrica.com | Financial news |
| Capital FM | capitalfm.co.ke | Radio/digital |
| The Star | the-star.co.ke | National newspaper |
| KNA | kenyanews.go.ke | Government wire |

**Medium Credibility** (Digital Natives):
| Source | Feed URL | Type |
|--------|----------|------|
| Tuko | tuko.co.ke | Digital-first |
| Kenyans.co.ke | kenyans.co.ke | Aggregator |
| Pulse Live | pulselive.co.ke | Entertainment/news |

**Low Credibility** (Tabloids):
| Source | Feed URL | Type |
|--------|----------|------|
| Ghafla | ghafla.com | Celebrity gossip |
| Nairobi Wire | nairobiwire.com | Viral content |
| Kahawa Tungu | kahawatungu.com | Entertainment |

**Why Include Low-Credibility Sources?**

Including tabloid sources is **intentional** for three reasons:
1. **Realistic Testing**: Real-world misinformation comes from such sources
2. **Training Data**: When using weak supervision, these sources help identify patterns
3. **Balanced Dataset**: Ensures both classes are represented

### 4.3 Data Quality Measures

| Quality Check | Implementation | Threshold |
|---------------|----------------|-----------|
| Minimum text length | `len(text) >= 300` | 300 characters |
| Maximum text length | `len(text) <= 10000` | 10,000 characters |
| Duplicate detection | SHA-256 hashing | Exact duplicates removed |
| Language filtering | English detection | Non-English removed |
| Empty content | `text.strip() != ""` | Empty articles removed |

---

## 5. Pipeline Stage 1: Data Collection

**File**: `data_collection.py`  
**Output**: `kenyan_news_master.csv`

### 5.1 What Happens in This Stage?

```
┌─────────────────────────────────────────────────────────────────┐
│                      DATA COLLECTION FLOW                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│    ┌──────────────┐         ┌──────────────┐                    │
│    │  RSS Feeds   │────────▶│  feedparser  │                    │
│    │  (17 sources)│         │  (parse XML) │                    │
│    └──────────────┘         └──────┬───────┘                    │
│                                    │                             │
│                                    ▼                             │
│                          ┌──────────────────┐                   │
│                          │   For each entry  │                   │
│                          │   extract:        │                   │
│                          │   - title         │                   │
│                          │   - link          │                   │
│                          │   - published date│                   │
│                          └────────┬─────────┘                   │
│                                   │                              │
│                                   ▼                              │
│                          ┌──────────────────┐                   │
│                          │  BeautifulSoup   │                   │
│                          │  (scrape full    │                   │
│                          │   article body)  │                   │
│                          └────────┬─────────┘                   │
│                                   │                              │
│                                   ▼                              │
│    ┌──────────────┐     ┌──────────────────┐                   │
│    │   SQLite DB  │◀────│  Deduplication   │                   │
│    │  (seen URLs) │     │  (SHA-256 hash)  │                   │
│    └──────────────┘     └────────┬─────────┘                   │
│                                   │                              │
│                                   ▼                              │
│                          ┌──────────────────┐                   │
│                          │  Master CSV      │                   │
│                          │  (append new)    │                   │
│                          └──────────────────┘                   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 Technical Implementation

**RSS Parsing with feedparser**:
```python
import feedparser

feed = feedparser.parse(rss_url)
for entry in feed.entries:
    title = entry.get('title', '')
    link = entry.get('link', '')
    published = entry.get('published', '')
```

**Why feedparser?**
- Handles malformed XML gracefully
- Parses multiple RSS versions (RSS 1.0, 2.0, Atom)
- Built-in date parsing
- No external dependencies

**Web Scraping with BeautifulSoup**:
```python
from bs4 import BeautifulSoup
import requests

response = requests.get(url, timeout=15)
soup = BeautifulSoup(response.content, 'html.parser')

# Extract article body
article_body = soup.find('article') or soup.find('div', class_='content')
text = article_body.get_text(separator=' ', strip=True)
```

**Why BeautifulSoup?**
- Handles broken HTML
- Multiple parser backends (lxml, html5lib)
- Intuitive CSS selector API
- Memory efficient

### 5.3 Deduplication Strategy

**Problem**: Same article may appear in multiple RSS feeds or be collected multiple times.

**Solution**: SHA-256 hash-based deduplication

```python
import hashlib

def generate_article_hash(title, url):
    """Generate unique hash for article."""
    content = f"{title.lower().strip()}:{url.strip()}"
    return hashlib.sha256(content.encode()).hexdigest()
```

**Why SHA-256?**
- Collision-resistant (practically impossible to have two different articles with same hash)
- Fast computation
- Fixed-length output (64 hex characters)

### 5.4 Rate Limiting & Politeness

```python
SLEEP_TIME = 1.5  # seconds between requests
REQUEST_TIMEOUT = 15  # seconds
MAX_RETRIES = 3
```

**Why Rate Limiting?**
- Respect server resources
- Avoid IP blocking
- Ethical web scraping practice
- Comply with robots.txt guidelines

---

## 6. Pipeline Stage 2: Data Preprocessing

**File**: `preprocessing.py`  
**Input**: Raw CSV with text and optional labels  
**Output**: Cleaned, tokenized text with weak labels

### 6.1 Preprocessing Pipeline Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                    TEXT PREPROCESSING PIPELINE                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│  │  Raw Text   │───▶│ Lowercase   │───▶│ Remove URLs │         │
│  │             │    │             │    │ & Emails    │         │
│  └─────────────┘    └─────────────┘    └──────┬──────┘         │
│                                               │                  │
│                                               ▼                  │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│  │ Lemmatized  │◀───│  Remove     │◀───│  Tokenize   │         │
│  │   Tokens    │    │  Stopwords  │    │  (NLTK)     │         │
│  └──────┬──────┘    └─────────────┘    └─────────────┘         │
│         │                                                        │
│         ▼                                                        │
│  ┌─────────────────────────────────────────────────────┐        │
│  │                LINGUISTIC FEATURES                    │        │
│  │  • word_count          • sentence_count              │        │
│  │  • avg_word_length     • avg_sentence_length         │        │
│  │  • punctuation_density • question_marks              │        │
│  │  • exclamation_marks   • capital_ratio               │        │
│  └─────────────────────────────────────────────────────┘        │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 6.2 Text Cleaning Operations

| Operation | What It Does | Why It Matters |
|-----------|--------------|----------------|
| **Lowercase** | "BREAKING NEWS" → "breaking news" | Normalizes case variations |
| **URL Removal** | Removes `http://...` patterns | URLs don't carry semantic meaning |
| **Email Removal** | Removes `user@email.com` | Personal data, not useful for classification |
| **Whitespace Normalization** | Multiple spaces → single space | Consistent tokenization |
| **Punctuation Removal** | Remove `.,!?;:` etc. | Reduces vocabulary, focuses on words |

### 6.3 Tokenization with NLTK

**What is Tokenization?**

Breaking text into individual words (tokens):
```
"The quick brown fox" → ["The", "quick", "brown", "fox"]
```

**Why NLTK's word_tokenize?**
```python
from nltk.tokenize import word_tokenize

text = "I can't believe it's not butter!"
tokens = word_tokenize(text)
# Result: ['I', 'ca', "n't", 'believe', "it", "'s", 'not', 'butter', '!']
```

NLTK handles:
- Contractions (`can't` → `ca` + `n't`)
- Possessives (`it's` → `it` + `'s`)
- Punctuation as separate tokens
- Multiple languages

### 6.4 Stopword Removal

**What are Stopwords?**

Common words that appear frequently but carry little meaning:
- Articles: the, a, an
- Prepositions: in, on, at, to
- Conjunctions: and, but, or
- Pronouns: I, you, he, she, it

**Why Remove Them?**
1. **Reduce noise**: "The president said the policy" → "president said policy"
2. **Reduce dimensionality**: Fewer unique words = smaller feature vectors
3. **Improve model focus**: Classifier focuses on content words

```python
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))
tokens = [w for w in tokens if w.lower() not in stop_words]
```

### 6.5 Lemmatization

**What is Lemmatization?**

Reducing words to their base/dictionary form:
- "running" → "run"
- "better" → "good"
- "studies" → "study"

**Lemmatization vs Stemming**:

| Aspect | Stemming | Lemmatization |
|--------|----------|---------------|
| **Method** | Rule-based suffix removal | Dictionary lookup |
| **Output** | May not be real word | Always real word |
| **Example** | "studies" → "studi" | "studies" → "study" |
| **Speed** | Faster | Slower |
| **Accuracy** | Lower | Higher |

**Why Lemmatization?**

We chose lemmatization (WordNetLemmatizer) because:
1. Produces valid English words
2. Better for interpretability
3. More accurate for TF-IDF features

```python
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()
lemmatizer.lemmatize("running", pos='v')  # "run"
lemmatizer.lemmatize("better", pos='a')   # "good"
```

### 6.6 Weak Supervision for Unlabeled Data

**The Problem**: Kenyan news articles don't have ground-truth labels.

**The Solution**: Weak Supervision using Labeling Functions (inspired by Snorkel)

**What is Weak Supervision?**

Instead of expensive manual labeling, we use heuristic rules (labeling functions) that programmatically assign labels. Each function "votes" and we aggregate votes.

```
┌─────────────────────────────────────────────────────────────────┐
│                    WEAK SUPERVISION FLOW                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│    ┌────────────────────────────────────────────────────────┐   │
│    │                  LABELING FUNCTIONS                      │   │
│    ├────────────────────────────────────────────────────────┤   │
│    │                                                          │   │
│    │  LF1: Source Credibility                                │   │
│    │       Standard Media → Credible (0)                     │   │
│    │       Ghafla, Nairobi Wire → Suspicious (1)             │   │
│    │                                                          │   │
│    │  LF2: Sensational Headlines                             │   │
│    │       "SHOCKING", "You won't believe" → Suspicious      │   │
│    │                                                          │   │
│    │  LF3: Emotional Manipulation                            │   │
│    │       High density of "outrage", "fury" → Suspicious    │   │
│    │                                                          │   │
│    │  LF4: Excessive Hedging                                 │   │
│    │       "allegedly", "reportedly" → Suspicious            │   │
│    │                                                          │   │
│    │  LF5: Biased Language                                   │   │
│    │       "always", "never", "everyone" → Suspicious        │   │
│    │                                                          │   │
│    │  LF6: Tabloid Source Pattern                            │   │
│    │       Source contains "ghafla", "udaku" → Suspicious    │   │
│    │                                                          │   │
│    └────────────────────────────────────────────────────────┘   │
│                              │                                   │
│                              ▼                                   │
│    ┌────────────────────────────────────────────────────────┐   │
│    │              VOTE AGGREGATION                            │   │
│    │                                                          │   │
│    │   Article → [LF1=0, LF2=-1, LF3=1, LF4=-1, LF5=0, LF6=-1]│   │
│    │   Votes:   Credible=2, Suspicious=1, Abstain=3          │   │
│    │   Result:  Credible (0) with confidence 0.67            │   │
│    │                                                          │   │
│    └────────────────────────────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

**Labeling Function Details**:

| Function | Rule | Returns |
|----------|------|---------|
| `lf_source_credibility` | Standard, BusinessDaily → 0 | 0, -1 |
| `lf_sensational_headline` | "shocking", "bombshell" → 1 | 0, 1, -1 |
| `lf_emotional_manipulation` | High "outrage" density → 1 | 0, 1, -1 |
| `lf_excessive_hedging` | Many "allegedly" → 1 | 1, -1 |
| `lf_bias_language` | "always", "never" → 1 | 1, -1 |
| `lf_tabloid_source` | Source contains tabloid keywords → 1 | 1, -1 |

**Return Values**:
- `0` = Credible (confident vote)
- `1` = Suspicious (confident vote)
- `-1` = Abstain (uncertain, don't vote)

---

## 7. Pipeline Stage 3: Feature Engineering

**File**: `feature_engineering.py`  
**Input**: Preprocessed text  
**Output**: Feature matrices (TF-IDF + Linguistic + Embeddings)

### 7.1 Feature Engineering Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    FEATURE ENGINEERING                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │                    CLASSICAL FEATURES                        ││
│  │                                                               ││
│  │  ┌─────────────────┐        ┌─────────────────┐             ││
│  │  │     TF-IDF      │        │   LINGUISTIC    │             ││
│  │  │                 │        │                 │             ││
│  │  │  • 5,000 dims   │        │  • word_count   │             ││
│  │  │  • 1-3 n-grams  │        │  • avg_word_len │             ││
│  │  │  • sublinear_tf │        │  • sent_count   │             ││
│  │  │  • min_df=2     │        │  • punctuation  │             ││
│  │  │  • max_df=0.95  │        │  • capital_ratio│             ││
│  │  │                 │        │                 │             ││
│  │  └─────────────────┘        └─────────────────┘             ││
│  │         5,000                       9                        ││
│  └─────────────────────────────────────────────────────────────┘│
│                                                                  │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │                 TRANSFORMER FEATURES (GPU)                   ││
│  │                                                               ││
│  │  ┌─────────────────────────────────────────────────────────┐││
│  │  │              DistilBERT Embeddings                       │││
│  │  │                                                           │││
│  │  │  • 768 dimensions (hidden state)                         │││
│  │  │  • [CLS] token representation                            │││
│  │  │  • Contextual word meanings                              │││
│  │  │  • Pre-trained on large corpus                           │││
│  │  │                                                           │││
│  │  └─────────────────────────────────────────────────────────┘││
│  │                          768                                 ││
│  └─────────────────────────────────────────────────────────────┘│
│                                                                  │
│  TOTAL FEATURES: 5,000 + 9 + 768 = 5,777 dimensions             │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 7.2 TF-IDF Features (5,000 dimensions)

**What is TF-IDF?**

**TF-IDF** = **T**erm **F**requency × **I**nverse **D**ocument **F**requency

```
TF-IDF(word, document) = TF(word, document) × IDF(word, corpus)

TF(word, doc) = (count of word in doc) / (total words in doc)
IDF(word, corpus) = log(total docs / docs containing word)
```

**Why TF-IDF?**
1. **Captures word importance**: Common words get low scores
2. **Sparse representation**: Memory efficient
3. **Interpretable**: Can see which words matter
4. **Fast**: Vectorization is O(n)

**Our TF-IDF Configuration**:

```python
tfidf = TfidfVectorizer(
    max_features=5000,      # Top 5000 most important words
    ngram_range=(1, 3),     # Unigrams, bigrams, trigrams
    min_df=2,               # Word must appear in at least 2 docs
    max_df=0.95,            # Ignore words in >95% of docs
    sublinear_tf=True       # Use log(1 + tf) instead of tf
)
```

**Parameter Justifications**:

| Parameter | Value | Why? |
|-----------|-------|------|
| `max_features=5000` | 5000 | Balance between coverage and dimensionality |
| `ngram_range=(1,3)` | (1,3) | Captures phrases like "fake news", "breaking news" |
| `min_df=2` | 2 | Removes typos and rare words |
| `max_df=0.95` | 0.95 | Removes ultra-common words (corpus-specific stopwords) |
| `sublinear_tf=True` | True | Dampens effect of word frequency (log scale) |

### 7.3 Linguistic Features (9 dimensions)

Hand-crafted features capturing writing style:

| Feature | Description | Intuition |
|---------|-------------|-----------|
| `word_count` | Number of words in article | Misinformation often shorter |
| `avg_word_length` | Average characters per word | Sophisticated vocab = longer words |
| `sentence_count` | Number of sentences | Article length indicator |
| `avg_sentence_length` | Words per sentence | Complex writing = longer sentences |
| `punctuation_density` | Punctuation marks per 100 words | Sensationalism indicator |
| `question_marks` | Count of `?` | Clickbait often uses questions |
| `exclamation_marks` | Count of `!` | Sensationalism indicator |
| `capital_ratio` | % of uppercase letters | ALL CAPS = suspicious |
| `title_length` | Characters in headline | Clickbait titles often longer |

**Why These Features?**

Research shows misinformation often has:
- **More exclamation marks** (sensationalism)
- **More question marks** (clickbait)
- **Higher capital ratios** (attention-grabbing)
- **Shorter articles** (less substantive)
- **Simpler vocabulary** (lower avg word length)

### 7.4 Transformer Embeddings (768 dimensions)

**What are Transformer Embeddings?**

Dense vector representations of text learned by deep neural networks (BERT, GPT, etc.).

**Why DistilBERT?**

| Model | Parameters | Speed | Performance |
|-------|------------|-------|-------------|
| BERT-base | 110M | Slow | Baseline |
| **DistilBERT** | **66M** | **60% faster** | **97% of BERT** |
| BERT-large | 340M | Very slow | Best |

**DistilBERT advantages**:
1. **40% smaller** than BERT-base
2. **60% faster** inference
3. **97% of BERT's performance**
4. Fits in GPU memory easily

**How Embeddings Work**:

```
┌─────────────────────────────────────────────────────────────────┐
│                    DISTILBERT EMBEDDING                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Input Text: "The government announced new policy"               │
│                     │                                            │
│                     ▼                                            │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │  TOKENIZER                                                   ││
│  │  [CLS] the government announced new policy [SEP]             ││
│  │   101  1996  2231      2623     2047  3343  102              ││
│  └─────────────────────────────────────────────────────────────┘│
│                     │                                            │
│                     ▼                                            │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │  DISTILBERT (6 transformer layers)                          ││
│  │                                                               ││
│  │  Token embeddings → Self-attention → Feed-forward            ││
│  │                                                               ││
│  └─────────────────────────────────────────────────────────────┘│
│                     │                                            │
│                     ▼                                            │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │  OUTPUT: [CLS] token embedding (768 dimensions)              ││
│  │                                                               ││
│  │  [0.234, -0.891, 0.456, ..., 0.123]  (768 values)           ││
│  │                                                               ││
│  │  This vector captures the semantic meaning of the entire     ││
│  │  input text in a dense representation.                       ││
│  └─────────────────────────────────────────────────────────────┘│
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

**Why [CLS] Token?**

The `[CLS]` (classification) token is a special token added at the beginning of every input. After passing through BERT, its embedding contains a summary of the entire sequence, making it ideal for document-level classification.

### 7.5 Sentiment Features (2 dimensions)

Using **TextBlob** for sentiment analysis:

| Feature | Range | Meaning |
|---------|-------|---------|
| `sentiment_polarity` | [-1, 1] | Negative ↔ Positive |
| `sentiment_subjectivity` | [0, 1] | Objective ↔ Subjective |

**Why Sentiment?**

Misinformation often exhibits:
- **Higher subjectivity**: Opinions presented as facts
- **Extreme polarity**: Very positive or very negative

---

## 8. Pipeline Stage 4: Model Training

**File**: `model_training.py`  
**Input**: Feature matrices + labels  
**Output**: Trained models + evaluation metrics

### 8.1 Model Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                      MODEL TRAINING SUITE                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │                  BASELINE MODELS                           │  │
│  │                                                             │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │  │
│  │  │  Logistic   │  │   Linear    │  │   Random    │        │  │
│  │  │ Regression  │  │    SVM      │  │   Forest    │        │  │
│  │  │             │  │             │  │             │        │  │
│  │  │ • Linear    │  │ • Max-margin│  │ • Ensemble  │        │  │
│  │  │ • Fast      │  │ • Robust    │  │ • Non-linear│        │  │
│  │  │ • Interpret.│  │ • Sparse    │  │ • Feature   │        │  │
│  │  │             │  │             │  │   importance│        │  │
│  │  └─────────────┘  └─────────────┘  └─────────────┘        │  │
│  │                                                             │  │
│  └───────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │              HYBRID NEURAL NETWORK (GPU)                   │  │
│  │                                                             │  │
│  │  ┌─────────────────────────────────────────────────────┐  │  │
│  │  │ TF-IDF (5000) ─┬─▶ Dense(256) ─┐                    │  │  │
│  │  │                │               │                    │  │  │
│  │  │ Embeddings     │               ├─▶ Dense(512) ─▶    │  │  │
│  │  │ (768)      ────┼─▶ Dense(256) ─┤                    │  │  │
│  │  │                │               │   Dense(256) ─▶    │  │  │
│  │  │ Linguistic     │               │                    │  │  │
│  │  │ (9)        ────┴─▶ Dense(32) ──┘   Dense(128) ─▶    │  │  │
│  │  │                                                      │  │  │
│  │  │                                    Output(2)         │  │  │
│  │  │                                    [Credible, Susp.] │  │  │
│  │  └─────────────────────────────────────────────────────┘  │  │
│  │                                                             │  │
│  └───────────────────────────────────────────────────────────┘  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 8.2 Model Selection Rationale

#### Logistic Regression

**What it is**: Linear classifier using the logistic (sigmoid) function.

**Mathematical formulation**:
```
P(y=1|x) = σ(w·x + b) = 1 / (1 + e^(-w·x - b))
```

**Why include it?**
| Advantage | Explanation |
|-----------|-------------|
| **Baseline** | Standard benchmark for comparison |
| **Interpretable** | Coefficients show feature importance |
| **Fast** | O(n) training time |
| **Probabilistic** | Outputs calibrated probabilities |
| **Regularization** | L2 penalty prevents overfitting |

**Our configuration**:
```python
LogisticRegression(
    max_iter=1000,           # Sufficient iterations for convergence
    C=1.0,                   # Regularization strength (inverse)
    class_weight='balanced', # Handle class imbalance
    random_state=42          # Reproducibility
)
```

#### Linear SVM (Support Vector Machine)

**What it is**: Maximum-margin classifier finding the optimal hyperplane.

**Mathematical formulation**:
```
Minimize: (1/2)||w||² + C Σ max(0, 1 - yᵢ(w·xᵢ + b))
```

**Why include it?**
| Advantage | Explanation |
|-----------|-------------|
| **Robust** | Less sensitive to outliers than LR |
| **Sparse** | Uses only support vectors |
| **High-dimensional** | Works well with TF-IDF (5000 dims) |
| **Margin maximization** | Better generalization |

**Why Linear SVM (not RBF kernel)?**
- **Scalability**: RBF kernel is O(n²), linear is O(n)
- **High dimensions**: In high-dimensional space, linear often sufficient
- **Interpretability**: Linear weights are interpretable

**Our configuration**:
```python
LinearSVC(
    C=1.0,                   # Regularization
    max_iter=2000,           # Convergence iterations
    class_weight='balanced', # Handle imbalance
    dual=True                # Dual formulation for n_samples < n_features
)
```

#### Random Forest

**What it is**: Ensemble of decision trees with bagging and feature randomization.

**Why include it?**
| Advantage | Explanation |
|-----------|-------------|
| **Non-linear** | Captures complex feature interactions |
| **Feature importance** | Built-in importance scores |
| **Robust** | Less prone to overfitting than single tree |
| **No scaling needed** | Invariant to feature scales |
| **Handles missing data** | Graceful handling of NaN values |

**Our configuration**:
```python
RandomForestClassifier(
    n_estimators=200,        # 200 trees in forest
    max_depth=20,            # Limit tree depth to prevent overfitting
    min_samples_split=10,    # Minimum samples to split node
    min_samples_leaf=4,      # Minimum samples in leaf
    class_weight='balanced', # Handle imbalance
    n_jobs=-1                # Use all CPU cores
)
```

**Why 200 trees?**
- More trees = lower variance
- Diminishing returns after ~200
- Balance between performance and training time

**Why max_depth=20?**
- Deep trees overfit
- Shallow trees underfit
- 20 is empirically good for text classification

#### Hybrid Neural Network

**Architecture**:
```
Input:
├── TF-IDF (5000) → Linear(256) → ReLU → Dropout(0.3)
├── Embeddings (768) → Linear(256) → ReLU → Dropout(0.3)
└── Linguistic (9) → Linear(32) → ReLU → Dropout(0.2)
                     │
                     ▼
              Concatenate (544)
                     │
                     ▼
              Linear(512) → BatchNorm → ReLU → Dropout(0.4)
                     │
                     ▼
              Linear(256) → BatchNorm → ReLU → Dropout(0.3)
                     │
                     ▼
              Linear(128) → BatchNorm → ReLU → Dropout(0.2)
                     │
                     ▼
              Linear(2) → Softmax → [Credible, Suspicious]
```

**Why this architecture?**

| Design Choice | Rationale |
|---------------|-----------|
| **Separate encoders** | Each feature type has different characteristics |
| **BatchNorm** | Stabilizes training, allows higher learning rates |
| **Dropout** | Prevents overfitting (0.2-0.4 range) |
| **Decreasing width** | Bottleneck forces abstraction |
| **ReLU activation** | Fast, avoids vanishing gradients |

### 8.3 Training Strategy

**Data Split**:
```
Total Data (N samples)
    │
    ├── 70% Training (0.7N)
    │
    └── 30% Temp
            │
            ├── 50% Validation (0.15N)
            │
            └── 50% Test (0.15N)
```

**Why 70/15/15?**
- **70% training**: Sufficient data to learn patterns
- **15% validation**: Hyperparameter tuning and early stopping
- **15% test**: Final unbiased evaluation

**Training Hyperparameters (Neural Network)**:
```python
EPOCHS = 30              # Maximum epochs
BATCH_SIZE = 64          # Mini-batch size
LEARNING_RATE = 0.001    # Initial learning rate
WEIGHT_DECAY = 0.01      # L2 regularization
```

**Optimization**:
- **Optimizer**: AdamW (Adam with decoupled weight decay)
- **Scheduler**: ReduceLROnPlateau (reduce LR when validation F1 plateaus)
- **Early stopping**: Restore best model based on validation F1

### 8.4 Handling Class Imbalance

**Problem**: If classes are imbalanced (e.g., 70% credible, 30% suspicious), model may predict majority class.

**Solution**: `class_weight='balanced'`

```python
class_weight = {
    0: n_samples / (2 * n_class_0),  # Weight for class 0
    1: n_samples / (2 * n_class_1)   # Weight for class 1
}
```

This increases the penalty for misclassifying the minority class.

### 8.5 Probability Calibration

**Problem**: Model probabilities may not reflect true probabilities.

**Solution**: Isotonic calibration using `CalibratedClassifierCV`

```python
calibrated = CalibratedClassifierCV(model, method='isotonic', cv=3)
```

**Why Isotonic (not Platt)?**
- Non-parametric, no assumptions about probability distribution
- Works better with complex decision boundaries

---

## 9. Pipeline Stage 5: Model Explainability

**File**: `explainability.py`  
**Output**: SHAP values, feature importance visualizations

### 9.1 Why Explainability Matters

| Stakeholder | Need |
|-------------|------|
| **Journalists** | Understand why article flagged |
| **Editors** | Trust model decisions |
| **Regulators** | Audit for bias |
| **Researchers** | Validate model logic |

### 9.2 SHAP (SHapley Additive exPlanations)

**What is SHAP?**

SHAP values explain individual predictions by computing the contribution of each feature.

**Based on Shapley values from game theory**:
- Each feature is a "player"
- Prediction is the "game outcome"
- Shapley value = average marginal contribution

**Mathematical formulation**:
```
φᵢ = Σ [|S|!(M-|S|-1)!/M!] × [f(S ∪ {i}) - f(S)]
```

Where:
- φᵢ = SHAP value for feature i
- S = subset of features
- M = total features
- f(S) = model prediction with features S

### 9.3 SHAP Visualizations

**1. Summary Plot**: Shows feature importance across all samples

```
Feature              Impact on Model Output
────────────────────────────────────────────
word_count          ████████████░░░░░░░░░░░
capital_ratio       ██████████░░░░░░░░░░░░░
exclamation_marks   ████████░░░░░░░░░░░░░░░
sentiment_polarity  ██████░░░░░░░░░░░░░░░░░
...
```

**2. Force Plot**: Shows contribution to single prediction

```
Base value (0.5) + capital_ratio (+0.2) + exclamation (+0.15) - source (-0.1) = 0.75
                                                                    ↑
                                                              SUSPICIOUS
```

**3. Dependence Plot**: Shows feature effect across values

### 9.4 Interpreting SHAP Values

| SHAP Value | Meaning |
|------------|---------|
| **Positive** | Pushes prediction toward Suspicious (1) |
| **Negative** | Pushes prediction toward Credible (0) |
| **Magnitude** | Strength of effect |

**Example interpretation**:
```
Article: "SHOCKING!! Government scandal revealed!!!"

SHAP values:
- exclamation_marks: +0.3  (high count pushes to suspicious)
- capital_ratio: +0.2      (all caps pushes to suspicious)
- word_count: -0.1         (short article, suspicious indicator)
- source_credibility: -0.05 (unknown source, slight suspicious)

Prediction: Suspicious (0.82 probability)
```

---

## 10. Pipeline Stage 6: Inference & Deployment

### 10.1 Inference Pipeline

```python
def predict_misinformation(text):
    # 1. Preprocess
    processed_text = preprocess(text)
    
    # 2. Extract features
    tfidf_features = tfidf_vectorizer.transform([processed_text])
    linguistic_features = extract_linguistic(text)
    embeddings = transformer.get_embeddings([processed_text])
    
    # 3. Predict
    prediction = model.predict([combined_features])
    probability = model.predict_proba([combined_features])
    
    return {
        'prediction': 'SUSPICIOUS' if prediction[0] == 1 else 'CREDIBLE',
        'confidence': max(probability[0]),
        'suspicious_probability': probability[0][1]
    }
```

### 10.2 Batch Inference

For processing large datasets:

```python
# Process in batches to manage memory
BATCH_SIZE = 256

for i in range(0, len(articles), BATCH_SIZE):
    batch = articles[i:i+BATCH_SIZE]
    features = extract_features(batch)
    predictions = model.predict(features)
```

---

## 11. Interactive Dashboard

**File**: `dashboard.py`  
**Framework**: Streamlit  
**URL**: `http://localhost:8501`

### 11.1 Dashboard Features

| Tab | Feature |
|-----|---------|
| **🏠 Home** | System overview, quick stats |
| **🔍 Single Check** | Analyze individual articles |
| **📊 Batch Analysis** | Process multiple articles |
| **📈 Model Performance** | View training metrics |
| **🗃️ Dataset Explorer** | Browse Kenyan news data |
| **ℹ️ About** | System documentation |

### 11.2 Single Article Analysis

```
┌─────────────────────────────────────────────────────────────────┐
│                    SINGLE ARTICLE CHECK                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  [Enter article text or URL...]                                  │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │  RESULT: SUSPICIOUS                                          ││
│  │  Confidence: 87%                                             ││
│  │                                                               ││
│  │  Key Factors:                                                ││
│  │  • High exclamation mark density (+0.25)                     ││
│  │  • Sensational language detected (+0.18)                     ││
│  │  • Short article length (+0.12)                              ││
│  │                                                               ││
│  └─────────────────────────────────────────────────────────────┘│
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 11.3 Theme System

The dashboard supports **Dark Mode** and **Light Mode** with:
- Neon color scheme (dark mode)
- Professional blue scheme (light mode)
- CSS custom properties for theming
- Animated gradient backgrounds

---

## 12. Google Colab Integration

**File**: `Misinformation_Detector_Colab.ipynb`

### 12.1 Why Colab?

| Feature | Benefit |
|---------|---------|
| **Free GPU** | NVIDIA T4 (16GB VRAM) |
| **Pre-installed** | PyTorch, TensorFlow |
| **No setup** | Just run the notebook |
| **Drive integration** | Easy data access |

### 12.2 Colab Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│                    COLAB NOTEBOOK FLOW                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. Setup & Dependencies                                         │
│     └── Install transformers, torch, etc.                       │
│                                                                  │
│  2. Mount Google Drive                                           │
│     └── Access CSVs from Drive folder                           │
│                                                                  │
│  3. Preprocessing                                                │
│     └── Clean text, extract linguistic features                 │
│                                                                  │
│  4. Feature Engineering                                          │
│     ├── TF-IDF extraction                                       │
│     └── DistilBERT embeddings (GPU accelerated)                 │
│                                                                  │
│  5. Model Training                                               │
│     ├── Baseline models (CPU)                                   │
│     └── Hybrid Neural Network (GPU)                             │
│                                                                  │
│  6. Evaluation                                                   │
│     └── Metrics, confusion matrices                             │
│                                                                  │
│  7. Inference on Kenyan News                                     │
│     └── Batch predictions on unlabeled data                     │
│                                                                  │
│  8. Export                                                       │
│     ├── Save models to Google Drive                             │
│     └── Download predictions CSV                                │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 13. Evaluation Metrics & Results

### 13.1 Metrics Explained

| Metric | Formula | Meaning |
|--------|---------|---------|
| **Accuracy** | (TP+TN)/(TP+TN+FP+FN) | Overall correctness |
| **Precision** | TP/(TP+FP) | Of predicted positives, how many correct |
| **Recall** | TP/(TP+FN) | Of actual positives, how many found |
| **F1-Score** | 2×(P×R)/(P+R) | Harmonic mean of precision and recall |
| **AUC-ROC** | Area under ROC curve | Ranking quality |

**Confusion Matrix**:
```
                    Predicted
                 Neg    Pos
Actual  Neg  [  TN  |  FP  ]
        Pos  [  FN  |  TP  ]
```

### 13.2 Why F1-Score is Primary?

For misinformation detection:
- **False Positives (FP)**: Flagging real news as fake → Damages credibility
- **False Negatives (FN)**: Missing fake news → Allows misinformation spread

Both errors are costly, so **F1-Score** (balanced metric) is preferred over accuracy.

### 13.3 Expected Results

| Model | Accuracy | F1-Score | AUC |
|-------|----------|----------|-----|
| Logistic Regression | ~0.92 | ~0.91 | ~0.96 |
| Linear SVM | ~0.93 | ~0.92 | ~0.97 |
| Random Forest | ~0.91 | ~0.90 | ~0.95 |
| **Hybrid NN** | **~0.95** | **~0.94** | **~0.98** |

*Note: Results vary based on data split and random seed.*

---

## 14. Technical Decisions & Justifications

### 14.1 Why Not Fine-Tune BERT?

| Approach | Pros | Cons |
|----------|------|------|
| **Feature extraction** (our approach) | Fast, CPU possible | Doesn't adapt to domain |
| **Fine-tuning** | Best performance | GPU required, slow, overfitting risk |

**Our decision**: Use pre-trained embeddings as features because:
1. Training data is already large (45K articles)
2. TF-IDF captures domain-specific vocabulary
3. Hybrid model combines both approaches

### 14.2 Why Not Deep Learning Only?

| Approach | Pros | Cons |
|----------|------|------|
| **Classical ML** | Fast, interpretable | May miss complex patterns |
| **Deep Learning** | Captures complexity | Black box, needs GPU |
| **Hybrid** (our approach) | Best of both | More complex pipeline |

### 14.3 Why Scikit-learn Models?

1. **Mature implementations**: Well-tested, optimized
2. **Consistent API**: Easy to swap models
3. **Interpretability**: Feature importances built-in
4. **Probability calibration**: Reliable confidence scores

### 14.4 Why Weak Supervision for Kenyan Data?

| Labeling Method | Cost | Speed | Quality |
|-----------------|------|-------|---------|
| Manual labeling | $$$$ | Slow | High |
| Crowdsourcing | $$ | Medium | Variable |
| **Weak supervision** | $ | Fast | Medium |

Weak supervision allows:
- Rapid labeling of thousands of articles
- Encoding expert knowledge in rules
- Iterative improvement of labeling functions

---

## 15. Limitations & Future Work

### 15.1 Current Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| **English only** | Can't process Swahili | Future: multilingual models |
| **Text only** | Ignores images, videos | Future: multimodal detection |
| **Static model** | Doesn't learn from new patterns | Future: continuous learning |
| **Transfer gap** | Western training → Kenyan inference | Future: Kenyan labeled data |

### 15.2 Future Improvements

1. **Multilingual Support**
   - Add Swahili language processing
   - Use multilingual-BERT

2. **Multimodal Detection**
   - Analyze images for manipulation
   - Detect deepfake videos

3. **Real-Time Monitoring**
   - Stream processing with Kafka
   - Alert system for viral misinformation

4. **Active Learning**
   - Human-in-the-loop labeling
   - Continuous model improvement

5. **Network Analysis**
   - Detect coordinated sharing patterns
   - Identify bot networks

---

## 16. Frequently Asked Questions (FAQ)

### Q1: Why use TF-IDF when we have BERT embeddings?

**A**: TF-IDF and BERT capture different information:
- **TF-IDF**: Explicit word frequencies, domain-specific vocabulary
- **BERT**: Semantic meaning, context, word relationships

Combining both (hybrid approach) consistently outperforms either alone.

### Q2: How do you handle new, unseen words?

**A**: 
- **TF-IDF**: Unknown words are ignored (not in vocabulary)
- **BERT**: Subword tokenization handles any text (breaks into known pieces)

### Q3: What if the model makes a mistake?

**A**: The model provides:
1. **Probability scores**: Not just yes/no, but confidence level
2. **SHAP explanations**: Why the prediction was made
3. **Human review recommended**: For edge cases

### Q4: Can the model be fooled by adversarial attacks?

**A**: Yes, like all ML models. Mitigations include:
- Ensemble of different model types
- Feature diversity (TF-IDF + linguistic + embeddings)
- Regular retraining with new examples

### Q5: How often should the model be retrained?

**A**: Recommended:
- **Monthly**: Add new labeled examples
- **Quarterly**: Full retraining with hyperparameter tuning
- **Immediately**: After detecting significant drift

### Q6: Why is the accuracy high but real-world performance seems lower?

**A**: This is the **transfer learning gap**:
- Training data: Western news (Reuters, known fake sites)
- Inference data: Kenyan news (different topics, writing styles)

Solution: Collect Kenyan-specific labeled data for fine-tuning.

### Q7: How do you ensure the model isn't biased?

**A**: We implement:
1. **Balanced class weights**: Prevent majority class bias
2. **Diverse training sources**: Multiple news outlets
3. **Feature analysis**: Check which features drive predictions
4. **Regular auditing**: Monitor for disparate impact

---

## 17. References

### Academic Papers

1. Shu, K., et al. (2017). "Fake News Detection on Social Media: A Data Mining Perspective." *ACM SIGKDD Explorations*.

2. Devlin, J., et al. (2019). "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding." *NAACL*.

3. Lundberg, S., & Lee, S. (2017). "A Unified Approach to Interpreting Model Predictions." *NeurIPS*.

4. Ratner, A., et al. (2017). "Snorkel: Rapid Training Data Creation with Weak Supervision." *VLDB*.

### Datasets

1. Kaggle Fake and Real News Dataset: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

### Tools & Libraries

1. Hugging Face Transformers: https://huggingface.co/transformers/
2. SHAP: https://github.com/slundberg/shap
3. Scikit-learn: https://scikit-learn.org/
4. Streamlit: https://streamlit.io/
5. NLTK: https://www.nltk.org/

---

## Appendix A: Running the Complete Pipeline

```bash
# 1. Setup environment
python -m venv venv
.\venv\Scripts\Activate.ps1  # Windows
pip install -r requirements.txt

# 2. Run full pipeline
python orchestrator.py

# 3. Run with options
python orchestrator.py --skip-collection  # Skip RSS collection
python orchestrator.py --no-transformers  # CPU only (no BERT)
python orchestrator.py --no-cleanup       # Keep intermediate files

# 4. Launch dashboard
streamlit run dashboard.py
```

## Appendix B: Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `CUDA_VISIBLE_DEVICES` | GPU selection | "0" |
| `TRANSFORMERS_CACHE` | Model cache dir | ~/.cache |
| `PYTHONHASHSEED` | Random seed | "42" |

---

**Document End**

*This documentation is maintained as part of the Misinformation Detection System project. For questions or contributions, please contact the development team.*
