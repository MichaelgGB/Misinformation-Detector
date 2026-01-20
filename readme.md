# 🛡️ Misinformation Detection System

A machine learning pipeline for detecting fake news and misinformation, featuring hybrid NLP techniques combining classical ML with transformer embeddings.

## 📋 Table of Contents
- [Overview](#overview)
- [Quick Start](#quick-start)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Pipeline Stages](#pipeline-stages)
- [Running the Pipeline](#running-the-pipeline)
- [Dashboard](#dashboard)
- [Data Strategy](#data-strategy)

---

## 🎯 Overview

This project implements a complete misinformation detection system with:
- **Hybrid Feature Engineering**: TF-IDF (5,000 features) + Linguistic features (9 dimensions) + DistilBERT embeddings (768 dimensions)
- **Multiple ML Models**: Logistic Regression, SVM (RBF kernel), Random Forest
- **Explainability**: SHAP-based model interpretation
- **Interactive Dashboard**: Streamlit-powered visualization

### Data Architecture
- **Training Data**: `fake_news_dataset.csv` (20,000 labeled articles - 10,056 fake, 9,944 real)
- **Inference Data**: `kenyan_news_master.csv` (5,800+ Kenyan news articles for real-world predictions)

---

## ⚡ Quick Start

```bash
# 1. Activate virtual environment
.\venv\Scripts\Activate.ps1    # Windows PowerShell
# OR
source venv/bin/activate       # Linux/Mac

# 2. Run the complete pipeline
python orchestrator.py

# 3. Launch the dashboard
streamlit run dashboard.py
```

---

## 🔧 Installation

### Prerequisites
- Python 3.9+
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/MichaelgGB/Misinformation-Detector.git
cd Misinformation-Detector

# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1    # Windows PowerShell
source venv/bin/activate       # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Required Data Files
Place these files in the project root:
- `fake_news_dataset.csv` - Training data with columns: `title`, `text`, `label` (fake/real)
- `kenyan_news_master.csv` - (Optional) Kenyan news articles for inference

---

## 📁 Project Structure

```
Misinformation-Detector/
├── orchestrator.py          # 🎯 Main pipeline controller
├── data_collection.py       # RSS feed collector for Kenyan news
├── preprocessing.py         # Text preprocessing & cleaning
├── feature_engineering.py   # Feature extraction (TF-IDF + Linguistic + BERT)
├── model_training.py        # ML model training & evaluation
├── explainability.py        # SHAP-based model explanations
├── dashboard.py             # Streamlit visualization dashboard
│
├── fake_news_dataset.csv    # Training dataset (20K labeled articles)
├── kenyan_news_master.csv   # Inference dataset (5,800+ articles)
│
├── models/                  # Trained model files (.pkl, .pth)
├── features/                # Extracted feature files
├── explanations/            # SHAP visualizations
├── logs/                    # Pipeline execution logs
│
├── requirements.txt         # Python dependencies
├── PROJECT_DOCUMENTATION.md # Comprehensive technical documentation
└── readme.md               # This file
```

---

## 🔄 Pipeline Stages

The orchestrator runs 6 stages sequentially:

| Stage | Script | Description |
|-------|--------|-------------|
| 1 | `data_collection.py` | Collect Kenyan news via RSS feeds |
| 2 | (orchestrator) | Prepare training data from fake_news_dataset.csv |
| 3 | `preprocessing.py` | Text cleaning, deduplication, linguistic features |
| 4 | `feature_engineering.py` | TF-IDF + Linguistic + DistilBERT embeddings |
| 5 | `model_training.py` | Train LR, SVM, RF models with cross-validation |
| 6 | `explainability.py` | Generate SHAP explanations |

---

## 🚀 Running the Pipeline

### Full Pipeline (Recommended)

```bash
# Activate environment first!
.\venv\Scripts\Activate.ps1

# Run complete pipeline
python orchestrator.py
```

### With Options

```bash
# Skip data collection (use existing data)
python orchestrator.py --skip-collection

# Keep intermediate files (for debugging)
python orchestrator.py --no-cleanup

# Skip transformer embeddings (faster, less accurate)
python orchestrator.py --no-transformers

# Skip SHAP explainability (faster)
python orchestrator.py --skip-explainability

# Combine options
python orchestrator.py --skip-collection --no-cleanup
```

### Run Individual Scripts

```bash
# Data collection only
python data_collection.py

# Preprocessing (requires input CSV)
python preprocessing.py combined_training_data.csv --skip-labeling

# Feature engineering (requires preprocessed CSV)
python feature_engineering.py preprocessed_data_YYYYMMDD_HHMMSS.csv

# Model training (requires features directory)
python model_training.py features_YYYYMMDD_HHMMSS

# Explainability (requires models and features)
python explainability.py models/ features_YYYYMMDD_HHMMSS
```

---

## 📊 Dashboard

Launch the interactive Streamlit dashboard:

```bash
streamlit run dashboard.py
```

**Features:**
- Model performance metrics (Accuracy, F1, Precision, Recall)
- Confusion matrices
- Feature importance visualization
- SHAP explanations
- Real-time article analysis

---

## 📈 Data Strategy

### Training vs Inference

| Dataset | File | Size | Purpose |
|---------|------|------|---------|
| Training | `fake_news_dataset.csv` | 20,000 articles | Model training (labeled) |
| Inference | `kenyan_news_master.csv` | 5,800+ articles | Real-world predictions (unlabeled) |

### Why This Approach?
1. **Training on labeled data** ensures reliable model performance
2. **Kenyan articles for inference** demonstrates real-world applicability
3. **Cross-domain testing** shows model generalization capability

### Collecting More Kenyan Articles

```bash
# Run data collection to scrape RSS feeds
python data_collection.py

# Articles are saved to kenyan_news_master.csv
---

## ⏱️ Expected Runtime

| Stage | Duration | Notes |
|-------|----------|-------|
| Data Collection | 1-5 min | Depends on RSS feed availability |
| Preprocessing | 1-2 min | Text cleaning and deduplication |
| Feature Engineering | 30-45 min | DistilBERT on CPU is slow |
| Model Training | 5-15 min | SVM takes longest |
| Explainability | 5-10 min | SHAP analysis |
| **Total** | **~60 min** | On CPU, first run |

💡 **Tip**: Use `--no-transformers` to skip BERT embeddings and reduce time to ~10 minutes.

---

## 🔍 Monitoring Progress

### Check Pipeline Status
The orchestrator prints progress for each stage:
```
[2026-01-20 19:43:08] [SUCCESS] Completed: Preprocessing
[2026-01-20 19:43:08] [INFO] STAGE 4: FEATURE ENGINEERING
[2026-01-20 19:43:08] [INFO] Starting: Feature Engineering
```

### Check Generated Files
```bash
# List model files
Get-ChildItem models/

# List feature directories
Get-ChildItem features_* -Directory

# List explanation outputs
Get-ChildItem explanations/
```

---

## 🐛 Troubleshooting

### Virtual Environment Issues
```bash
# Make sure venv is activated (you should see (venv) in prompt)
.\venv\Scripts\Activate.ps1

# Verify Python is from venv
python -c "import sys; print(sys.executable)"
# Should show: C:\...\rss\venv\Scripts\python.exe
```

### Missing Dependencies
```bash
pip install -r requirements.txt
```

### CUDA/GPU Issues
The system runs on CPU by default. For GPU support:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### Out of Memory
- Use `--no-transformers` to skip BERT embeddings
- Reduce TF-IDF features in `feature_engineering.py`

---

## 📚 Documentation

For comprehensive technical documentation including:
- Literature review
- System architecture details
- Methodology explanations
- Experimental results
- Ethical considerations

See: **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)**

---

## 📄 License

This project is for academic/research purposes.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request