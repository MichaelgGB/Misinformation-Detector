# Misinformation Detection System - Setup Guide

## 📋 Requirements

### Python Version
- Python 3.8 or higher

### Core Dependencies

```txt
# requirements.txt

# Data Collection
feedparser==6.0.10
beautifulsoup4==4.12.2
requests==2.31.0
pandas==2.1.0
numpy==1.24.3

# NLP and Text Processing
nltk==3.8.1
textblob==0.17.1
newspaper3k==0.2.8

# Machine Learning
scikit-learn==1.3.0
scipy==1.11.2

# Deep Learning (Optional but recommended)
torch==2.0.1
transformers==4.33.0

# Explainability
shap==0.42.1

# Visualization and Dashboard
streamlit==1.26.0
plotly==5.16.1
matplotlib==3.7.2
seaborn==0.12.2

# Database
sqlite3  # (built-in with Python)

# Utilities
tqdm==4.66.1
python-dateutil==2.8.2
```

## 🚀 Installation Steps

### 1. Clone or Download the Project

```bash
# Create project directory
mkdir misinformation-detector
cd misinformation-detector
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

### 3. Install Dependencies

```bash
# Install all requirements
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"
```

### 4. Project Structure

```
misinformation-detector/
│
├── data_collection.py          # Script 1: Data collection from RSS feeds
├── preprocessing.py            # Script 2: Data preprocessing & weak supervision
├── feature_engineering.py      # Script 3: Feature extraction
├── model_training.py           # Script 4: Model training
├── explainability.py           # Script 5: SHAP explanations
├── dashboard.py                # Script 6: Streamlit dashboard
├── requirements.txt            # Dependencies
│
├── data/                       # Raw collected data
├── features/                   # Extracted features
├── models/                     # Trained models
├── explanations/               # SHAP visualizations
└── logs/                       # Log files
```

## 📝 Usage Guide

### Step 1: Collect Data

```bash
# Run data collection
python data_collection.py

# Choose option:
# 1. Quick daily collection
# 2. Batch collection over multiple days
# 3. Single collection now

# Output: kenyan_news_dataset_YYYYMMDD_HHMMSS.csv
```

**Expected Output**: 500-2000 articles from Kenyan news sources

### Step 2: Preprocess Data

```bash
# Run preprocessing
python preprocessing.py kenyan_news_dataset_20250106_120000.csv

# Output: preprocessed_data_YYYYMMDD_HHMMSS.csv
```

**What it does**:
- Cleans text data
- Applies weak supervision labeling
- Extracts linguistic features

### Step 3: Extract Features

```bash
# Run feature engineering
python feature_engineering.py preprocessed_data_20250106_123000.csv

# For faster processing without transformers:
python feature_engineering.py preprocessed_data_20250106_123000.csv --no-transformers

# Output directory: features_YYYYMMDD_HHMMSS/
```

**What it creates**:
- TF-IDF features
- Linguistic features
- DistilBERT embeddings (if enabled)

### Step 4: Train Models

```bash
# Run model training
python model_training.py features_20250106_125000/

# Output directory: models/
```

**Models trained**:
- Logistic Regression
- SVM
- Random Forest
- Hybrid FFNN (if PyTorch available)

### Step 5: Generate Explanations

```bash
# Generate SHAP explanations
python explainability.py models/ features_20250106_125000/

# Output directory: explanations/
```

**Outputs**:
- SHAP summary plots
- Feature importance visualizations
- SHAP values for analysis

### Step 6: Launch Dashboard

```bash
# Run the interactive dashboard
streamlit run dashboard.py
```

**Dashboard Features**:
- Model performance comparison
- Live article checking
- Dataset analytics
- Visualization

## 🎯 Quick Start (All Steps)

```bash
# 1. Collect data
python data_collection.py
# Select option 3 (single collection)

# 2. Preprocess (replace with your actual filename)
python preprocessing.py kenyan_news_single_20250106_120000.csv

# 3. Extract features (use the output from step 2)
python feature_engineering.py preprocessed_data_20250106_122000.csv

# 4. Train models (use the output directory from step 3)
python model_training.py features_20250106_124000/

# 5. Generate explanations
python explainability.py models/ features_20250106_124000/

# 6. Launch dashboard
streamlit run dashboard.py
```

## ⚙️ Configuration Options

### Data Collection

Edit `data_collection.py` to modify:
- `RSS_FEEDS`: Add/remove news sources
- `MIN_TEXT_LENGTH`: Minimum article length (default: 300)
- `MAX_ENTRIES_PER_FEED`: Articles per source (default: 50)
- `SLEEP_TIME`: Delay between requests (default: 1.5s)

### Weak Supervision

Edit `preprocessing.py` to customize:
- `trusted_sources`: List of credible sources
- `sensational_words`: Keywords indicating sensationalism
- `emotional_words`: Emotional manipulation indicators

### Feature Engineering

Edit `feature_engineering.py` to adjust:
- `max_features`: TF-IDF vocabulary size (default: 5000)
- `ngram_range`: N-gram range (default: 1-3)
- Model name for embeddings (default: distilbert-base-uncased)

### Model Training

Edit `model_training.py` to tune:
- Model hyperparameters
- Train-test split ratio
- Cross-validation settings

## 🐛 Troubleshooting

### Issue: "NLTK data not found"
```bash
python -c "import nltk; nltk.download('all')"
```

### Issue: "Newspaper3k extraction failed"
- This is normal for some sites
- The script will fall back to BeautifulSoup
- Most articles will still be extracted successfully

### Issue: "PyTorch not available"
- Hybrid FFNN will be skipped
- Baseline models will still train
- To enable: `pip install torch`

### Issue: "SHAP taking too long"
- Reduce sample size in `explainability.py`
- Use Tree explainer for Random Forest (faster)
- Skip SHAP for SVM (slowest)

### Issue: "Out of memory during embedding extraction"
- Reduce batch size in `feature_engineering.py`
- Process fewer articles
- Use --no-transformers flag

## 📊 Expected Results

After running the full pipeline, you should have:

1. **Dataset**: 500-2000 Kenyan news articles
2. **Models**: 3-4 trained classifiers
3. **Accuracy**: 75-85% on validation set
4. **F1-Score**: 0.70-0.80
5. **Explanations**: SHAP visualizations for each model
6. **Dashboard**: Interactive web interface

## 🔍 Testing Individual Components

### Test data collection:
```python
from data_collection import collect_recent_articles, ArticleDatabase
db = ArticleDatabase()
articles = collect_recent_articles(db, "test_run")
print(f"Collected {len(articles)} articles")
```

### Test preprocessing:
```python
from preprocessing import WeakSupervisionLabeler
import pandas as pd

df = pd.read_csv("your_data.csv")
labeler = WeakSupervisionLabeler()
df_labeled = labeler.apply_labeling_functions(df)
print(df_labeled['weak_label'].value_counts())
```

### Test prediction:
```python
import pickle
from scipy.sparse import load_npz

# Load model
with open('models/logistic_regression.pkl', 'rb') as f:
    model = pickle.load(f)

# Load features
X = load_npz('features/classical_features.npz')

# Predict
predictions = model.predict(X[:5])
print(predictions)
```

## 📚 Additional Resources

- [Project Documentation](PROJECT_PROPOSAL.pdf)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)

## 👥 Support

For issues or questions:
1. Check the troubleshooting section
2. Review error logs in `logs/` directory
3. Contact team members (see About page in dashboard)

## 📄 License

This project is for educational purposes as part of Group 13's coursework.