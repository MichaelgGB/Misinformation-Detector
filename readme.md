# 🎯 Complete Workflow - Database-Backed Collection

## 📊 How It Works Now

### Data Collection Strategy

```
┌─────────────────────────────────────────────────────────┐
│                    DATA COLLECTION                       │
│                                                          │
│  1. Scrape RSS Feeds → New Articles                     │
│  2. Check Database → Skip Duplicates                    │
│  3. Save New Articles → Database                        │
│  4. Export ALL Articles → CSV File                      │
│                                                          │
│  Result: kenyan_news_dataset_20250107_143022.csv       │
│          (Contains EVERYTHING from database)            │
└─────────────────────────────────────────────────────────┘
```

## 🔄 Complete Workflow

### Run 1: Initial Collection
```bash
python data_collection.py
```

**What Happens:**
```
Phase 1: Collecting New Articles
   ✅ Collected 150 NEW articles
   ✅ Saved to database

Phase 2: Exporting Complete Dataset
   ✅ Retrieved 150 articles from database
   ✅ Created: kenyan_news_dataset_20250107_100000.csv (150 articles)
   ✅ Updated: kenyan_news_master.csv (150 articles)
```

### Run 2: Add More Data
```bash
python data_collection.py
```

**What Happens:**
```
Phase 1: Collecting New Articles
   ✅ Collected 85 NEW articles
   ✅ Total in database: 235 articles

Phase 2: Exporting Complete Dataset
   ✅ Retrieved 235 articles from database
   ✅ Created: kenyan_news_dataset_20250107_140000.csv (235 articles)
   ✅ Updated: kenyan_news_master.csv (235 articles)
```

### Run 3: Train Models
```bash
python run_pipeline.py
```

**What Happens:**
```
Stage 1: Data Collection
   ✅ Found: kenyan_news_dataset_20250107_140000.csv
   ✅ Using ALL 235 articles

Stage 2-5: Preprocessing → Features → Training → Explanations
   ✅ Trains on complete dataset (235 articles)

Cleanup:
   🗑️ Deletes: kenyan_news_dataset_20250107_140000.csv
   🗑️ Deletes: preprocessed_data_*.csv
   🗑️ Deletes: features_*/
   ✅ Keeps: news_articles.db (235 articles safe!)
   ✅ Keeps: kenyan_news_master.csv (latest export)
   ✅ Keeps: models/
```

### Run 4: Collect Even More
```bash
python data_collection.py
```

**What Happens:**
```
Phase 1: Collecting New Articles
   ✅ Collected 120 NEW articles
   ✅ Total in database: 355 articles

Phase 2: Exporting Complete Dataset
   ✅ Retrieved 355 articles from database
   ✅ Created: kenyan_news_dataset_20250107_180000.csv (355 articles)
   ✅ Updated: kenyan_news_master.csv (355 articles)
```

### Run 5: Retrain with More Data
```bash
python run_pipeline.py
```

**What Happens:**
```
Stage 1: Data Collection
   ✅ Found: kenyan_news_dataset_20250107_180000.csv
   ✅ Using ALL 355 articles (better models!)
```

## 🎯 Key Benefits

### 1. **No Data Loss**
- ✅ All articles stored in `news_articles.db`
- ✅ Can regenerate CSV anytime
- ✅ Cleanup safe (data in database)

### 2. **Always Complete Dataset**
- ✅ Every export contains ALL articles
- ✅ Train on entire dataset every time
- ✅ Models improve as dataset grows

### 3. **Efficient**
- ✅ Never re-scrapes same article
- ✅ Database prevents duplicates
- ✅ Fast exports from database

### 4. **Flexible**
- ✅ Keep collecting data anytime
- ✅ Retrain whenever you want
- ✅ Dataset grows automatically

## 📁 File System

### What You'll See

```
project/
├── news_articles.db                    # Master database (ALL articles)
│
├── kenyan_news_master.csv              # Latest complete export
│
├── kenyan_news_dataset_20250107_100000.csv  # Run 1 export (deleted after training)
├── kenyan_news_dataset_20250107_140000.csv  # Run 2 export (deleted after training)
├── kenyan_news_dataset_20250107_180000.csv  # Run 3 export (active)
│
├── models/                              # Trained models (kept)
├── logs/                                # All logs (kept)
└── explanations/                        # SHAP viz (kept)
```

### After Cleanup

```
project/
├── news_articles.db              # ✅ KEPT (355 articles)
├── kenyan_news_master.csv        # ✅ KEPT (latest export)
├── models/                        # ✅ KEPT
├── logs/                          # ✅ KEPT
└── explanations/                  # ✅ KEPT

(All intermediate files cleaned up ✨)
```

## 💡 Usage Patterns

### Pattern 1: Daily Collection
```bash
# Morning: Collect new articles
python data_collection.py

# Evening: Train models
python run_pipeline.py
```

### Pattern 2: Batch Collection
```bash
# Day 1-7: Just collect data
python data_collection.py  # Run daily

# Day 7: Train on everything
python run_pipeline.py
```

### Pattern 3: On-Demand
```bash
# Whenever you want more data
python data_collection.py

# When dataset is big enough
python run_pipeline.py
```

## 🔍 Monitoring Progress

### Check Database Size
```python
import sqlite3
conn = sqlite3.connect('news_articles.db')
cursor = conn.cursor()

cursor.execute("SELECT COUNT(*) FROM articles")
total = cursor.fetchone()[0]
print(f"Total articles in database: {total}")

cursor.execute("""
    SELECT source_name, COUNT(*) 
    FROM articles 
    GROUP BY source_name 
    ORDER BY COUNT(*) DESC
""")
for source, count in cursor.fetchall():
    print(f"  {source}: {count}")

conn.close()
```

### Check Latest Export
```python
import pandas as pd
import glob

# Find latest dataset
files = glob.glob("kenyan_news_dataset_*.csv")
if files:
    latest = max(files, key=lambda x: x.split('_')[-1])
    df = pd.read_csv(latest)
    print(f"Latest export: {latest}")
    print(f"Articles: {len(df)}")
    print(f"Sources: {df['source_name'].nunique()}")
```

## 📊 Growth Tracking

### Example Growth Pattern

| Day | Collection | DB Total | Export File | Training |
|-----|-----------|----------|-------------|----------|
| 1 | 150 new | 150 | dataset_100000.csv (150) | ❌ Too small |
| 2 | 85 new | 235 | dataset_140000.csv (235) | ❌ Still small |
| 3 | 120 new | 355 | dataset_180000.csv (355) | ✅ Train! |
| 4 | 95 new | 450 | dataset_200000.csv (450) | ✅ Better! |
| 5 | 110 new | 560 | dataset_220000.csv (560) | ✅ Even better! |

## 🎓 Best Practices

### 1. Collect First, Train Later
```bash
# Build up dataset over several days
python data_collection.py  # Day 1
python data_collection.py  # Day 2
python data_collection.py  # Day 3

# Then train when you have enough
python run_pipeline.py
```

### 2. Regular Collection
```bash
# Set up scheduled task (Windows) or cron (Linux)
# Run every 12 hours
python data_collection.py
```

### 3. Periodic Retraining
```bash
# Retrain weekly with accumulated data
python run_pipeline.py
```

## 🚨 Recovery

### If You Accidentally Delete Everything

```bash
# Database still has all your data!
python data_collection.py

# This will:
# 1. Collect 0 new articles (everything is duplicate)
# 2. Export EVERYTHING from database
# 3. Create new CSV with all your data

# Result: Data restored! ✅
```

## 🎉 Summary

### How It Works
1. **Collection** → Saves new articles to database
2. **Export** → Creates CSV with EVERYTHING from database
3. **Training** → Uses complete dataset
4. **Cleanup** → Deletes CSV (data safe in database)
5. **Repeat** → Next collection exports complete dataset again

### Why It's Better
- ✅ Never lose data
- ✅ Always train on complete dataset
- ✅ Efficient (no re-scraping)
- ✅ Safe cleanup
- ✅ Easy recovery

### Your Workflow
```bash
# Collect data (anytime, as often as you want)
python data_collection.py

# Train models (when dataset is big enough)
python run_pipeline.py

# Launch dashboard (anytime)
streamlit run dashboard.py
```

**That's it! Simple and bulletproof.** 🚀