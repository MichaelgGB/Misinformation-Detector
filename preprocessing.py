"""
Data Preprocessing and Weak Supervision Labeling
Production-ready with robust error handling
"""

import pandas as pd
import numpy as np
import re
import string
import sys
import os
from datetime import datetime
import logging
import warnings
warnings.filterwarnings('ignore')

# Fix Windows encoding
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# NLTK imports
try:
    import nltk
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    
    # Download required data
    for resource in ['punkt', 'punkt_tab', 'stopwords', 'wordnet']:
        try:
            nltk.data.find(f'tokenizers/{resource}' if 'punkt' in resource else f'corpora/{resource}')
        except LookupError:
            nltk.download(resource, quiet=True)
except ImportError:
    print("ERROR: NLTK not installed. Run: pip install nltk")
    sys.exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==================== WEAK SUPERVISION ====================

class WeakSupervisionLabeler:
    """Snorkel-style weak supervision for automated labeling."""
    
    def __init__(self):
        # Trusted sources
        self.trusted_sources = {
            'Standard_Headlines', 'Standard_Kenya', 'Standard_Politics',
            'Standard_Business', 'BusinessDaily', 'CapitalFM_News'
        }
        
        # Sensationalism indicators
        self.sensational_words = {
            'shocking', 'bombshell', 'explosive', 'unprecedented',
            'you won\'t believe', 'stunning', 'unbelievable', 'insane',
            'crazy', 'dramatic', 'massive scandal'
        }
        
        # Emotional manipulation
        self.emotional_words = {
            'outrage', 'fury', 'slams', 'blasts', 'destroys',
            'panic', 'terror', 'crisis', 'disaster'
        }
        
        # Clickbait patterns
        self.clickbait_patterns = [
            r'\d+ (?:things|ways|reasons)',
            r'will change your life',
            r'what happens next',
            r'the truth about',
            r'you won\'t believe',
            r'number \d+ will'
        ]
        
        # Bias indicators
        self.bias_words = {
            'always', 'never', 'all', 'none', 'everyone', 'nobody',
            'regime', 'radical', 'extremist', 'corrupt'
        }
        
        # Hedge words
        self.hedge_words = {
            'allegedly', 'reportedly', 'supposedly', 'claimed',
            'rumored', 'sources say', 'it is believed'
        }
    
    def lf_source_credibility(self, row):
        """Label based on source."""
        if row['source_name'] in self.trusted_sources:
            return 0  # Credible
        return -1  # Abstain
    
    def lf_sensational_headline(self, row):
        """Detect sensational headlines."""
        headline = str(row['headline']).lower()
        
        # Sensational words
        count = sum(1 for word in self.sensational_words if word in headline)
        
        # Clickbait patterns
        patterns = sum(1 for pattern in self.clickbait_patterns 
                      if re.search(pattern, headline, re.IGNORECASE))
        
        # Excessive punctuation
        exclamations = headline.count('!')
        
        score = count + patterns * 2 + (exclamations > 1)
        
        if score >= 2:
            return 1  # Suspicious
        elif score == 0:
            return 0  # Credible
        return -1
    
    def lf_emotional_manipulation(self, row):
        """Detect emotional manipulation."""
        content = str(row.get('content_body', '')).lower()
        word_count = row.get('word_count', 1)
        
        count = sum(1 for word in self.emotional_words if word in content)
        density = count / max(word_count, 1) * 1000
        
        if density > 3:
            return 1
        elif density < 0.5:
            return 0
        return -1
    
    def lf_excessive_hedging(self, row):
        """Detect excessive hedge words."""
        content = str(row.get('content_body', '')).lower()
        word_count = row.get('word_count', 1)
        
        count = sum(1 for word in self.hedge_words if word in content)
        density = count / max(word_count, 1) * 1000
        
        if density > 5:
            return 1
        return -1
    
    def lf_bias_language(self, row):
        """Detect biased language."""
        content = str(row.get('content_body', '')).lower()
        
        count = sum(1 for word in self.bias_words if f' {word} ' in f' {content} ')
        
        if count > 3:
            return 1
        return -1
    
    def lf_tabloid_source(self, row):
        """Identify tabloid sources."""
        tabloid_keywords = ['ghafla', 'udaku', 'kahawa', 'nairobi wire', 'mpasho']
        source = str(row['source_name']).lower()
        
        if any(keyword in source for keyword in tabloid_keywords):
            return 1  # Likely suspicious
        return -1
    
    def apply_labeling_functions(self, df):
        """Apply all labeling functions."""
        
        logger.info("Applying weak supervision...")
        
        lfs = [
            self.lf_source_credibility,
            self.lf_sensational_headline,
            self.lf_emotional_manipulation,
            self.lf_excessive_hedging,
            self.lf_bias_language,
            self.lf_tabloid_source,
        ]
        
        # Collect votes
        votes = np.zeros((len(df), len(lfs)))
        
        for i, lf in enumerate(lfs):
            logger.info(f"   LF {i+1}/{len(lfs)}: {lf.__name__}")
            votes[:, i] = df.apply(lf, axis=1)
        
        # Aggregate votes
        labels = []
        confidences = []
        
        for vote_row in votes:
            credible_votes = np.sum(vote_row == 0)
            suspicious_votes = np.sum(vote_row == 1)
            total_votes = credible_votes + suspicious_votes
            
            if total_votes == 0:
                labels.append(0)
                confidences.append(0.5)
            else:
                if suspicious_votes > credible_votes:
                    labels.append(1)
                    confidences.append(suspicious_votes / total_votes)
                else:
                    labels.append(0)
                    confidences.append(credible_votes / total_votes)
        
        df['weak_label'] = labels
        df['label_confidence'] = confidences
        
        # Statistics
        credible = sum(1 for l in labels if l == 0)
        suspicious = sum(1 for l in labels if l == 1)
        
        logger.info(f"\nLabeling results:")
        logger.info(f"   Credible: {credible} ({credible/len(labels)*100:.1f}%)")
        logger.info(f"   Suspicious: {suspicious} ({suspicious/len(labels)*100:.1f}%)")
        logger.info(f"   Avg confidence: {np.mean(confidences):.3f}")
        
        return df

# ==================== TEXT PREPROCESSING ====================

class TextPreprocessor:
    """Clean and normalize text."""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
    
    def clean_text(self, text):
        """Basic cleaning."""
        if not isinstance(text, str):
            return ""
        
        text = text.lower()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text):
        """Tokenize text."""
        try:
            return word_tokenize(text)
        except:
            return text.split()
    
    def remove_stopwords(self, tokens):
        """Remove stopwords."""
        return [w for w in tokens if w not in self.stop_words]
    
    def lemmatize(self, tokens):
        """Lemmatize tokens."""
        return [self.lemmatizer.lemmatize(w) for w in tokens]
    
    def remove_punctuation(self, tokens):
        """Remove punctuation."""
        return [w for w in tokens if w not in string.punctuation]
    
    def preprocess_full(self, text):
        """Full preprocessing pipeline."""
        if not isinstance(text, str):
            return ""
        
        text = self.clean_text(text)
        tokens = self.tokenize(text)
        tokens = self.remove_punctuation(tokens)
        tokens = self.remove_stopwords(tokens)
        tokens = self.lemmatize(tokens)
        
        return ' '.join(tokens)

# ==================== MAIN PREPROCESSING ====================

def preprocess_dataset(input_file, output_file=None, skip_labeling=False):
    """Main preprocessing function.
    
    Args:
        input_file: Path to input CSV
        output_file: Path to output CSV (auto-generated if None)
        skip_labeling: If True, skip weak supervision (use existing 'label' column)
    """
    
    logger.info(f"\n{'='*70}")
    logger.info(f"PREPROCESSING PIPELINE")
    logger.info(f"{'='*70}\n")
    
    # Validate input
    if not os.path.exists(input_file):
        logger.error(f"Input file not found: {input_file}")
        return None, None
    
    # Load data
    logger.info(f"Loading: {input_file}")
    try:
        df = pd.read_csv(input_file)
        logger.info(f"Loaded {len(df)} articles")
    except Exception as e:
        logger.error(f"Failed to load CSV: {e}")
        return None, None
    
    # Check if labels already exist
    has_labels = 'label' in df.columns and df['label'].notna().sum() > 0
    if has_labels:
        logger.info(f"[INFO] Found existing labels in dataset")
        skip_labeling = True
    
    # Check required columns
    required = ['headline', 'content_body']
    missing = [col for col in required if col not in df.columns]
    if missing:
        logger.error(f"Missing required columns: {missing}")
        return None, None
    
    initial_count = len(df)
    
    # Fill missing content_body with headline
    if df['content_body'].isna().any():
        logger.info("Filling missing content_body with headline...")
        df['content_body'] = df['content_body'].fillna(df['headline'])
    
    # Compute word_count if missing
    if 'word_count' not in df.columns:
        df['word_count'] = df['content_body'].apply(lambda x: len(str(x).split()))
    
    # Compute char_count if missing
    if 'char_count' not in df.columns:
        df['char_count'] = df['content_body'].apply(lambda x: len(str(x)))
    
    # 1. Quality Filtering
    logger.info("\n1. Quality Filtering...")
    df = df.dropna(subset=['headline', 'content_body'])
    df = df[df['word_count'] >= 5]  # Minimum 5 words
    df = df[df['word_count'] <= 10000]  # Max 10K words
    logger.info(f"   Retained {len(df)}/{initial_count}")
    
    if len(df) < 10:
        logger.error(f"Too few articles after filtering ({len(df)}). Need at least 10.")
        return None, None
    
    # 2. Deduplication
    logger.info("\n2. Deduplication...")
    dedup_col = 'content_hash' if 'content_hash' in df.columns else 'headline'
    df = df.drop_duplicates(subset=dedup_col)
    logger.info(f"   Retained {len(df)} unique")
    
    # 3. Weak Supervision (skip if labels already exist)
    if skip_labeling:
        logger.info("\n3. Using existing labels (skipping weak supervision)...")
        # Rename 'label' to 'weak_label' for consistency
        if 'label' in df.columns:
            df['weak_label'] = df['label'].astype(int)
        df['label_confidence'] = 1.0  # High confidence for ground truth
        credible = (df['weak_label'] == 0).sum()
        suspicious = (df['weak_label'] == 1).sum()
        logger.info(f"   Credible (0): {credible}")
        logger.info(f"   Suspicious (1): {suspicious}")
    else:
        logger.info("\n3. Weak Supervision Labeling...")
        labeler = WeakSupervisionLabeler()
        df = labeler.apply_labeling_functions(df)
    
    # 4. Text Preprocessing
    logger.info("\n4. Text Preprocessing...")
    preprocessor = TextPreprocessor()
    
    df['headline_cleaned'] = df['headline'].apply(preprocessor.clean_text)
    df['content_cleaned'] = df['content_body'].apply(preprocessor.clean_text)
    
    logger.info("   Creating processed text...")
    df['content_processed'] = df['content_body'].apply(preprocessor.preprocess_full)
    
    # 5. Linguistic Features
    logger.info("\n5. Extracting linguistic features...")
    
    # Sentence features
    df['sentence_count'] = df['content_body'].apply(
        lambda x: len(sent_tokenize(str(x))) if isinstance(x, str) else 0
    )
    df['avg_sentence_length'] = df['word_count'] / df['sentence_count'].replace(0, 1)
    
    # Punctuation
    df['punctuation_count'] = df['content_body'].apply(
        lambda x: sum(1 for c in str(x) if c in string.punctuation)
    )
    df['punctuation_density'] = df['punctuation_count'] / df['char_count'].replace(0, 1)
    
    # Other features
    df['capital_ratio'] = df['content_body'].apply(
        lambda x: sum(1 for c in str(x) if c.isupper()) / len(str(x)) if isinstance(x, str) and len(str(x)) > 0 else 0
    )
    df['question_marks'] = df['content_body'].str.count(r'\?')
    df['exclamation_marks'] = df['content_body'].str.count(r'!')
    df['avg_word_length'] = df['content_body'].apply(
        lambda x: np.mean([len(w) for w in str(x).split()]) if isinstance(x, str) and str(x) else 0
    )
    
    logger.info(f"   Added 8 linguistic features")
    
    # Save
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"preprocessed_data_{timestamp}.csv"
    
    df.to_csv(output_file, index=False, encoding='utf-8')
    
    # Summary
    logger.info(f"\n{'='*70}")
    logger.info(f"PREPROCESSING COMPLETE")
    logger.info(f"{'='*70}")
    logger.info(f"Output: {output_file}")
    logger.info(f"Articles: {len(df)}")
    
    credible = (df['weak_label']==0).sum()
    suspicious = (df['weak_label']==1).sum()
    logger.info(f"Credible: {credible} ({credible/len(df)*100:.1f}%)")
    logger.info(f"Suspicious: {suspicious} ({suspicious/len(df)*100:.1f}%)")
    logger.info(f"{'='*70}\n")
    
    return df, output_file

# ==================== MAIN ====================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess news data')
    parser.add_argument('input_file', help='Input CSV file')
    parser.add_argument('--output', '-o', help='Output file path')
    parser.add_argument('--skip-labeling', action='store_true', 
                        help='Skip weak supervision (use existing labels)')
    
    args = parser.parse_args()
    
    df, output_file = preprocess_dataset(
        args.input_file, 
        args.output, 
        skip_labeling=args.skip_labeling
    )
    
    if output_file:
        print(f"\nPreprocessed data: {output_file}")
        print("\nNext: python feature_engineering.py", output_file)