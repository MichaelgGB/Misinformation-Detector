"""
Data Preprocessing and Weak Supervision Labeling
Stage 1 & 2 of the pipeline
"""

import pandas as pd
import numpy as np
import re
import string
from datetime import datetime
import logging
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('averaged_perceptron_tagger')

# Download punkt_tab for newer NLTK versions
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------- WEAK SUPERVISION RULES ---------------- #

class WeakSupervisionLabeler:
    """
    Implements Snorkel-style weak supervision using labeling functions.
    Based on source credibility, linguistic patterns, and bias indicators.
    """
    
    def __init__(self):
        # Trusted Kenyan news sources
        self.trusted_sources = {
            'Standard_Headlines', 'Standard_Kenya', 'Standard_Politics',
            'Nation_News', 'BusinessDaily'
        }
        
        # Sensationalism indicators
        self.sensational_words = {
            'shocking', 'bombshell', 'explosive', 'unprecedented', 'shocking truth',
            'you won\'t believe', 'stunning', 'unbelievable', 'mind-blowing',
            'insane', 'crazy', 'wild', 'dramatic', 'massive', 'huge scandal'
        }
        
        # Emotional manipulation indicators
        self.emotional_words = {
            'outrage', 'fury', 'slams', 'blasts', 'destroys', 'annihilates',
            'panic', 'fear', 'terror', 'crisis', 'disaster', 'catastrophe'
        }
        
        # Clickbait patterns
        self.clickbait_patterns = [
            r'\d+ (?:things|ways|reasons|facts)',
            r'(?:will|can) change your life',
            r'what happens next',
            r'the truth about',
            r'they don\'t want you to know',
            r'number \d+ will',
            r'you won\'t believe',
        ]
        
        # Bias indicators (political)
        self.bias_indicators = {
            'extreme': ['always', 'never', 'all', 'none', 'everyone', 'nobody'],
            'loaded': ['regime', 'radical', 'extremist', 'puppet', 'corrupt'],
        }
        
        # Hedge words (uncertainty)
        self.hedge_words = {
            'allegedly', 'reportedly', 'supposedly', 'claimed', 'rumored',
            'some say', 'sources say', 'it is believed', 'possibly', 'maybe'
        }
    
    def lf_source_credibility(self, row):
        """Label based on source reputation."""
        source = row['source_name']
        if source in self.trusted_sources and row.get('category') != 'opinion':
            return 0  # Credible
        return -1  # Abstain
    
    def lf_sensational_headline(self, row):
        """Detect sensational headlines."""
        headline = row['headline'].lower()
        
        # Count sensational words
        count = sum(1 for word in self.sensational_words if word in headline)
        
        # Check clickbait patterns
        pattern_matches = sum(1 for pattern in self.clickbait_patterns 
                            if re.search(pattern, headline, re.IGNORECASE))
        
        # All caps words
        words = headline.split()
        caps_ratio = sum(1 for w in words if w.isupper() and len(w) > 2) / max(len(words), 1)
        
        # Excessive punctuation
        exclamation_count = headline.count('!')
        
        # More lenient scoring
        score = count + pattern_matches * 2 + (caps_ratio > 0.2) + (exclamation_count > 0)
        
        if score >= 2:  # Lowered from 3
            return 1  # Suspicious
        elif score == 0:
            return 0  # Credible
        return -1  # Abstain
    
    def lf_emotional_manipulation(self, row):
        """Detect emotional manipulation in content."""
        content = row['content_body'].lower()
        
        # Count emotional words
        count = sum(1 for word in self.emotional_words if word in content)
        
        # Normalize by word count
        word_count = row['word_count']
        emotion_density = count / max(word_count, 1) * 1000
        
        # More lenient thresholds
        if emotion_density > 3:  # Lowered from 5
            return 1  # Suspicious
        elif emotion_density < 0.5:  # More strict for credible
            return 0  # Credible
        return -1  # Abstain
    
    def lf_excessive_hedging(self, row):
        """Detect excessive use of hedge words."""
        content = row['content_body'].lower()
        
        count = sum(1 for word in self.hedge_words if word in content)
        hedge_density = count / max(row['word_count'], 1) * 1000
        
        # More lenient threshold
        if hedge_density > 5:  # Lowered from 8
            return 1  # Suspicious (too uncertain)
        return -1  # Abstain
    
    def lf_bias_language(self, row):
        """Detect biased language."""
        content = row['content_body'].lower()
        
        extreme_count = sum(1 for word in self.bias_indicators['extreme'] 
                          if f' {word} ' in f' {content} ')
        loaded_count = sum(1 for word in self.bias_indicators['loaded'] 
                         if word in content)
        
        # More lenient threshold
        score = extreme_count + loaded_count * 2
        
        if score > 3:  # Lowered from 5
            return 1  # Suspicious
        return -1  # Abstain
    
    def lf_quote_verification(self, row):
        """Check for proper attribution of quotes."""
        content = row['content_body']
        
        # Count quotes
        quote_count = content.count('"') // 2
        
        # Count attribution patterns
        attribution_patterns = [
            r'said', r'stated', r'told', r'according to', r'explained'
        ]
        attribution_count = sum(len(re.findall(pattern, content, re.IGNORECASE)) 
                               for pattern in attribution_patterns)
        
        if quote_count > 0:
            attribution_ratio = attribution_count / quote_count
            if attribution_ratio < 0.5:
                return 1  # Suspicious (unattributed quotes)
            elif attribution_ratio > 0.8:
                return 0  # Credible (well-attributed)
        
        return -1  # Abstain
    
    def lf_opinion_piece(self, row):
        """Label opinion pieces separately."""
        if row.get('category') == 'opinion' or row.get('is_opinion') == 1:
            return -1  # Abstain (opinions are different)
        return -1
    
    def apply_labeling_functions(self, df):
        """Apply all labeling functions and aggregate votes."""
        
        logger.info("Applying weak supervision labeling functions...")
        
        lfs = [
            self.lf_source_credibility,
            self.lf_sensational_headline,
            self.lf_emotional_manipulation,
            self.lf_excessive_hedging,
            self.lf_bias_language,
            self.lf_quote_verification,
        ]
        
        # Collect votes
        votes = np.zeros((len(df), len(lfs)))
        
        for i, lf in enumerate(lfs):
            logger.info(f"   Applying LF {i+1}/{len(lfs)}: {lf.__name__}")
            votes[:, i] = df.apply(lf, axis=1)
        
        # Aggregate votes using majority voting
        labels = []
        confidences = []
        
        for vote_row in votes:
            # Count votes (ignore -1 abstentions)
            credible_votes = np.sum(vote_row == 0)
            suspicious_votes = np.sum(vote_row == 1)
            total_votes = credible_votes + suspicious_votes
            
            if total_votes == 0:
                # No votes - default to credible with low confidence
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
        logger.info(f"\nLabeling statistics:")
        credible_count = sum(1 for l in labels if l == 0)
        suspicious_count = sum(1 for l in labels if l == 1)
        logger.info(f"   Credible: {credible_count} ({credible_count/len(labels)*100:.1f}%)")
        logger.info(f"   Suspicious: {suspicious_count} ({suspicious_count/len(labels)*100:.1f}%)")
        logger.info(f"   Avg confidence: {np.mean(confidences):.3f}")
        
        return df

# ---------------- TEXT PREPROCESSING ---------------- #

class TextPreprocessor:
    """Clean and normalize text data."""
    
    def __init__(self, language='english'):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words(language))
    
    def clean_text(self, text):
        """Basic cleaning."""
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text):
        """Tokenize text."""
        return word_tokenize(text)
    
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
        text = self.clean_text(text)
        tokens = self.tokenize(text)
        tokens = self.remove_punctuation(tokens)
        tokens = self.remove_stopwords(tokens)
        tokens = self.lemmatize(tokens)
        return ' '.join(tokens)

# ---------------- MAIN PREPROCESSING FUNCTION ---------------- #

def preprocess_dataset(input_file, output_file=None):
    """Main preprocessing function."""
    
    logger.info(f"\n{'='*70}")
    logger.info(f"PREPROCESSING PIPELINE")
    logger.info(f"{'='*70}\n")
    logger.info(f"Loading data from: {input_file}")
    
    # Load data
    df = pd.read_csv(input_file)
    initial_count = len(df)
    logger.info(f"Loaded {initial_count} articles")
    
    # 1. Data Quality Filtering
    logger.info("\n1. Quality Filtering...")
    df = df.dropna(subset=['headline', 'content_body'])
    df = df[df['word_count'] >= 200]
    df = df[df['word_count'] <= 5000]
    logger.info(f"   Retained {len(df)}/{initial_count} articles")
    
    # 2. Remove duplicates
    logger.info("\n2. Deduplication...")
    df = df.drop_duplicates(subset='content_hash')
    logger.info(f"   Retained {len(df)} unique articles")
    
    # 3. Apply weak supervision labeling
    logger.info("\n3. Weak Supervision Labeling...")
    labeler = WeakSupervisionLabeler()
    df = labeler.apply_labeling_functions(df)
    
    # 4. Text preprocessing
    logger.info("\n4. Text Preprocessing...")
    preprocessor = TextPreprocessor()
    
    # Create cleaned versions
    df['headline_cleaned'] = df['headline'].apply(preprocessor.clean_text)
    df['content_cleaned'] = df['content_body'].apply(preprocessor.clean_text)
    
    # Create fully processed versions (for traditional ML)
    logger.info("   Creating processed text...")
    df['content_processed'] = df['content_body'].apply(preprocessor.preprocess_full)
    
    # 5. Add linguistic features
    logger.info("\n5. Extracting linguistic features...")
    
    # Sentence count
    df['sentence_count'] = df['content_body'].apply(
        lambda x: len(sent_tokenize(x)) if isinstance(x, str) else 0
    )
    
    # Average sentence length
    df['avg_sentence_length'] = df['word_count'] / df['sentence_count'].replace(0, 1)
    
    # Punctuation density
    df['punctuation_count'] = df['content_body'].apply(
        lambda x: sum(1 for c in x if c in string.punctuation) if isinstance(x, str) else 0
    )
    df['punctuation_density'] = df['punctuation_count'] / df['char_count'].replace(0, 1)
    
    # Capital letter ratio
    df['capital_ratio'] = df['content_body'].apply(
        lambda x: sum(1 for c in x if c.isupper()) / len(x) if isinstance(x, str) and len(x) > 0 else 0
    )
    
    # Question marks and exclamation marks
    df['question_marks'] = df['content_body'].str.count(r'\?')
    df['exclamation_marks'] = df['content_body'].str.count(r'!')
    
    # Readability (simple version - avg word length)
    df['avg_word_length'] = df['content_body'].apply(
        lambda x: np.mean([len(w) for w in x.split()]) if isinstance(x, str) and x else 0
    )
    
    logger.info(f"   Added {len([c for c in df.columns if c.endswith('_count') or c.endswith('_ratio')])} features")
    
    # 6. Save preprocessed data
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"preprocessed_data_{timestamp}.csv"
    
    df.to_csv(output_file, index=False)
    
    logger.info(f"\n{'='*70}")
    logger.info(f"PREPROCESSING COMPLETE")
    logger.info(f"{'='*70}")
    logger.info(f"Output file: {output_file}")
    logger.info(f"Final dataset: {len(df)} articles")
    logger.info(f"Label distribution:")
    credible_final = (df['weak_label']==0).sum()
    suspicious_final = (df['weak_label']==1).sum()
    logger.info(f"   Credible: {credible_final} ({credible_final/len(df)*100:.1f}%)")
    logger.info(f"   Suspicious: {suspicious_final} ({suspicious_final/len(df)*100:.1f}%)")
    logger.info(f"{'='*70}\n")
    
    return df, output_file

# ---------------- MAIN ---------------- #

if __name__ == "__main__":
    import sys
    
    # Fix Windows console encoding for emojis
    if sys.platform == 'win32':
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    
    if len(sys.argv) < 2:
        print("Usage: python preprocessing.py <input_csv_file>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    df, output_file = preprocess_dataset(input_file)
    
    print(f"\nPreprocessed data saved to: {output_file}")
    print(f"\nSample of processed data:")
    print(df[['headline', 'weak_label', 'label_confidence', 'word_count']].head())