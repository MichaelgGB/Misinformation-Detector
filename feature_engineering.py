"""
Feature Engineering: Classical NLP Features + Transformer Embeddings
Stage 2 of the pipeline
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import StandardScaler
import logging
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------- CLASSICAL NLP FEATURES ---------------- #

class ClassicalFeatureExtractor:
    """Extract traditional NLP features."""
    
    def __init__(self):
        # TF-IDF vectorizer
        self.tfidf = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        
        # For n-gram features
        self.ngram_vectorizer = CountVectorizer(
            max_features=1000,
            ngram_range=(2, 3),
            min_df=2
        )
        
        self.scaler = StandardScaler()
        self.fitted = False
    
    def extract_tfidf_features(self, texts, fit=True):
        """Extract TF-IDF features."""
        logger.info("   Extracting TF-IDF features...")
        
        if fit:
            tfidf_matrix = self.tfidf.fit_transform(texts)
        else:
            tfidf_matrix = self.tfidf.transform(texts)
        
        logger.info(f"   TF-IDF shape: {tfidf_matrix.shape}")
        return tfidf_matrix
    
    def extract_ngram_features(self, texts, fit=True):
        """Extract n-gram count features."""
        logger.info("   Extracting n-gram features...")
        
        if fit:
            ngram_matrix = self.ngram_vectorizer.fit_transform(texts)
        else:
            ngram_matrix = self.ngram_vectorizer.transform(texts)
        
        logger.info(f"   N-gram shape: {ngram_matrix.shape}")
        return ngram_matrix
    
    def extract_linguistic_features(self, df):
        """Extract hand-crafted linguistic features."""
        logger.info("   Extracting linguistic features...")
        
        features = []
        feature_names = []
        
        # Word-level features
        if 'word_count' in df.columns:
            features.append(df['word_count'].values.reshape(-1, 1))
            feature_names.append('word_count')
        
        if 'avg_word_length' in df.columns:
            features.append(df['avg_word_length'].values.reshape(-1, 1))
            feature_names.append('avg_word_length')
        
        # Sentence features
        if 'sentence_count' in df.columns:
            features.append(df['sentence_count'].values.reshape(-1, 1))
            feature_names.append('sentence_count')
        
        if 'avg_sentence_length' in df.columns:
            features.append(df['avg_sentence_length'].values.reshape(-1, 1))
            feature_names.append('avg_sentence_length')
        
        # Punctuation features
        if 'punctuation_density' in df.columns:
            features.append(df['punctuation_density'].values.reshape(-1, 1))
            feature_names.append('punctuation_density')
        
        if 'question_marks' in df.columns:
            features.append(df['question_marks'].values.reshape(-1, 1))
            feature_names.append('question_marks')
        
        if 'exclamation_marks' in df.columns:
            features.append(df['exclamation_marks'].values.reshape(-1, 1))
            feature_names.append('exclamation_marks')
        
        # Capital letter ratio
        if 'capital_ratio' in df.columns:
            features.append(df['capital_ratio'].values.reshape(-1, 1))
            feature_names.append('capital_ratio')
        
        # Title length
        if 'headline' in df.columns:
            title_lengths = df['headline'].str.len().values.reshape(-1, 1)
            features.append(title_lengths)
            feature_names.append('title_length')
        
        # Combine all features
        if features:
            feature_matrix = np.hstack(features)
            logger.info(f"   Linguistic features shape: {feature_matrix.shape}")
            return feature_matrix, feature_names
        
        return None, []
    
    def extract_all_classical(self, df, text_column='content_processed', fit=True):
        """Extract all classical features."""
        logger.info("\nExtracting classical NLP features...")
        
        # TF-IDF features
        tfidf_features = self.extract_tfidf_features(df[text_column].fillna(''), fit=fit)
        
        # Linguistic features
        ling_features, ling_names = self.extract_linguistic_features(df)
        
        # Scale linguistic features
        if ling_features is not None:
            if fit:
                ling_features_scaled = self.scaler.fit_transform(ling_features)
            else:
                ling_features_scaled = self.scaler.transform(ling_features)
        else:
            ling_features_scaled = np.array([])
        
        self.fitted = True
        
        return {
            'tfidf': tfidf_features,
            'linguistic': ling_features_scaled,
            'linguistic_names': ling_names
        }
    
    def save(self, filepath='classical_features.pkl'):
        """Save fitted extractors."""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'tfidf': self.tfidf,
                'ngram': self.ngram_vectorizer,
                'scaler': self.scaler
            }, f)
        logger.info(f"   Saved feature extractors to {filepath}")
    
    def load(self, filepath='classical_features.pkl'):
        """Load fitted extractors."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.tfidf = data['tfidf']
            self.ngram_vectorizer = data['ngram']
            self.scaler = data['scaler']
            self.fitted = True
        logger.info(f"   Loaded feature extractors from {filepath}")

# ---------------- TRANSFORMER EMBEDDINGS ---------------- #

class TransformerEmbedder:
    """Extract embeddings using DistilBERT or similar models."""
    
    def __init__(self, model_name='distilbert-base-uncased', max_length=512):
        self.model_name = model_name
        self.max_length = max_length
        self.model = None
        self.tokenizer = None
        
        try:
            from transformers import AutoModel, AutoTokenizer
            import torch
            self.has_transformers = True
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        except ImportError:
            self.has_transformers = False
            logger.warning("⚠️  transformers not installed. Install with: pip install transformers torch")
    
    def load_model(self):
        """Load the transformer model."""
        if not self.has_transformers:
            return False
        
        try:
            from transformers import AutoModel, AutoTokenizer
            
            logger.info(f"   Loading {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"   Model loaded on {self.device}")
            return True
        except Exception as e:
            logger.error(f"   Failed to load model: {e}")
            return False
    
    def get_embeddings(self, texts, batch_size=8):
        """Extract embeddings for texts."""
        import torch
        
        if self.model is None:
            if not self.load_model():
                return None
        
        logger.info(f"   Extracting embeddings for {len(texts)} texts...")
        
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt'
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use [CLS] token embedding (first token)
                embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                all_embeddings.append(embeddings)
            
            if (i // batch_size + 1) % 10 == 0:
                logger.info(f"   Processed {min(i+batch_size, len(texts))}/{len(texts)} texts")
        
        all_embeddings = np.vstack(all_embeddings)
        logger.info(f"   Embeddings shape: {all_embeddings.shape}")
        
        return all_embeddings
    
    def extract_and_save(self, df, text_column='content_cleaned', output_file='embeddings.npy'):
        """Extract embeddings and save to file."""
        texts = df[text_column].fillna('').tolist()
        embeddings = self.get_embeddings(texts)
        
        if embeddings is not None:
            np.save(output_file, embeddings)
            logger.info(f"   Saved embeddings to {output_file}")
        
        return embeddings

# ---------------- SENTIMENT FEATURES ---------------- #

def extract_sentiment_features(df, text_column='content_cleaned'):
    """Extract sentiment features using TextBlob or VADER."""
    logger.info("\nExtracting sentiment features...")
    
    try:
        from textblob import TextBlob
        
        logger.info("   Using TextBlob for sentiment analysis...")
        sentiments = df[text_column].fillna('').apply(
            lambda x: TextBlob(str(x)).sentiment.polarity
        )
        subjectivity = df[text_column].fillna('').apply(
            lambda x: TextBlob(str(x)).sentiment.subjectivity
        )
        
        df['sentiment_polarity'] = sentiments
        df['sentiment_subjectivity'] = subjectivity
        
        logger.info(f"   Sentiment features added")
        return df
        
    except ImportError:
        logger.warning("   TextBlob not installed. Skipping sentiment features.")
        return df

# ---------------- HYBRID FEATURE COMBINER ---------------- #

class HybridFeatureCombiner:
    """Combine classical and transformer features."""
    
    def __init__(self):
        self.classical_extractor = ClassicalFeatureExtractor()
        self.transformer_embedder = None
    
    def fit_transform(self, df, text_column='content_processed', 
                     use_transformers=True, save_path='features/'):
        """Extract and combine all features."""
        
        logger.info(f"\n{'='*70}")
        logger.info(f"HYBRID FEATURE EXTRACTION")
        logger.info(f"{'='*70}\n")
        
        # Extract classical features
        classical_features = self.classical_extractor.extract_all_classical(
            df, text_column=text_column, fit=True
        )
        
        # Extract transformer embeddings
        transformer_embeddings = None
        if use_transformers:
            logger.info("\nExtracting transformer embeddings...")
            self.transformer_embedder = TransformerEmbedder()
            transformer_embeddings = self.transformer_embedder.extract_and_save(
                df, 
                text_column=text_column.replace('_processed', '_cleaned'),
                output_file=f'{save_path}embeddings.npy'
            )
        
        # Extract sentiment features
        df = extract_sentiment_features(df)
        
        # Save classical feature extractor
        self.classical_extractor.save(f'{save_path}classical_features.pkl')
        
        # Combine features for hybrid model
        features_dict = {
            'classical': classical_features,
            'transformer': transformer_embeddings,
            'dataframe': df
        }
        
        logger.info(f"\n{'='*70}")
        logger.info(f"FEATURE EXTRACTION COMPLETE")
        logger.info(f"{'='*70}")
        logger.info(f"TF-IDF features: {classical_features['tfidf'].shape}")
        logger.info(f"Linguistic features: {classical_features['linguistic'].shape}")
        if transformer_embeddings is not None:
            logger.info(f"Transformer embeddings: {transformer_embeddings.shape}")
        logger.info(f"{'='*70}\n")
        
        return features_dict
    
    def transform(self, df, text_column='content_processed', 
                  embeddings_path='features/embeddings.npy'):
        """Transform new data using fitted extractors."""
        
        # Classical features
        classical_features = self.classical_extractor.extract_all_classical(
            df, text_column=text_column, fit=False
        )
        
        # Load transformer embeddings if available
        transformer_embeddings = None
        try:
            transformer_embeddings = np.load(embeddings_path)
        except:
            pass
        
        # Sentiment
        df = extract_sentiment_features(df)
        
        return {
            'classical': classical_features,
            'transformer': transformer_embeddings,
            'dataframe': df
        }

# ---------------- MAIN FUNCTION ---------------- #

def extract_features(input_file, output_dir='features/', use_transformers=True):
    """Main feature extraction pipeline."""
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"Loading preprocessed data from: {input_file}")
    df = pd.read_csv(input_file)
    
    # Initialize combiner
    combiner = HybridFeatureCombiner()
    
    # Extract features
    features = combiner.fit_transform(
        df, 
        text_column='content_processed',
        use_transformers=use_transformers,
        save_path=output_dir
    )
    
    # Save feature matrix for classical models
    from scipy.sparse import hstack, save_npz
    
    # Combine TF-IDF and linguistic features
    classical_matrix = hstack([
        features['classical']['tfidf'],
        features['classical']['linguistic']
    ])
    
    save_npz(f'{output_dir}classical_features.npz', classical_matrix)
    logger.info(f"Saved classical feature matrix: {classical_matrix.shape}")
    
    # Save labels
    labels = df['weak_label'].values
    np.save(f'{output_dir}labels.npy', labels)
    
    # Save metadata
    metadata = {
        'n_samples': len(df),
        'n_features_tfidf': features['classical']['tfidf'].shape[1],
        'n_features_linguistic': features['classical']['linguistic'].shape[1],
        'feature_names_linguistic': features['classical']['linguistic_names'],
        'has_transformers': features['transformer'] is not None
    }
    
    import json
    with open(f'{output_dir}metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Save updated dataframe with sentiment
    df.to_csv(f'{output_dir}data_with_features.csv', index=False)
    
    logger.info(f"\n✅ All features saved to: {output_dir}")
    
    return features, df

# ---------------- MAIN ---------------- #

if __name__ == "__main__":
    import sys
    import os
    
    # Fix Windows console encoding
    if sys.platform == 'win32':
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    
    if len(sys.argv) < 2:
        print("Usage: python feature_engineering.py <preprocessed_csv_file> [--no-transformers]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    use_transformers = '--no-transformers' not in sys.argv
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f'features_{timestamp}/'
    
    features, df = extract_features(input_file, output_dir, use_transformers)
    
    print(f"\n✅ Features extracted successfully!")
    print(f"   Output directory: {output_dir}")
    print(f"   Files created:")
    for file in os.listdir(output_dir):
        print(f"      - {file}")