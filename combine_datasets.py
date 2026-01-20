"""
Combine fake news dataset with Kenyan news for training.
- fake_news_dataset.csv: Contains labeled fake/real news (20K samples)
- kenyan_news_master.csv: Kenyan news sources (treated as real/credible)
"""

import pandas as pd
import numpy as np
from datetime import datetime
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_fake_news_dataset(filepath='fake_news_dataset.csv', max_samples=None):
    """Load the fake news dataset."""
    logger.info(f"Loading fake news dataset from {filepath}...")
    df = pd.read_csv(filepath)
    
    # Standardize columns
    df = df.rename(columns={
        'title': 'headline',
        'text': 'content_body',
        'source': 'source_name',
        'date': 'publish_date'
    })
    
    # Convert label to binary (1 = suspicious/fake, 0 = credible/real)
    df['label'] = df['label'].map({'fake': 1, 'real': 0})
    
    # Add metadata columns
    df['data_source'] = 'fake_news_dataset'
    df['word_count'] = df['content_body'].fillna('').apply(lambda x: len(str(x).split()))
    df['char_count'] = df['content_body'].fillna('').apply(lambda x: len(str(x)))
    
    if max_samples and len(df) > max_samples:
        # Stratified sampling to maintain label balance
        df = df.groupby('label', group_keys=False).apply(
            lambda x: x.sample(n=min(len(x), max_samples // 2), random_state=42)
        ).reset_index(drop=True)
        logger.info(f"Sampled {len(df)} records from fake news dataset")
    
    logger.info(f"Fake news dataset: {len(df)} records")
    logger.info(f"  - Fake: {(df['label'] == 1).sum()}")
    logger.info(f"  - Real: {(df['label'] == 0).sum()}")
    
    return df


def load_kenyan_news(filepath='kenyan_news_master.csv'):
    """Load Kenyan news dataset (all treated as credible/real)."""
    logger.info(f"Loading Kenyan news from {filepath}...")
    df = pd.read_csv(filepath)
    
    # All Kenyan mainstream news is labeled as credible (0)
    df['label'] = 0
    df['data_source'] = 'kenyan_news'
    
    # Fill missing content with headline
    df['content_body'] = df['content_body'].fillna(df['headline'])
    
    # Recalculate word count
    df['word_count'] = df['content_body'].fillna('').apply(lambda x: len(str(x).split()))
    df['char_count'] = df['content_body'].fillna('').apply(lambda x: len(str(x)))
    
    logger.info(f"Kenyan news: {len(df)} records (all credible)")
    
    return df


def combine_datasets(fake_df, kenyan_df, balance_ratio=None):
    """
    Combine the two datasets.
    
    Args:
        fake_df: Fake news dataset with labels
        kenyan_df: Kenyan news (all credible)
        balance_ratio: If set, ratio of fake:real samples (e.g., 1.0 for equal)
    """
    logger.info("Combining datasets...")
    
    # Select common columns
    common_cols = ['headline', 'content_body', 'source_name', 'publish_date', 
                   'author', 'category', 'word_count', 'char_count', 'label', 'data_source']
    
    # Ensure all columns exist
    for col in common_cols:
        if col not in fake_df.columns:
            fake_df[col] = ''
        if col not in kenyan_df.columns:
            kenyan_df[col] = ''
    
    # Combine
    combined = pd.concat([
        fake_df[common_cols],
        kenyan_df[common_cols]
    ], ignore_index=True)
    
    # Optional: Balance the dataset
    if balance_ratio:
        n_fake = (combined['label'] == 1).sum()
        n_real = (combined['label'] == 0).sum()
        
        target_real = int(n_fake / balance_ratio)
        if target_real < n_real:
            # Downsample real
            real_samples = combined[combined['label'] == 0].sample(n=target_real, random_state=42)
            fake_samples = combined[combined['label'] == 1]
            combined = pd.concat([fake_samples, real_samples], ignore_index=True)
            logger.info(f"Balanced dataset: {len(fake_samples)} fake, {len(real_samples)} real")
    
    # Shuffle
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
    
    logger.info(f"\nCombined dataset: {len(combined)} total records")
    logger.info(f"  - Fake/Suspicious (1): {(combined['label'] == 1).sum()}")
    logger.info(f"  - Real/Credible (0): {(combined['label'] == 0).sum()}")
    logger.info(f"  - From fake_news_dataset: {(combined['data_source'] == 'fake_news_dataset').sum()}")
    logger.info(f"  - From kenyan_news: {(combined['data_source'] == 'kenyan_news').sum()}")
    
    return combined


def main():
    parser = argparse.ArgumentParser(description='Combine fake news and Kenyan news datasets')
    parser.add_argument('--fake-news', default='fake_news_dataset.csv', help='Path to fake news dataset')
    parser.add_argument('--kenyan-news', default='kenyan_news_master.csv', help='Path to Kenyan news')
    parser.add_argument('--output', default='combined_training_data.csv', help='Output file path')
    parser.add_argument('--max-fake-samples', type=int, default=None, 
                        help='Max samples from fake news dataset (for faster training)')
    parser.add_argument('--balance', type=float, default=None,
                        help='Balance ratio fake:real (e.g., 1.0 for equal)')
    
    args = parser.parse_args()
    
    # Load datasets
    fake_df = load_fake_news_dataset(args.fake_news, args.max_fake_samples)
    kenyan_df = load_kenyan_news(args.kenyan_news)
    
    # Combine
    combined = combine_datasets(fake_df, kenyan_df, args.balance)
    
    # Save
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = args.output.replace('.csv', f'_{timestamp}.csv') if args.output == 'combined_training_data.csv' else args.output
    
    combined.to_csv(output_file, index=False)
    logger.info(f"\n[SUCCESS] Combined dataset saved to: {output_file}")
    logger.info(f"\nNext step: python preprocessing.py {output_file} --skip-labeling")
    
    return output_file


if __name__ == '__main__':
    main()
