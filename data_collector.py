"""
Enhanced Kenyan News Data Collection Script
Fixed to always export a dataset file for the pipeline
"""

import feedparser
import pandas as pd
import requests
from bs4 import BeautifulSoup
import hashlib
import uuid
import time
import json
from datetime import datetime, timezone, timedelta
import logging
import sqlite3
from collections import defaultdict
import re
from urllib.parse import urljoin, urlparse
import warnings
warnings.filterwarnings('ignore')

# Initialize logger FIRST
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('news_collection.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ---------------- CONFIG ---------------- #

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

# Verified working RSS feeds for Kenyan news sites
RSS_FEEDS = {
    # --- GROUP A: THE GROUND TRUTH (Legacy Media) ---
    # High credibility, verified reporting. Used as the baseline for "true" news.
    "Standard_Headlines": "https://www.standardmedia.co.ke/rss/headlines.php",
    "Standard_Politics": "https://www.standardmedia.co.ke/rss/politics.php", # Critical for election/policy claims
    "Standard_Kenya": "https://www.standardmedia.co.ke/rss/kenya.php",
    "CapitalFM_News": "https://www.capitalfm.co.ke/news/feed/", # Fast breaking news timestamps
    "TheStar_Kenya": "https://www.the-star.co.ke/rss", # Strong on political scoops/gossip verification
    
    # --- GROUP B: THE VIRAL VECTORS (Digital Natives) ---
    # High volume, sensational headlines. Often the source of viral narratives.
    "Tuko_Politics": "https://www.tuko.co.ke/rss/politics.rss", # High-risk category for polarization
    "Tuko_News": "https://www.tuko.co.ke/rss/kenya.rss",
    "Kenyans_News": "https://www.kenyans.co.ke/feeds/news", # Essential for verifying viral "Digital Cards"
    "PulseLive_Kenya": "https://www.pulselive.co.ke/rss", # Youth demographic/Sheng slang corpus
    "Mpasho_Ent": "https://mpasho.co.ke/feed/", # Celebrity/Lifestyle (often used for distraction campaigns)

    # --- GROUP C: OFFICIAL & VERIFICATION (Labels) ---
    # Government narratives and explicit Fact-Checks.
    "KNA_National": "https://kenyanews.go.ke/feed", # Official Govt state record (Kenya News Agency)
    "PesaCheck": "https://medium.com/feed/pesacheck", # THE GOLD MINE: labeled "False/True" training data
    
    # --- GROUP D: DOMAIN SPECIFIC (Specialized Knowledge) ---
    # Used to verify technical, medical, or swahili claims.
    "Techweez": "https://techweez.com/feed/", # Tech/Finance scams verification
    "Science_Africa": "https://scienceafrica.co.ke/feed/", # Climate/Health misinformation verification
}

MIN_TEXT_LENGTH = 300
MAX_TEXT_LENGTH = 10000
SLEEP_TIME = 1.5
MAX_ENTRIES_PER_FEED = 1000
MIN_PUBLISH_DAYS = 300  # Collect articles from last 30 days

# ---------------- DATABASE ---------------- #

class ArticleDatabase:
    """SQLite database for deduplication and tracking."""
    
    def __init__(self, db_path="news_articles.db"):
        self.conn = sqlite3.connect(db_path)
        self.create_tables()
        logger.info(f"Database initialized: {db_path}")
    
    def create_tables(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS articles (
                content_hash TEXT PRIMARY KEY,
                source_name TEXT,
                headline TEXT,
                url TEXT UNIQUE,
                publish_date TEXT,
                collected_date TEXT,
                word_count INTEGER,
                category TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS collection_stats (
                run_id TEXT PRIMARY KEY,
                total_articles INTEGER,
                sources_collected INTEGER,
                start_time TEXT,
                end_time TEXT,
                success_rate REAL
            )
        ''')
        
        # Create indices for faster lookups
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_source ON articles(source_name)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_date ON articles(collected_date)')
        
        self.conn.commit()
    
    def article_exists(self, content_hash=None, url=None):
        """Check if article already exists by hash or URL."""
        cursor = self.conn.cursor()
        if content_hash:
            cursor.execute("SELECT 1 FROM articles WHERE content_hash = ?", (content_hash,))
        elif url:
            cursor.execute("SELECT 1 FROM articles WHERE url = ?", (url,))
        else:
            return False
        return cursor.fetchone() is not None
    
    def add_article(self, article_data):
        cursor = self.conn.cursor()
        try:
            cursor.execute('''
                INSERT INTO articles 
                (content_hash, source_name, headline, url, publish_date, 
                 collected_date, word_count, category)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                article_data['content_hash'],
                article_data['source_name'],
                article_data['headline'][:500],
                article_data['url'],
                article_data.get('publish_date', ''),
                datetime.now(timezone.utc).isoformat(),
                article_data.get('word_count', 0),
                article_data.get('category', '')
            ))
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False
    
    def get_stats(self, days=7):
        """Get collection statistics."""
        cursor = self.conn.cursor()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        
        cursor.execute('''
            SELECT 
                COUNT(*) as total,
                COUNT(DISTINCT source_name) as sources,
                SUM(word_count) as total_words,
                AVG(word_count) as avg_words
            FROM articles 
            WHERE collected_date > ?
        ''', (cutoff,))
        
        return cursor.fetchone()
    
    def get_source_distribution(self):
        """Get article count per source."""
        cursor = self.conn.cursor()
        cursor.execute('''
            SELECT source_name, COUNT(*) as count, AVG(word_count) as avg_words
            FROM articles 
            GROUP BY source_name
            ORDER BY count DESC
        ''')
        return cursor.fetchall()
    
    def get_all_articles(self, days=7):
        """Get all articles from the database for export."""
        cursor = self.conn.cursor()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        
        cursor.execute('''
            SELECT 
                content_hash,
                source_name,
                headline,
                url,
                publish_date,
                collected_date,
                word_count,
                category
            FROM articles 
            WHERE collected_date > ?
            ORDER BY collected_date DESC
        ''', (cutoff,))
        
        columns = ['content_hash', 'source_name', 'headline', 'url', 
                   'publish_date', 'collected_date', 'word_count', 'category']
        rows = cursor.fetchall()
        
        return [dict(zip(columns, row)) for row in rows]
    
    def close(self):
        self.conn.close()

# ---------------- HELPERS ---------------- #

def create_session():
    """Create robust HTTP session with retries."""
    session = requests.Session()
    
    retry_strategy = requests.packages.urllib3.util.retry.Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "OPTIONS"]
    )
    
    adapter = requests.adapters.HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Accept-Encoding": "gzip, deflate",
        "Connection": "keep-alive"
    })
    
    return session

def clean_text(text):
    """Clean and normalize article text."""
    if not text:
        return ""
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove common boilerplate
    patterns = [
        r'READ ALSO:.*?(?=\n|$)',
        r'RECOMMENDED:.*?(?=\n|$)',
        r'Click here to.*?(?=\n|$)',
        r'Subscribe to.*?(?=\n|$)',
        r'Follow us on.*?(?=\n|$)',
        r'Copyright.*?(?=\n|$)',
    ]
    
    for pattern in patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    
    return text.strip()

def extract_article_text(url, session, timeout=15):
    """Extract article text with multiple fallback strategies."""
    if not url:
        return None
    
    try:
        # Try newspaper3k first (optional dependency)
        try:
            from newspaper import Article
            article = Article(url)
            article.download()
            article.parse()
            if len(article.text) >= MIN_TEXT_LENGTH:
                return clean_text(article.text)
        except ImportError:
            pass  # newspaper3k not installed
        except Exception as e:
            logger.debug(f"Newspaper3k failed for {url}: {e}")
        
        # Fallback to BeautifulSoup
        response = session.get(url, timeout=timeout)
        if response.status_code != 200:
            return None
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove unwanted elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header', 
                            'aside', 'iframe', 'form', 'advertisement']):
            element.decompose()
        
        # Try multiple content selectors
        content = None
        selectors = [
            'article', '[role="article"]', '.article-content', '.story-content',
            '.post-content', '.entry-content', '.article-body', '.story-body',
            '#article-body', 'main'
        ]
        
        for selector in selectors:
            elements = soup.select(selector)
            for element in elements:
                text = element.get_text(separator=' ', strip=True)
                if len(text) > len(content or ''):
                    content = text
        
        # Last resort: collect all paragraphs
        if not content or len(content) < MIN_TEXT_LENGTH:
            paragraphs = soup.find_all('p')
            texts = [p.get_text(strip=True) for p in paragraphs 
                    if len(p.get_text(strip=True)) > 50]
            content = ' '.join(texts)
        
        if content:
            content = clean_text(content)
            if MIN_TEXT_LENGTH <= len(content) <= MAX_TEXT_LENGTH:
                return content
        
        return None
        
    except Exception as e:
        logger.debug(f"Extraction failed for {url}: {str(e)[:100]}")
        return None

def parse_date(date_str):
    """Parse various date formats from RSS feeds."""
    if not date_str:
        return None
    
    formats = [
        '%a, %d %b %Y %H:%M:%S %z',
        '%a, %d %b %Y %H:%M:%S %Z',
        '%Y-%m-%dT%H:%M:%S%z',
        '%Y-%m-%d %H:%M:%S',
        '%d %b %Y'
    ]
    
    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt)
        except:
            continue
    
    return None

def extract_category(source_name, url):
    """Extract article category from source name or URL."""
    categories = {
        'politics': ['politics', 'government', 'election'],
        'business': ['business', 'economy', 'finance', 'market'],
        'opinion': ['opinion', 'columnist', 'editorial'],
        'sports': ['sports', 'football', 'athletics'],
        'news': ['news', 'kenya', 'headlines']
    }
    
    source_lower = source_name.lower()
    url_lower = url.lower() if url else ''
    
    for category, keywords in categories.items():
        if any(kw in source_lower or kw in url_lower for kw in keywords):
            return category
    
    return 'general'

# ---------------- MAIN COLLECTION ---------------- #

def collect_articles(db, run_id=None):
    """Main collection function with robust error handling."""
    
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    start_time = datetime.now(timezone.utc)
    session = create_session()
    
    all_articles = []
    stats = defaultdict(int)
    
    logger.info(f"\n{'='*70}")
    logger.info(f"Starting collection run: {run_id}")
    logger.info(f"Target sources: {len(RSS_FEEDS)}")
    logger.info(f"{'='*70}\n")
    
    for source_name, feed_url in RSS_FEEDS.items():
        source_start = time.time()
        logger.info(f"\n📰 Processing: {source_name}")
        logger.info(f"   URL: {feed_url}")
        
        try:
            # Parse RSS feed
            feed = feedparser.parse(feed_url)
            
            if not feed.entries:
                logger.warning(f"   ❌ No entries found")
                stats['failed_sources'] += 1
                continue
            
            logger.info(f"   Found {len(feed.entries)} entries")
            stats['total_entries'] += len(feed.entries)
            
            # Process entries
            collected = 0
            skipped = 0
            
            for idx, entry in enumerate(feed.entries[:MAX_ENTRIES_PER_FEED], 1):
                try:
                    # Get basic info
                    title = entry.get('title', 'No title')
                    url = entry.get('link', '')
                    
                    if not url:
                        skipped += 1
                        continue
                    
                    # Check if already collected
                    if db.article_exists(url=url):
                        skipped += 1
                        continue
                    
                    # Extract content
                    content = extract_article_text(url, session)
                    
                    if not content:
                        skipped += 1
                        continue
                    
                    # Create content hash
                    content_hash = hashlib.sha256(
                        (content + title).encode('utf-8')
                    ).hexdigest()
                    
                    # Check hash-based duplication
                    if db.article_exists(content_hash=content_hash):
                        skipped += 1
                        continue
                    
                    # Parse date
                    pub_date = parse_date(entry.get('published', ''))
                    
                    # Create article record
                    article = {
                        'article_id': str(uuid.uuid4()),
                        'run_id': run_id,
                        'timestamp': datetime.now(timezone.utc).isoformat(),
                        'source_name': source_name,
                        'headline': title[:500],
                        'content_body': content,
                        'content_hash': content_hash,
                        'url': url,
                        'publish_date': pub_date.isoformat() if pub_date else '',
                        'author': entry.get('author', '')[:200],
                        'word_count': len(content.split()),
                        'char_count': len(content),
                        'category': extract_category(source_name, url),
                        'language_tag': 'en'
                    }
                    
                    # Add to database
                    if db.add_article(article):
                        all_articles.append(article)
                        collected += 1
                        stats['total_collected'] += 1
                        
                        if collected % 5 == 0:
                            logger.info(f"   Progress: {collected}/{idx} collected")
                    
                    # Respectful delay
                    time.sleep(SLEEP_TIME)
                    
                except KeyboardInterrupt:
                    logger.info("\n⚠️  Collection interrupted by user")
                    raise
                except Exception as e:
                    logger.debug(f"   Entry error: {str(e)[:100]}")
                    stats['failed_articles'] += 1
                    continue
            
            # Source summary
            elapsed = time.time() - source_start
            logger.info(f"   ✅ Collected: {collected} | Skipped: {skipped} | Time: {elapsed:.1f}s")
            
            if collected > 0:
                stats['successful_sources'] += 1
            
            # Delay between sources
            time.sleep(2)
            
        except KeyboardInterrupt:
            logger.info("\n⚠️  Collection stopped")
            break
        except Exception as e:
            logger.error(f"   ❌ Source error: {str(e)[:100]}")
            stats['failed_sources'] += 1
            continue
    
    session.close()
    
    # Final statistics
    end_time = datetime.now(timezone.utc)
    duration = (end_time - start_time).total_seconds()
    
    logger.info(f"\n{'='*70}")
    logger.info(f"COLLECTION COMPLETE")
    logger.info(f"{'='*70}")
    logger.info(f"Duration: {duration/60:.1f} minutes")
    logger.info(f"New articles collected: {stats['total_collected']}")
    logger.info(f"Successful sources: {stats['successful_sources']}/{len(RSS_FEEDS)}")
    if stats['total_entries'] > 0:
        logger.info(f"Success rate: {stats['total_collected']/stats['total_entries']*100:.1f}%")
    logger.info(f"{'='*70}\n")
    
    return all_articles, stats

# ---------------- SAVE & EXPORT ---------------- #

def export_database_to_csv(db, filename=None, days=7):
    """Export all articles from database to CSV."""
    
    logger.info(f"\nExporting articles from last {days} days...")
    
    # Get all articles from database
    articles = db.get_all_articles(days=days)
    
    if not articles:
        logger.warning("No articles found in database for export")
        return None
    
    # For articles that only have metadata, we need to add missing fields
    # This happens when articles are already in DB but not in memory
    for article in articles:
        if 'content_body' not in article:
            article['content_body'] = ''  # Will be filled later if needed
        if 'article_id' not in article:
            article['article_id'] = str(uuid.uuid4())
        if 'run_id' not in article:
            article['run_id'] = datetime.now().strftime("%Y%m%d_%H%M%S")
        if 'timestamp' not in article:
            article['timestamp'] = article.get('collected_date', datetime.now(timezone.utc).isoformat())
        if 'author' not in article:
            article['author'] = ''
        if 'char_count' not in article:
            article['char_count'] = article.get('word_count', 0) * 5  # estimate
        if 'language_tag' not in article:
            article['language_tag'] = 'en'
    
    df = pd.DataFrame(articles)
    
    # Data validation
    logger.info("Validating dataset...")
    
    # Remove duplicates
    initial_count = len(df)
    df = df.drop_duplicates(subset='content_hash')
    logger.info(f"   Removed {initial_count - len(df)} duplicate articles")
    
    # Quality filtering
    df = df[df['word_count'] >= 200]
    df = df[df['word_count'] <= 5000]
    logger.info(f"   Filtered to {len(df)} quality articles")
    
    # Add derived features
    df['has_author'] = df['author'].apply(lambda x: 1 if x and len(x) > 0 else 0)
    df['title_length'] = df['headline'].str.len()
    
    # Generate filename
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"kenyan_news_{timestamp}.csv"
    
    # Save
    df.to_csv(filename, index=False, encoding='utf-8')
    logger.info(f"\n✅ Dataset saved: {filename}")
    
    # Print statistics
    print(f"\n{'='*70}")
    print(f"DATASET STATISTICS")
    print(f"{'='*70}")
    print(f"Total articles: {len(df)}")
    print(f"Unique sources: {df['source_name'].nunique()}")
    print(f"Total words: {df['word_count'].sum():,}")
    print(f"Avg words/article: {df['word_count'].mean():.0f}")
    print(f"\nCategory distribution:")
    print(df['category'].value_counts().to_string())
    print(f"\nSource distribution:")
    print(df['source_name'].value_counts().head(10).to_string())
    print(f"{'='*70}\n")
    
    return filename

def save_dataset(articles, filename=None):
    """Save collected articles to CSV with validation."""
    
    if not articles:
        logger.warning("No new articles to save")
        return None
    
    df = pd.DataFrame(articles)
    
    # Data validation
    logger.info("\nValidating dataset...")
    
    # Remove duplicates
    initial_count = len(df)
    df = df.drop_duplicates(subset='content_hash')
    logger.info(f"   Removed {initial_count - len(df)} duplicate articles")
    
    # Quality filtering
    df = df[df['word_count'] >= 200]
    df = df[df['word_count'] <= 5000]
    logger.info(f"   Filtered to {len(df)} quality articles")
    
    # Add derived features
    df['has_author'] = df['author'].apply(lambda x: 1 if x and len(x) > 0 else 0)
    df['title_length'] = df['headline'].str.len()
    df['avg_word_length'] = df['content_body'].apply(
        lambda x: sum(len(word) for word in x.split()) / max(len(x.split()), 1)
    )
    
    # Generate filename
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"kenyan_news_dataset_{timestamp}.csv"
    
    # Save
    df.to_csv(filename, index=False, encoding='utf-8')
    logger.info(f"\n✅ Dataset saved: {filename}")
    
    # Print statistics
    print(f"\n{'='*70}")
    print(f"DATASET STATISTICS")
    print(f"{'='*70}")
    print(f"Total articles: {len(df)}")
    print(f"Unique sources: {df['source_name'].nunique()}")
    print(f"Total words: {df['word_count'].sum():,}")
    print(f"Avg words/article: {df['word_count'].mean():.0f}")
    print(f"\nCategory distribution:")
    print(df['category'].value_counts().to_string())
    print(f"\nSource distribution:")
    print(df['source_name'].value_counts().head(10).to_string())
    print(f"{'='*70}\n")
    
    return filename

# ---------------- MAIN EXECUTION ---------------- #

def main():
    """Main execution function."""
    
    print("\n" + "="*70)
    print("KENYAN NEWS MISINFORMATION DATASET COLLECTOR")
    print("="*70)
    
    # Initialize database
    db = ArticleDatabase("kenyan_news.db")
    
    # Show existing data
    stats = db.get_stats(days=7)
    if stats and stats[0] > 0:
        print(f"\nExisting data (last 7 days):")
        print(f"  Articles: {stats[0]}")
        print(f"  Sources: {stats[1]}")
        print(f"  Total words: {stats[2]:,}")
    
    print("\nStarting new collection...\n")
    
    filename = None
    
    try:
        # Collect new articles
        articles, collection_stats = collect_articles(db)
        
        # Always export a dataset, even if no new articles were collected
        if articles:
            # Save newly collected articles
            filename = save_dataset(articles)
        else:
            logger.info("\nNo new articles collected this run.")
            logger.info("Exporting existing articles from database...")
            # Export from database
            filename = export_database_to_csv(db, days=7)
        
        if filename:
            logger.info(f"\n✅ Dataset file created: {filename}")
            
            # Show database stats
            print("\nCumulative database statistics:")
            source_dist = db.get_source_distribution()
            for source, count, avg_words in source_dist[:10]:
                print(f"  {source}: {count} articles (avg {avg_words:.0f} words)")
        else:
            logger.error("\n❌ Failed to create dataset file")
    
    except KeyboardInterrupt:
        logger.info("\n⚠️  Collection interrupted by user")
        # Still try to export what we have
        logger.info("Attempting to export existing articles...")
        filename = export_database_to_csv(db, days=7)
    except Exception as e:
        logger.error(f"\n❌ Collection failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()
        logger.info("\nDatabase closed")

if __name__ == "__main__":
    main()