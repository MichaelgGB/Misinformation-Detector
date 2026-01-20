"""
Kenyan News Data Collection - Production Ready
Maintains single master CSV with continuous updates
Includes credible and questionable sources for balanced dataset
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
import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Fix Windows encoding
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Initialize logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/collection.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==================== CONFIGURATION ====================

MASTER_CSV = "kenyan_news_master.csv"

RSS_FEEDS = {
    # HIGH CREDIBILITY SOURCES
    "Standard_Headlines": "https://www.standardmedia.co.ke/rss/headlines.php",
    "Standard_Politics": "https://www.standardmedia.co.ke/rss/politics.php",
    "Standard_Kenya": "https://www.standardmedia.co.ke/rss/kenya.php",
    "Standard_Business": "https://www.standardmedia.co.ke/rss/business.php",
    "CapitalFM_News": "https://www.capitalfm.co.ke/news/feed/",
    "TheStar_Kenya": "https://www.the-star.co.ke/rss",
    "BusinessDaily": "https://www.businessdailyafrica.com/bd/feed",
    "TaifaLeo": "https://taifaleo.nation.co.ke/feed/",
    
    # DIGITAL NATIVES (Mixed Quality)
    "Tuko_Politics": "https://www.tuko.co.ke/rss/politics.rss",
    "Tuko_News": "https://www.tuko.co.ke/rss/kenya.rss",
    "Kenyans_News": "https://www.kenyans.co.ke/feeds/news",
    "PulseLive": "https://www.pulselive.co.ke/rss",
    
    # QUESTIONABLE/TABLOID SOURCES
    "Ghafla": "https://www.ghafla.com/ke/feed/",
    "NairobiWire": "https://nairobiwire.com/feed/",
    "KahawaTungu": "https://www.kahawatungu.com/feed/",
    
    # OFFICIAL SOURCES
    "KNA": "https://kenyanews.go.ke/feed",
    
    # SPECIALIZED
    "Techweez": "https://techweez.com/feed/",
}

MIN_TEXT_LENGTH = 300
MAX_TEXT_LENGTH = 10000
SLEEP_TIME = 1.5
MAX_ENTRIES_PER_FEED = 1000
REQUEST_TIMEOUT = 15
MAX_RETRIES = 3

# ==================== DATABASE ====================

class ArticleDatabase:
    """SQLite database for deduplication and tracking."""
    
    def __init__(self, db_path="news_articles.db"):
        try:
            self.conn = sqlite3.connect(db_path)
            self.create_tables()
            logger.info(f"Database initialized: {db_path}")
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            raise
    
    def create_tables(self):
        """Create database tables with proper schema."""
        cursor = self.conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS articles (
                content_hash TEXT PRIMARY KEY,
                source_name TEXT NOT NULL,
                headline TEXT NOT NULL,
                url TEXT UNIQUE NOT NULL,
                publish_date TEXT,
                collected_date TEXT NOT NULL,
                word_count INTEGER,
                category TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS collection_runs (
                run_id TEXT PRIMARY KEY,
                start_time TEXT NOT NULL,
                end_time TEXT,
                articles_collected INTEGER DEFAULT 0,
                sources_processed INTEGER DEFAULT 0,
                status TEXT DEFAULT 'running'
            )
        ''')
        
        # Create indices
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_source ON articles(source_name)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_date ON articles(collected_date)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_url ON articles(url)')
        
        self.conn.commit()
    
    def article_exists(self, content_hash=None, url=None):
        """Check if article exists by hash or URL."""
        cursor = self.conn.cursor()
        try:
            if content_hash:
                cursor.execute("SELECT 1 FROM articles WHERE content_hash = ?", (content_hash,))
            elif url:
                cursor.execute("SELECT 1 FROM articles WHERE url = ?", (url,))
            else:
                return False
            return cursor.fetchone() is not None
        except Exception as e:
            logger.debug(f"Error checking article existence: {e}")
            return False
    
    def add_article(self, article_data):
        """Add article to database."""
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
        except Exception as e:
            logger.error(f"Error adding article: {e}")
            return False
    
    def get_stats(self, days=7):
        """Get collection statistics."""
        cursor = self.conn.cursor()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        
        try:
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
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return (0, 0, 0, 0)
    
    def get_all_articles(self, days=365):
        """Get all articles from database."""
        cursor = self.conn.cursor()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        
        try:
            cursor.execute('''
                SELECT 
                    content_hash, source_name, headline, url,
                    publish_date, collected_date, word_count, category
                FROM articles 
                WHERE collected_date > ?
                ORDER BY collected_date DESC
            ''', (cutoff,))
            
            columns = ['content_hash', 'source_name', 'headline', 'url', 
                      'publish_date', 'collected_date', 'word_count', 'category']
            rows = cursor.fetchall()
            
            return [dict(zip(columns, row)) for row in rows]
        except Exception as e:
            logger.error(f"Error getting articles: {e}")
            return []
    
    def close(self):
        """Close database connection."""
        try:
            self.conn.close()
        except:
            pass

# ==================== HTTP SESSION ====================

def create_session():
    """Create HTTP session with retry logic."""
    session = requests.Session()
    
    retry_strategy = requests.packages.urllib3.util.retry.Retry(
        total=MAX_RETRIES,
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
        "Connection": "keep-alive"
    })
    
    return session

# ==================== TEXT PROCESSING ====================

def clean_text(text):
    """Clean and normalize text."""
    if not text or not isinstance(text, str):
        return ""
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove boilerplate
    patterns = [
        r'READ ALSO:.*?(?=\n|$)',
        r'Click here.*?(?=\n|$)',
        r'Subscribe.*?(?=\n|$)',
        r'Follow us.*?(?=\n|$)',
    ]
    
    for pattern in patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    
    return text.strip()

def extract_article_text(url, session):
    """Extract article text with fallback strategies."""
    if not url:
        return None
    
    try:
        # Try newspaper3k if available
        try:
            from newspaper import Article
            article = Article(url)
            article.download()
            article.parse()
            if len(article.text) >= MIN_TEXT_LENGTH:
                return clean_text(article.text)
        except:
            pass
        
        # Fallback to BeautifulSoup
        response = session.get(url, timeout=REQUEST_TIMEOUT)
        if response.status_code != 200:
            return None
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove unwanted elements
        for tag in ['script', 'style', 'nav', 'footer', 'header', 'aside']:
            for element in soup.find_all(tag):
                element.decompose()
        
        # Try content selectors
        content = None
        selectors = ['article', '.article-content', '.story-content', 
                    '.post-content', '.entry-content', 'main']
        
        for selector in selectors:
            elements = soup.select(selector)
            for element in elements:
                text = element.get_text(separator=' ', strip=True)
                if len(text) > len(content or ''):
                    content = text
        
        # Fallback to paragraphs
        if not content or len(content) < MIN_TEXT_LENGTH:
            paragraphs = soup.find_all('p')
            texts = [p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 50]
            content = ' '.join(texts)
        
        if content:
            content = clean_text(content)
            if MIN_TEXT_LENGTH <= len(content) <= MAX_TEXT_LENGTH:
                return content
        
        return None
        
    except Exception as e:
        logger.debug(f"Extraction failed for {url}: {str(e)[:100]}")
        return None

def extract_category(source_name, url):
    """Extract article category."""
    categories = {
        'politics': ['politics', 'government', 'election'],
        'business': ['business', 'economy', 'finance'],
        'sports': ['sports', 'football'],
        'entertainment': ['entertainment', 'celebrity', 'gossip'],
        'technology': ['tech', 'technology'],
    }
    
    source_lower = source_name.lower()
    url_lower = url.lower() if url else ''
    
    for category, keywords in categories.items():
        if any(kw in source_lower or kw in url_lower for kw in keywords):
            return category
    
    return 'general'

# ==================== COLLECTION ====================

def collect_articles(db, run_id=None):
    """Main collection function."""
    
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    start_time = datetime.now(timezone.utc)
    session = create_session()
    
    all_articles = []
    stats = defaultdict(int)
    
    logger.info(f"\n{'='*70}")
    logger.info(f"Collection Run: {run_id}")
    logger.info(f"Sources: {len(RSS_FEEDS)}")
    logger.info(f"{'='*70}\n")
    
    for source_name, feed_url in RSS_FEEDS.items():
        source_start = time.time()
        logger.info(f"\n Processing: {source_name}")
        
        try:
            feed = feedparser.parse(feed_url)
            
            if not feed.entries:
                logger.warning(f"   No entries found")
                stats['failed_sources'] += 1
                continue
            
            logger.info(f"   Found {len(feed.entries)} entries")
            stats['total_entries'] += len(feed.entries)
            
            collected = 0
            skipped = 0
            
            for idx, entry in enumerate(feed.entries[:MAX_ENTRIES_PER_FEED], 1):
                try:
                    title = entry.get('title', 'No title')
                    url = entry.get('link', '')
                    
                    if not url or db.article_exists(url=url):
                        skipped += 1
                        continue
                    
                    content = extract_article_text(url, session)
                    if not content:
                        skipped += 1
                        continue
                    
                    content_hash = hashlib.sha256(
                        (content + title).encode('utf-8')
                    ).hexdigest()
                    
                    if db.article_exists(content_hash=content_hash):
                        skipped += 1
                        continue
                    
                    article = {
                        'article_id': str(uuid.uuid4()),
                        'run_id': run_id,
                        'timestamp': datetime.now(timezone.utc).isoformat(),
                        'source_name': source_name,
                        'headline': title[:500],
                        'content_body': content,
                        'content_hash': content_hash,
                        'url': url,
                        'publish_date': entry.get('published', ''),
                        'author': entry.get('author', '')[:200],
                        'word_count': len(content.split()),
                        'char_count': len(content),
                        'category': extract_category(source_name, url),
                        'language_tag': 'en'
                    }
                    
                    if db.add_article(article):
                        all_articles.append(article)
                        collected += 1
                        stats['total_collected'] += 1
                        
                        if collected % 5 == 0:
                            logger.info(f"   Progress: {collected}/{idx}")
                    
                    time.sleep(SLEEP_TIME)
                    
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    logger.debug(f"Entry error: {str(e)[:50]}")
                    continue
            
            elapsed = time.time() - source_start
            logger.info(f"   Collected: {collected} | Skipped: {skipped} | Time: {elapsed:.1f}s")
            
            if collected > 0:
                stats['successful_sources'] += 1
            
            time.sleep(2)
            
        except KeyboardInterrupt:
            logger.info("\nCollection interrupted")
            break
        except Exception as e:
            logger.error(f"   Source error: {str(e)[:100]}")
            stats['failed_sources'] += 1
    
    session.close()
    
    duration = (datetime.now(timezone.utc) - start_time).total_seconds()
    
    logger.info(f"\n{'='*70}")
    logger.info(f"COLLECTION COMPLETE")
    logger.info(f"Duration: {duration/60:.1f} min")
    logger.info(f"New articles: {stats['total_collected']}")
    logger.info(f"Successful sources: {stats['successful_sources']}/{len(RSS_FEEDS)}")
    logger.info(f"{'='*70}\n")
    
    return all_articles, stats

# ==================== EXPORT ====================

def export_complete_dataset(db):
    """Always export complete dataset from database, regardless of new articles."""
    
    logger.info(f"\n{'='*70}")
    logger.info(f"EXPORTING COMPLETE DATASET")
    logger.info(f"{'='*70}\n")
    
    # Get ALL articles from database
    logger.info("Retrieving all articles from database...")
    articles = db.get_all_articles(days=365)  # Get everything from last year
    
    if not articles:
        logger.error("No articles in database!")
        return None
    
    logger.info(f"Found {len(articles)} articles in database")
    
    # Ensure all required fields exist
    for article in articles:
        # Add missing fields with defaults
        article.setdefault('article_id', str(uuid.uuid4()))
        article.setdefault('run_id', datetime.now().strftime("%Y%m%d_%H%M%S"))
        article.setdefault('timestamp', article.get('collected_date', datetime.now(timezone.utc).isoformat()))
        article.setdefault('author', '')
        article.setdefault('content_body', '')  # Will need to be fetched if missing
        article.setdefault('char_count', article.get('word_count', 0) * 5)
        article.setdefault('language_tag', 'en')
    
    # Convert to DataFrame
    df = pd.DataFrame(articles)
    
    # Quality filtering
    logger.info("Applying quality filters...")
    initial_count = len(df)
    
    df = df[
        (df['word_count'] >= 200) & 
        (df['word_count'] <= 5000)
    ]
    
    logger.info(f"   Retained {len(df)}/{initial_count} articles after filtering")
    
    # Deduplicate (just in case)
    df = df.drop_duplicates(subset='content_hash', keep='first')
    
    # Add derived features
    logger.info("Adding derived features...")
    df['has_author'] = df['author'].apply(lambda x: 1 if x and len(x) > 0 else 0)
    df['title_length'] = df['headline'].str.len()
    df['avg_word_length'] = df.apply(
        lambda row: sum(len(word) for word in str(row['content_body']).split()) / max(len(str(row['content_body']).split()), 1) 
        if isinstance(row.get('content_body'), str) and row.get('content_body') else 0,
        axis=1
    )
    
    # Sort by collection date (most recent first)
    if 'timestamp' in df.columns:
        df = df.sort_values('timestamp', ascending=False)
    elif 'collected_date' in df.columns:
        df = df.sort_values('collected_date', ascending=False)
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"kenyan_news_dataset_{timestamp}.csv"
    
    # Save
    df.to_csv(filename, index=False, encoding='utf-8')
    
    # Also update master CSV for continuity
    df.to_csv(MASTER_CSV, index=False, encoding='utf-8')
    
    logger.info(f"\n{'='*70}")
    logger.info(f"DATASET EXPORT COMPLETE")
    logger.info(f"{'='*70}")
    logger.info(f"Timestamped file: {filename}")
    logger.info(f"Master file: {MASTER_CSV}")
    logger.info(f"Total articles: {len(df)}")
    logger.info(f"{'='*70}\n")
    
    # Print detailed statistics
    print(f"\n{'='*70}")
    print(f"COMPLETE DATASET STATISTICS")
    print(f"{'='*70}")
    print(f"Total articles: {len(df)}")
    print(f"Unique sources: {df['source_name'].nunique()}")
    print(f"Total words: {df['word_count'].sum():,}")
    print(f"Avg words/article: {df['word_count'].mean():.0f}")
    
    if 'category' in df.columns:
        print(f"\nCategory distribution:")
        print(df['category'].value_counts().to_string())
    
    print(f"\nSource distribution:")
    print(df['source_name'].value_counts().to_string())
    
    # Show collection timeline
    if 'timestamp' in df.columns:
        try:
            df['collection_date'] = pd.to_datetime(df['timestamp']).dt.date
            recent_days = df['collection_date'].value_counts().sort_index().tail(7)
            if not recent_days.empty:
                print(f"\nCollection activity (last 7 days):")
                for date, count in recent_days.items():
                    print(f"   {date}: {count} articles")
        except:
            pass
    
    print(f"{'='*70}\n")
    
    return filename

# ==================== MAIN ====================

def main():
    """Main execution."""
    
    # Create logs directory
    os.makedirs('logs', exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"KENYAN NEWS COLLECTOR")
    print(f"Complete Dataset Export: Every run exports ALL articles")
    print(f"{'='*70}")
    
    db = None
    filename = None
    new_articles_count = 0
    
    try:
        db = ArticleDatabase()
        
        # Show existing database stats
        stats = db.get_stats(days=365)
        if stats and stats[0] > 0:
            print(f"\nDatabase stats:")
            print(f"  Total articles in DB: {stats[0]}")
            print(f"  Unique sources: {stats[1]}")
            print(f"  Total words: {stats[2]:,}")
        
        print(f"\n{'='*70}")
        print(f"Phase 1: Collecting New Articles")
        print(f"{'='*70}\n")
        
        # Collect new articles
        articles, collection_stats = collect_articles(db)
        new_articles_count = len(articles)
        
        if new_articles_count > 0:
            logger.info(f"\n[SUCCESS] Collected {new_articles_count} NEW articles in this run")
        else:
            logger.info(f"\n[WARNING] No new articles collected (all already in database)")
        
        print(f"\n{'='*70}")
        print(f"Phase 2: Exporting Complete Dataset")
        print(f"{'='*70}\n")
        
        # ALWAYS export complete dataset from database
        filename = export_complete_dataset(db)
        
        if filename:
            print(f"\n{'='*70}")
            print(f"SUCCESS!")
            print(f"{'='*70}")
            print(f"[FILE] Dataset file: {filename}")
            print(f"[FILE] Master CSV: {MASTER_CSV}")
            print(f"")
            print(f"[STATS] This run:")
            print(f"   New articles collected: {new_articles_count}")
            print(f"")
            print(f"[STATS] Complete dataset:")
            complete_df = pd.read_csv(filename)
            print(f"   Total articles in export: {len(complete_df)}")
            print(f"   Ready for training!")
            print(f"")
            print(f"Next steps:")
            print(f"  python run_pipeline.py")
            print(f"  (This will train on ALL {len(complete_df)} articles)")
            print(f"{'='*70}\n")
        else:
            logger.error("\n[ERROR] Failed to export dataset")
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        if db:
            logger.info("Exporting data collected so far...")
            filename = export_complete_dataset(db)
    except Exception as e:
        logger.error(f"Collection failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if db:
            db.close()
            logger.info("Database closed")

if __name__ == "__main__":
    main()