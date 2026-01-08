import feedparser
import pandas as pd
import requests
from bs4 import BeautifulSoup
import hashlib
import uuid
import time
from datetime import datetime, timezone
import logging
from urllib.parse import urlparse
import concurrent.futures
from collections import defaultdict

# ---------------- CONFIG ---------------- #

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
}

# Categorized RSS feeds - Organized by topic
RSS_FEEDS = {
    # Google News (aggregator)
    "GoogleNews_Kenya": "https://news.google.com/rss/search?q=Kenya+politics+government&hl=en-KE&gl=KE&ceid=KE:en",

    # kenyans.co.ke
    "KenyansCoKe": "https://www.kenyans.co.ke/feeds/news?_wrapper_format=html",

    # Taifa Leo
    "TaifaLeo": "https://taifaleo.nation.co.ke/feed/",
    
    # Nation Africa
    "Nation_Kenya": "https://nation.africa/kenya/rss",

    # Daily Nation - Categorized feeds
    "DailyNation_Headlines": "https://nation.africa/kenya/news/headlines/rss.xml",
    "DailyNation_Politics": "https://nation.africa/kenya/news/politics/rss.xml",
    "DailyNation_Business": "https://nation.africa/kenya/news/business/rss.xml",
    "DailyNation_Sports": "https://nation.africa/kenya/sports/rss.xml",
    "DailyNation_Entertainment": "https://nation.africa/kenya/lifestyle/rss.xml",
    "DailyNation_Opinion": "https://nation.africa/kenya/opinion/rss.xml",

    
    
    # Citizen Digital
    "Citizen_Digital": "https://www.citizen.digital/rss",
    
    # The Star
    "TheStar_Kenya": "https://www.the-star.co.ke/rss",
    
    # Standard Media - Categorized feeds
    "Standard_Headlines": "https://www.standardmedia.co.ke/rss/headlines.php",
    "Standard_Kenya": "https://www.standardmedia.co.ke/rss/kenya.php",
    "Standard_World": "https://www.standardmedia.co.ke/rss/world.php",
    "Standard_Politics": "https://www.standardmedia.co.ke/rss/politics.php",
    "Standard_Opinion": "https://www.standardmedia.co.ke/rss/opinion.php",
    "Standard_Sports": "https://www.standardmedia.co.ke/rss/sports.php",
    "Standard_Business": "https://www.standardmedia.co.ke/rss/business.php",
    "Standard_Columnists": "https://www.standardmedia.co.ke/rss/columnists.php",
    "Standard_Agriculture": "https://www.standardmedia.co.ke/rss/agriculture.php",
    "Standard_Entertainment": "https://www.standardmedia.co.ke/rss/entertainment.php",
    "Standard_EveWoman": "https://www.standardmedia.co.ke/rss/evewoman.php"
}

MIN_TEXT_LENGTH = 400
SLEEP_TIME = 1.5  # Increased slightly for ethical crawling
MAX_WORKERS = 3  # Parallel processing for faster collection

# ---------------- LOGGING ---------------- #

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('news_collection.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ---------------- HELPERS ---------------- #

def create_session():
    """Create HTTP session with retry logic."""
    session = requests.Session()
    retry_strategy = requests.packages.urllib3.util.retry.Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504]
    )
    adapter = requests.adapters.HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(HEADERS)
    return session

def resolve_google_redirect(url, session):
    """Resolve Google News redirect URLs to real publisher URLs."""
    try:
        r = session.get(url, timeout=10, allow_redirects=True)
        return r.url
    except Exception as e:
        logger.warning(f"Failed to resolve redirect {url}: {e}")
        return None

def extract_article_text(url, session):
    """Extract main article text using multiple strategies."""
    if not url or "video" in url.lower():
        return None
    
    try:
        r = session.get(url, timeout=15)
        if r.status_code != 200:
            return None
            
        soup = BeautifulSoup(r.text, "html.parser")
        
        # Strategy 1: Look for article tags
        article_tags = soup.find_all(["article", "main", "div"], 
                                     attrs={"role": "article", "class": ["article", "story", "post-content"]})
        
        # Strategy 2: Common content containers
        content_selectors = [
            ".story-body",
            ".article-body",
            ".post-content",
            ".content-area",
            ".entry-content",
            "#content",
            ".main-content"
        ]
        
        for selector in content_selectors:
            article_tags.extend(soup.select(selector))
        
        # Find the best candidate
        best_text = ""
        for tag in article_tags:
            # Remove unwanted elements
            for unwanted in tag(["script", "style", "nav", "footer", "aside", "header", "iframe"]):
                unwanted.decompose()
            
            text = tag.get_text(separator=" ", strip=True)
            if len(text) > len(best_text):
                best_text = text
        
        # Fallback: get all paragraphs with length heuristic
        if len(best_text) < MIN_TEXT_LENGTH:
            all_paragraphs = soup.find_all("p")
            long_paragraphs = [p for p in all_paragraphs if len(p.get_text(strip=True)) > 80]
            if len(long_paragraphs) >= 3:
                best_text = " ".join(p.get_text(strip=True) for p in long_paragraphs)
        
        # Final cleanup
        best_text = " ".join(best_text.split())
        
        return best_text if len(best_text) >= MIN_TEXT_LENGTH else None
        
    except Exception as e:
        logger.warning(f"Extraction failed for {url}: {e}")
        return None

def hash_text(text):
    """SHA-256 hash for deduplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def get_topic_from_source(source_name):
    """Extract topic/category from source name."""
    if "Standard_" in source_name:
        return source_name.replace("Standard_", "").lower()
    elif "GoogleNews" in source_name:
        return "aggregated"
    elif "Nation" in source_name:
        return "nation"
    elif "Citizen" in source_name:
        return "citizen"
    elif "Star" in source_name:
        return "star"
    return "general"

# ---------------- COLLECTION FUNCTIONS ---------------- #

def process_feed_entry(entry, source_name, session):
    """Process a single RSS entry."""
    try:
        link = entry.link
        
        # Handle Google News redirects
        if "GoogleNews" in source_name:
            link = resolve_google_redirect(link, session)
            if not link:
                return None
        
        # Skip video content
        if any(video in link.lower() for video in ["video", "youtube", "vimeo"]):
            return None
        
        # Extract article text
        content = extract_article_text(link, session)
        if not content:
            return None
        
        # Create record
        record = {
            "article_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc),
            "source_name": source_name,
            "topic": get_topic_from_source(source_name),
            "headline": entry.title[:500],  # Limit length
            "content_body": content,
            "content_hash": hash_text(content),
            "url": link,
            "publish_date": entry.get("published", ""),
            "author": entry.get("author", ""),
            "word_count": len(content.split()),
            "char_count": len(content),
            "language_tag": "en",
            "initial_label": 0,
            # Metadata for analysis
            "is_opinion": 1 if any(x in source_name.lower() for x in ["opinion", "columnist"]) else 0,
            "is_politics": 1 if "politics" in source_name.lower() else 0,
            "is_business": 1 if "business" in source_name.lower() else 0
        }
        
        logger.info(f"Collected: {entry.title[:80]}... ({record['word_count']} words)")
        time.sleep(SLEEP_TIME)
        
        return record
        
    except Exception as e:
        logger.error(f"Error processing entry: {e}")
        return None

def collect_from_feed_parallel(source_name, feed_url):
    """Collect articles from a feed using parallel processing."""
    logger.info(f"Starting collection from {source_name}")
    
    session = create_session()
    
    try:
        feed = feedparser.parse(feed_url)
        entries = feed.entries[:50]  # Limit to 50 entries per feed to manage size
        
        logger.info(f"Found {len(entries)} entries in {source_name}")
        
        records = []
        
        # Process entries in parallel (with limits)
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = []
            for entry in entries:
                future = executor.submit(process_feed_entry, entry, source_name, session)
                futures.append(future)
            
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                if result:
                    records.append(result)
        
        logger.info(f"Successfully collected {len(records)} articles from {source_name}")
        return records
        
    except Exception as e:
        logger.error(f"Failed to process feed {source_name}: {e}")
        return []

# ---------------- DATASET BUILDER ---------------- #

def build_categorized_dataset():
    """Build dataset from categorized RSS feeds."""
    logger.info("Starting comprehensive news collection")
    
    all_records = []
    stats = defaultdict(int)
    
    # Process feeds sequentially to manage load
    for source_name, rss_url in RSS_FEEDS.items():
        try:
            logger.info(f"Processing {source_name}...")
            records = collect_from_feed_parallel(source_name, rss_url)
            all_records.extend(records)
            stats[source_name] = len(records)
            
            # Brief pause between different sources
            time.sleep(2)
            
        except Exception as e:
            logger.error(f"⚠️ Failed {source_name}: {e}")
            stats[f"{source_name}_failed"] = 1
    
    # Check if we collected any data
    if not all_records:
        logger.error("❌ No data collected. Check network or RSS feeds.")
        return None
    
    # Create DataFrame
    df = pd.DataFrame(all_records)
    
    # Log initial stats
    logger.info(f"\n📊 INITIAL COLLECTION STATS:")
    logger.info(f"Total articles collected: {len(df)}")
    logger.info(f"Sources: {df['source_name'].nunique()}")
    logger.info(f"Topics: {df['topic'].nunique()}")
    
    # Deduplicate by content hash
    before = len(df)
    df.drop_duplicates(subset="content_hash", keep="first", inplace=True)
    after = len(df)
    logger.info(f"Deduplicated: {before} → {after} articles ({before-after} duplicates removed)")
    
    # Quality filtering
    initial_count = len(df)
    
    # Remove extremely short/long articles
    df = df[(df['word_count'] >= 200) & (df['word_count'] <= 5000)]
    
    # Remove articles with low text quality
    def text_quality_score(text):
        if not isinstance(text, str):
            return 0
        # Ratio of alphabetic characters
        alpha_ratio = sum(c.isalpha() for c in text) / len(text) if len(text) > 0 else 0
        # Average word length
        words = text.split()
        avg_word_len = sum(len(w) for w in words) / len(words) if words else 0
        return alpha_ratio * 0.7 + (1 if avg_word_len > 3 else 0.5) * 0.3
    
    df['text_quality'] = df['content_body'].apply(text_quality_score)
    df = df[df['text_quality'] > 0.6]
    
    filtered_count = initial_count - len(df)
    logger.info(f"Quality filtered: {filtered_count} articles removed")
    
    # Final cleanup and organization
    df.drop(columns=["content_hash"], inplace=True)
    df.sort_values(["timestamp", "source_name"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    # Save dataset
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    output_file = f"kenyan_news_categorized_{timestamp}.csv"
    df.to_csv(output_file, index=False, encoding="utf-8")
    
    # Save metadata/stats
    stats_file = f"collection_stats_{timestamp}.json"
    pd.Series(stats).to_json(stats_file)
    
    # Final report
    logger.info(f"\n✅ SUCCESS: Dataset saved to '{output_file}'")
    logger.info(f"Final dataset size: {len(df)} articles")
    logger.info(f"Sources distribution:")
    for source, count in df['source_name'].value_counts().items():
        logger.info(f"  {source}: {count}")
    
    logger.info(f"\nTopics distribution:")
    for topic, count in df['topic'].value_counts().items():
        logger.info(f"  {topic}: {count}")
    
    logger.info(f"\nWord count stats:")
    logger.info(f"  Min: {df['word_count'].min()}")
    logger.info(f"  Max: {df['word_count'].max()}")
    logger.info(f"  Avg: {df['word_count'].mean():.1f}")
    
    return df

# ---------------- MAIN ---------------- #

if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("KENYAN NEWS DATASET COLLECTOR - Categorized Version")
    logger.info("=" * 60)
    
    try:
        df = build_categorized_dataset()
        
        if df is not None:
            # Quick validation
            logger.info("\n📋 SAMPLE ARTICLES:")
            for idx, row in df.head(3).iterrows():
                logger.info(f"\n{idx+1}. {row['headline'][:80]}...")
                logger.info(f"   Source: {row['source_name']}, Topic: {row['topic']}")
                logger.info(f"   Words: {row['word_count']}, Opinion: {row['is_opinion']}")
        
        logger.info("\n🎉 Collection complete!")
        
    except KeyboardInterrupt:
        logger.info("\n⚠️ Collection interrupted by user")
    except Exception as e:
        logger.error(f"\n❌ Fatal error: {e}")
        import traceback
        logger.error(traceback.format_exc())