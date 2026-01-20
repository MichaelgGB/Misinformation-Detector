"""
🛡️ Misinformation Detection Dashboard
Ultra-Modern UI with Dark/Light Mode
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from pathlib import Path
import pickle
from datetime import datetime
import re
import string

# Text preprocessing (same as training)
try:
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    NLTK_AVAILABLE = True
except:
    NLTK_AVAILABLE = False

def preprocess_text(text):
    """Preprocess text to match training data format (Colab notebook)."""
    if not isinstance(text, str) or not text.strip():
        return ""
    
    # Basic cleaning - same as Colab
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)  # Remove URLs
    text = re.sub(r'\S+@\S+', '', text)  # Remove emails
    text = re.sub(r'\s+', ' ', text).strip()  # Normalize whitespace
    
    if NLTK_AVAILABLE:
        try:
            lemmatizer = WordNetLemmatizer()
            stop_words = set(stopwords.words('english'))
            
            tokens = word_tokenize(text)
            # Match Colab: lemmatize, remove stopwords, keep words > 2 chars
            tokens = [lemmatizer.lemmatize(w) for w in tokens 
                      if w not in stop_words and len(w) > 2]
            
            return ' '.join(tokens)
        except:
            pass
    
    # Fallback: simple cleaning without NLTK
    tokens = text.split()
    tokens = [w for w in tokens if len(w) > 2]
    return ' '.join(tokens)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="MisInfo Detector | AI-Powered",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ═══════════════════════════════════════════════════════════════════════════════
# THEME STATE
# ═══════════════════════════════════════════════════════════════════════════════
if 'theme' not in st.session_state:
    st.session_state.theme = 'dark'

def toggle_theme():
    st.session_state.theme = 'light' if st.session_state.theme == 'dark' else 'dark'

is_dark = st.session_state.theme == 'dark'

# ═══════════════════════════════════════════════════════════════════════════════
# DYNAMIC CSS BASED ON THEME
# ═══════════════════════════════════════════════════════════════════════════════
if is_dark:
    theme_css = """
    :root {
        --bg-primary: #0a0a0f;
        --bg-secondary: #0d0d1a;
        --bg-card: rgba(15, 15, 25, 0.9);
        --text-primary: #ffffff;
        --text-secondary: rgba(255, 255, 255, 0.7);
        --text-muted: rgba(255, 255, 255, 0.5);
        --border-color: rgba(0, 245, 255, 0.2);
        --neon-blue: #00f5ff;
        --neon-purple: #bf00ff;
        --neon-green: #00ff88;
        --neon-red: #ff3366;
        --grid-color: rgba(0, 245, 255, 0.03);
        --glow-color: rgba(0, 245, 255, 0.1);
    }
    
    .stApp {
        background: linear-gradient(180deg, #0a0a0f 0%, #0d0d1a 50%, #0a0f0a 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(10, 10, 15, 0.98) 0%, rgba(13, 13, 26, 0.98) 100%);
        border-right: 1px solid rgba(0, 245, 255, 0.2);
    }
    """
else:
    theme_css = """
    :root {
        --bg-primary: #f8fafc;
        --bg-secondary: #f1f5f9;
        --bg-card: rgba(255, 255, 255, 0.95);
        --text-primary: #1e293b;
        --text-secondary: #475569;
        --text-muted: #94a3b8;
        --border-color: rgba(59, 130, 246, 0.3);
        --neon-blue: #3b82f6;
        --neon-purple: #8b5cf6;
        --neon-green: #10b981;
        --neon-red: #ef4444;
        --grid-color: rgba(59, 130, 246, 0.05);
        --glow-color: rgba(59, 130, 246, 0.1);
    }
    
    .stApp {
        background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 50%, #e2e8f0 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(248, 250, 252, 0.98) 0%, rgba(241, 245, 249, 0.98) 100%);
        border-right: 1px solid rgba(59, 130, 246, 0.2);
    }
    
    .hero-title {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 50%, #a855f7 100%) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }
    
    .metric-value {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }
    """

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;800;900&family=Rajdhani:wght@300;400;500;600;700&family=Space+Grotesk:wght@300;400;500;600;700&display=swap');
    
    {theme_css}
    
    /* Grid Background */
    .stApp::after {{
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background-image: 
            linear-gradient(var(--grid-color) 1px, transparent 1px),
            linear-gradient(90deg, var(--grid-color) 1px, transparent 1px);
        background-size: 50px 50px;
        pointer-events: none;
        z-index: 0;
    }}
    
    /* Sidebar top border */
    [data-testid="stSidebar"]::before {{
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(90deg, var(--neon-blue), var(--neon-purple), var(--neon-blue));
        animation: borderGlow 3s ease-in-out infinite;
    }}
    
    @keyframes borderGlow {{
        0%, 100% {{ opacity: 0.5; }}
        50% {{ opacity: 1; }}
    }}
    
    /* Hero Header */
    .hero-container {{
        text-align: center;
        padding: 2rem 0 3rem 0;
        position: relative;
    }}
    
    .hero-title {{
        font-family: 'Orbitron', monospace;
        font-size: 3.5rem;
        font-weight: 900;
        letter-spacing: 8px;
        text-transform: uppercase;
        background: linear-gradient(135deg, #00f5ff 0%, #bf00ff 50%, #ff00ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        animation: titlePulse 4s ease-in-out infinite;
    }}
    
    @keyframes titlePulse {{
        0%, 100% {{ filter: brightness(1); }}
        50% {{ filter: brightness(1.2); }}
    }}
    
    .hero-subtitle {{
        font-family: 'Rajdhani', sans-serif;
        color: var(--text-muted);
        font-size: 1.2rem;
        letter-spacing: 4px;
        text-transform: uppercase;
    }}
    
    .hero-line {{
        width: 200px;
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--neon-blue), var(--neon-purple), transparent);
        margin: 1.5rem auto;
        animation: lineGlow 2s ease-in-out infinite;
    }}
    
    @keyframes lineGlow {{
        0%, 100% {{ opacity: 0.5; transform: scaleX(1); }}
        50% {{ opacity: 1; transform: scaleX(1.1); }}
    }}
    
    /* Neon Card */
    .neon-card {{
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 20px;
        padding: 1.5rem;
        margin: 1rem 0;
        position: relative;
        overflow: hidden;
        backdrop-filter: blur(20px);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }}
    
    .neon-card::before {{
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, var(--neon-blue), transparent);
    }}
    
    .neon-card:hover {{
        transform: translateY(-5px);
        border-color: var(--neon-blue);
        box-shadow: 0 20px 40px var(--glow-color);
    }}
    
    /* Metric Cards */
    .metric-container {{
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 1.5rem;
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 20px;
        position: relative;
        overflow: hidden;
        transition: all 0.3s ease;
    }}
    
    .metric-container:hover {{
        transform: scale(1.02);
        border-color: var(--neon-blue);
        box-shadow: 0 0 30px var(--glow-color);
    }}
    
    .metric-icon {{
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }}
    
    .metric-value {{
        font-family: 'Orbitron', monospace;
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, var(--neon-blue) 0%, var(--neon-purple) 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1;
    }}
    
    .metric-label {{
        font-family: 'Rajdhani', sans-serif;
        color: var(--text-muted);
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-top: 0.5rem;
    }}
    
    /* Section Headers */
    .section-header {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.4rem;
        font-weight: 600;
        color: var(--neon-blue);
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid var(--border-color);
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }}
    
    .section-header::before {{
        content: '';
        width: 4px;
        height: 24px;
        background: linear-gradient(180deg, var(--neon-blue), var(--neon-purple));
        border-radius: 2px;
    }}
    
    /* Prediction Results */
    .result-real {{
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.15) 100%);
        border: 2px solid var(--neon-green);
        border-radius: 24px;
        padding: 2.5rem;
        text-align: center;
        position: relative;
        overflow: hidden;
        animation: resultGlowGreen 2s ease-in-out infinite;
    }}
    
    .result-fake {{
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(220, 38, 38, 0.15) 100%);
        border: 2px solid var(--neon-red);
        border-radius: 24px;
        padding: 2.5rem;
        text-align: center;
        position: relative;
        overflow: hidden;
        animation: resultGlowRed 2s ease-in-out infinite;
    }}
    
    @keyframes resultGlowGreen {{
        0%, 100% {{ box-shadow: 0 0 20px rgba(16, 185, 129, 0.3); }}
        50% {{ box-shadow: 0 0 40px rgba(16, 185, 129, 0.5); }}
    }}
    
    @keyframes resultGlowRed {{
        0%, 100% {{ box-shadow: 0 0 20px rgba(239, 68, 68, 0.3); }}
        50% {{ box-shadow: 0 0 40px rgba(239, 68, 68, 0.5); }}
    }}
    
    .result-icon {{
        font-size: 4rem;
        margin-bottom: 1rem;
    }}
    
    .result-title {{
        font-family: 'Orbitron', monospace;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: 4px;
        margin-bottom: 0.5rem;
    }}
    
    .result-real .result-title {{ color: var(--neon-green); }}
    .result-fake .result-title {{ color: var(--neon-red); }}
    
    .result-confidence {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.3rem;
        color: var(--text-secondary);
    }}
    
    /* Confidence Bar */
    .confidence-bar {{
        width: 100%;
        height: 8px;
        background: rgba(128, 128, 128, 0.2);
        border-radius: 4px;
        margin-top: 1rem;
        overflow: hidden;
    }}
    
    .confidence-fill {{
        height: 100%;
        border-radius: 4px;
        transition: width 1s ease;
    }}
    
    .confidence-fill-real {{
        background: linear-gradient(90deg, var(--neon-green), #00ffaa);
        box-shadow: 0 0 10px var(--neon-green);
    }}
    
    .confidence-fill-fake {{
        background: linear-gradient(90deg, var(--neon-red), #ff6666);
        box-shadow: 0 0 10px var(--neon-red);
    }}
    
    /* Theme Toggle */
    .theme-toggle {{
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.5rem;
        padding: 0.5rem 1rem;
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 30px;
        cursor: pointer;
        transition: all 0.3s ease;
        margin: 1rem auto;
    }}
    
    .theme-toggle:hover {{
        border-color: var(--neon-blue);
        box-shadow: 0 0 15px var(--glow-color);
    }}
    
    /* Buttons */
    .stButton > button {{
        font-family: 'Space Grotesk', sans-serif;
        background: linear-gradient(135deg, var(--neon-blue) 0%, var(--neon-purple) 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        letter-spacing: 1px;
        transition: all 0.3s ease;
        text-transform: uppercase;
    }}
    
    .stButton > button:hover {{
        box-shadow: 0 0 30px var(--glow-color);
        transform: translateY(-2px);
    }}
    
    /* Text Area */
    .stTextArea textarea {{
        font-family: 'Space Grotesk', sans-serif;
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 16px;
        color: var(--text-primary);
        font-size: 1rem;
        padding: 1rem;
    }}
    
    .stTextArea textarea:focus {{
        border-color: var(--neon-blue);
        box-shadow: 0 0 20px var(--glow-color);
    }}
    
    /* Select Box */
    .stSelectbox > div > div {{
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 12px;
    }}
    
    /* Status Badge */
    .status-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
    }}
    
    .status-online {{
        background: rgba(16, 185, 129, 0.2);
        border: 1px solid var(--neon-green);
        color: var(--neon-green);
    }}
    
    .status-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--neon-green);
        animation: statusPulse 1.5s ease-in-out infinite;
    }}
    
    @keyframes statusPulse {{
        0%, 100% {{ opacity: 1; transform: scale(1); }}
        50% {{ opacity: 0.5; transform: scale(0.8); }}
    }}
    
    /* Info Box */
    .info-box {{
        background: var(--bg-card);
        border-left: 3px solid var(--neon-blue);
        border-radius: 0 12px 12px 0;
        padding: 1rem 1.25rem;
        margin: 1rem 0;
    }}
    
    .info-box p {{
        font-family: 'Space Grotesk', sans-serif;
        color: var(--text-secondary);
        margin: 0;
        font-size: 0.95rem;
    }}
    
    /* Hide Streamlit Elements */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    .stDeployButton {{display: none;}}
    
    /* Scrollbar */
    ::-webkit-scrollbar {{
        width: 8px;
        height: 8px;
    }}
    
    ::-webkit-scrollbar-track {{
        background: var(--bg-secondary);
    }}
    
    ::-webkit-scrollbar-thumb {{
        background: linear-gradient(180deg, var(--neon-blue), var(--neon-purple));
        border-radius: 4px;
    }}
    
    /* Stats Grid */
    .stats-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(100px, 1fr));
        gap: 1rem;
        margin: 1rem 0;
    }}
    
    .stat-item {{
        text-align: center;
        padding: 1rem;
        background: var(--bg-card);
        border-radius: 12px;
        border: 1px solid var(--border-color);
    }}
    
    .stat-value {{
        font-family: 'Orbitron', monospace;
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--neon-blue);
    }}
    
    .stat-label {{
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.75rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.25rem;
    }}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_models():
    """Load trained models - exclude utility files like scaler and vectorizer"""
    models = {}
    models_dir = Path("models")
    # Files that are NOT models (they're utilities)
    exclude_files = {'scaler', 'tfidf_vectorizer', 'tfidf', 'vectorizer', 'calibrated'}
    
    if models_dir.exists():
        for model_file in models_dir.glob("*.pkl"):
            # Skip if filename contains any excluded term
            if any(excl in model_file.stem.lower() for excl in exclude_files):
                continue
            try:
                with open(model_file, 'rb') as f:
                    model = pickle.load(f)
                # Verify it's actually a model (has predict method)
                if hasattr(model, 'predict'):
                    models[model_file.stem] = model
            except:
                pass
    return models

@st.cache_data
def load_results():
    """Load training results - supports multiple file formats"""
    # Try multiple result file names
    result_files = [
        Path("models/baseline_results.json"),
        Path("models/results_summary.json"),
        Path("models/results.json")
    ]
    
    for results_file in result_files:
        if results_file.exists():
            with open(results_file) as f:
                data = json.load(f)
            
            # Handle results_summary.json format from Colab
            if 'baselines' in data or 'hybrid_model' in data:
                # Convert to dashboard expected format
                converted = {}
                
                # Add baseline models
                if 'baselines' in data:
                    for model_name, metrics in data['baselines'].items():
                        key = model_name.lower().replace(' ', '_')
                        converted[key] = {
                            'accuracy': metrics.get('accuracy', metrics.get('f1', 0)),
                            'precision': metrics.get('precision', metrics.get('f1', 0)),
                            'recall': metrics.get('recall', metrics.get('f1', 0)),
                            'f1': metrics.get('f1', 0),
                            'auc': metrics.get('auc', metrics.get('f1', 0))
                        }
                
                # Add hybrid model
                if 'hybrid_model' in data:
                    converted['hybrid_neural_network'] = {
                        'accuracy': data['hybrid_model'].get('accuracy', 0),
                        'precision': data['hybrid_model'].get('precision', data['hybrid_model'].get('f1', 0)),
                        'recall': data['hybrid_model'].get('recall', data['hybrid_model'].get('f1', 0)),
                        'f1': data['hybrid_model'].get('f1', 0),
                        'auc': data['hybrid_model'].get('auc', 0)
                    }
                
                return converted
            
            # Already in correct format
            return data
    
    return None

@st.cache_data
def load_feature_extractors():
    """Load feature extractors - prefer models folder (from training), fallback to features folder"""
    
    # First try to load from models folder (where trained models save their TF-IDF)
    tfidf_path = Path("models/tfidf_vectorizer.pkl")
    if tfidf_path.exists():
        try:
            with open(tfidf_path, 'rb') as f:
                tfidf = pickle.load(f)
            # Return in expected format
            return {'tfidf': tfidf, 'scaler': None}
        except:
            pass
    
    # Fallback to features_* directories
    features_dirs = list(Path(".").glob("features_*"))
    if features_dirs:
        # Sort by name (timestamp) descending, filter to those with pkl file
        valid_dirs = []
        for d in features_dirs:
            pkl_file = d / "classical_features.pkl"
            if pkl_file.exists():
                valid_dirs.append((d, pkl_file))
        
        if valid_dirs:
            # Sort by directory name (contains timestamp) descending
            valid_dirs.sort(key=lambda x: x[0].name, reverse=True)
            latest_pkl = valid_dirs[0][1]
            with open(latest_pkl, 'rb') as f:
                data = pickle.load(f)
                return data
    return None

@st.cache_data
def load_training_data():
    """Load training data"""
    if Path("training_data.csv").exists():
        return pd.read_csv("training_data.csv")
    return None

# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION & PREDICTION (FIXED)
# ═══════════════════════════════════════════════════════════════════════════════

def extract_features(text_raw, extractors, headline=""):
    """Extract features from text - FIXED to match EXACT training format.
    
    CRITICAL: Training used PREPROCESSED text for TF-IDF but RAW text for linguistic features!
    
    Training used these 9 linguistic features (in this order):
    1. word_count (from raw text)
    2. avg_word_length (from raw text)
    3. sentence_count (from raw text)
    4. avg_sentence_length (from raw text)
    5. punctuation_density (from raw text)
    6. question_marks (from raw text)
    7. exclamation_marks (from raw text)
    8. capital_ratio (from raw text)
    9. title_length (headline length)
    
    AND they were SCALED using the saved scaler!
    """
    if extractors is None:
        return None, "No feature extractors loaded"
    
    try:
        # Get TF-IDF vectorizer and scaler
        tfidf = extractors.get('tfidf')
        scaler = extractors.get('scaler')
        
        if tfidf is None:
            return None, "TF-IDF vectorizer not found in extractors"
        
        # PREPROCESS text for TF-IDF (same as training!)
        text_processed = preprocess_text(text_raw)
        
        # Extract TF-IDF features from PREPROCESSED text
        tfidf_features = tfidf.transform([text_processed])
        
        # Extract linguistic features from RAW text (this is what training did)
        words = text_raw.split()
        sentences = [s for s in text_raw.split('.') if s.strip()]
        
        word_count = len(words)
        avg_word_length = sum(len(w) for w in words) / max(word_count, 1)
        sentence_count = max(len(sentences), 1)
        avg_sentence_length = word_count / sentence_count
        
        # Punctuation density = punctuation chars / total chars (from RAW text)
        punct_count = sum(1 for c in text_raw if c in string.punctuation)
        punctuation_density = punct_count / max(len(text_raw), 1)
        
        question_marks = text_raw.count('?')
        exclamation_marks = text_raw.count('!')
        
        # Capital ratio = uppercase letters / total letters (from RAW text)
        letters = [c for c in text_raw if c.isalpha()]
        capital_ratio = sum(1 for c in letters if c.isupper()) / max(len(letters), 1)
        
        # Title/headline length
        title_length = len(headline) if headline else 0
        
        # Build linguistic features array in EXACT training order
        linguistic = np.array([[
            word_count,
            avg_word_length,
            sentence_count,
            avg_sentence_length,
            punctuation_density,
            question_marks,
            exclamation_marks,
            capital_ratio,
            title_length
        ]])
        
        # SCALE the linguistic features using the saved scaler
        if scaler is not None:
            linguistic_scaled = scaler.transform(linguistic)
        else:
            linguistic_scaled = linguistic
        
        # Return ONLY TF-IDF features for baseline models
        # The baseline models (LR, SVM, RF) were trained on TF-IDF only (5000 features)
        # Only the Hybrid Neural Network uses all features
        return tfidf_features, linguistic_scaled
        
    except Exception as e:
        import traceback
        return None, f"{str(e)}\n{traceback.format_exc()}"

def predict(text, model, extractors, model_name=""):
    """Make prediction with better error handling"""
    if not text or len(text.strip()) < 10:
        return None, None, "Please enter more text (at least 10 characters)"
    
    result = extract_features(text, extractors)
    
    # Handle both tuple returns and error returns
    if isinstance(result, tuple) and len(result) == 2:
        if isinstance(result[1], str):
            # Error case: (None, error_string)
            return None, None, f"Feature extraction failed: {result[1]}"
        else:
            # Success case: (tfidf_features, linguistic_features)
            tfidf_features, linguistic_features = result
    else:
        return None, None, f"Feature extraction failed: unexpected return"
    
    try:
        # Use only TF-IDF features for baseline models (5000 features)
        # They were trained on TF-IDF only
        features = tfidf_features
        
        prediction = model.predict(features)[0]
        
        # Get probability/confidence
        if hasattr(model, 'predict_proba'):
            prob = model.predict_proba(features)[0]
            confidence = max(prob)
        elif hasattr(model, 'decision_function'):
            decision = model.decision_function(features)[0]
            # Convert decision function to probability-like score
            confidence = 1 / (1 + np.exp(-abs(decision)))
        else:
            confidence = 0.85
        
        return int(prediction), float(confidence), None
    except Exception as e:
        return None, None, f"Prediction failed: {str(e)}"

def predict_ensemble(text, models_dict, extractors):
    """Get predictions from all models and return ensemble result"""
    if not text or len(text.strip()) < 10:
        return None, "Please enter more text (at least 10 characters)"
    
    result = extract_features(text, extractors)
    
    # Handle both tuple returns and error returns
    if isinstance(result, tuple) and len(result) == 2:
        if isinstance(result[1], str):
            return None, f"Feature extraction failed: {result[1]}"
        else:
            tfidf_features, linguistic_features = result
    else:
        return None, f"Feature extraction failed: unexpected return"
    
    # Use only TF-IDF features for baseline models
    features = tfidf_features
    
    results = {}
    for name, model in models_dict.items():
        if 'calibrated' in name:
            continue
        try:
            prediction = model.predict(features)[0]
            
            if hasattr(model, 'predict_proba'):
                prob = model.predict_proba(features)[0]
                confidence = max(prob)
                prob_fake = prob[1]
            elif hasattr(model, 'decision_function'):
                decision = model.decision_function(features)[0]
                confidence = 1 / (1 + np.exp(-abs(decision)))
                prob_fake = 1 / (1 + np.exp(-decision))  # Sigmoid
            else:
                confidence = 0.85
                prob_fake = float(prediction)
            
            results[name] = {
                'prediction': int(prediction),
                'confidence': float(confidence),
                'prob_fake': float(prob_fake),
                'label': 'FAKE' if prediction == 1 else 'REAL'
            }
        except Exception as e:
            results[name] = {'error': str(e)}
    
    # Calculate ensemble metrics
    valid_results = [r for r in results.values() if 'prediction' in r]
    if valid_results:
        predictions = [r['prediction'] for r in valid_results]
        fake_votes = sum(predictions)
        real_votes = len(predictions) - fake_votes
        
        # Agreement percentage
        agreement = max(fake_votes, real_votes) / len(predictions)
        
        # Majority vote
        ensemble_pred = 1 if fake_votes > real_votes else 0
        
        # Average confidence for the majority class
        majority_confs = [r['confidence'] for r in valid_results if r['prediction'] == ensemble_pred]
        avg_confidence = sum(majority_confs) / len(majority_confs) if majority_confs else 0.5
        
        ensemble = {
            'prediction': ensemble_pred,
            'label': 'FAKE' if ensemble_pred == 1 else 'REAL',
            'agreement': agreement,
            'confidence': avg_confidence,
            'votes': {'real': real_votes, 'fake': fake_votes}
        }
    else:
        ensemble = None
    
    return {'models': results, 'ensemble': ensemble}, None

# ═══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════

models = load_models()
results = load_results()
extractors = load_feature_extractors()
training_data = load_training_data()

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    # Logo & Title
    st.markdown(f"""
    <div style='text-align: center; padding: 1.5rem 0;'>
        <div style='font-size: 3rem; margin-bottom: 0.5rem;'>🛡️</div>
        <h1 style='font-family: Orbitron, monospace; font-size: 1.2rem; font-weight: 700;
                   background: linear-gradient(135deg, var(--neon-blue) 0%, var(--neon-purple) 100%);
                   -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                   letter-spacing: 3px; margin: 0;'>MISINFO</h1>
        <p style='font-family: Rajdhani, sans-serif; color: var(--text-muted);
                  font-size: 0.7rem; letter-spacing: 4px; margin-top: 0.25rem;'>DETECTOR v2.0</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Theme Toggle Button
    theme_icon = "🌙" if is_dark else "☀️"
    theme_text = "Dark Mode" if is_dark else "Light Mode"
    if st.button(f"{theme_icon} {theme_text}", key="theme_toggle", use_container_width=True):
        toggle_theme()
        st.rerun()
    
    # Status
    st.markdown("""
    <div style='text-align: center; margin: 1rem 0;'>
        <span class='status-badge status-online'>
            <span class='status-dot'></span>
            SYSTEM ONLINE
        </span>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Navigation
    page = st.radio(
        "NAVIGATION",
        ["🏠 Command Center", "📊 Model Analytics", "🔬 Analyze Article", "📈 Data Insights", "⚙️ System Info"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    # Best Model Info
    if results:
        best = max(results.items(), key=lambda x: x[1].get('f1', 0))
        st.markdown(f"""
        <div class='neon-card'>
            <div style='font-family: Rajdhani, sans-serif; color: var(--text-muted);
                        font-size: 0.7rem; letter-spacing: 2px; text-transform: uppercase;
                        margin-bottom: 0.5rem;'>🏆 Top Performer</div>
            <div style='font-family: Space Grotesk, sans-serif; color: var(--neon-blue);
                        font-size: 1rem; font-weight: 600;'>{best[0].replace('_', ' ').title()}</div>
            <div style='font-family: Orbitron, monospace; font-size: 1.8rem; font-weight: 700;
                        background: linear-gradient(135deg, var(--neon-blue), var(--neon-purple));
                        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                        margin-top: 0.25rem;'>{best[1].get('f1', 0)*100:.2f}%</div>
            <div style='font-family: Rajdhani, sans-serif; color: var(--text-muted);
                        font-size: 0.7rem; letter-spacing: 1px;'>F1-SCORE</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Timestamp
    st.markdown(f"""
    <div style='text-align: center; margin-top: 2rem; padding-top: 1rem;
                border-top: 1px solid var(--border-color);'>
        <p style='font-family: Rajdhani, sans-serif; color: var(--text-muted);
                  font-size: 0.7rem; letter-spacing: 1px;'>
            {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        </p>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PLOTLY THEME
# ═══════════════════════════════════════════════════════════════════════════════
plotly_template = 'plotly_dark' if is_dark else 'plotly_white'
plotly_bg = 'rgba(0,0,0,0)'
plotly_grid = 'rgba(0,245,255,0.1)' if is_dark else 'rgba(59,130,246,0.1)'
plotly_font_color = 'rgba(255,255,255,0.7)' if is_dark else 'rgba(30,41,59,0.8)'

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ═══════════════════════════════════════════════════════════════════════════════

if page == "🏠 Command Center":
    # Hero Section
    st.markdown("""
    <div class='hero-container'>
        <h1 class='hero-title'>MISINFO DETECTOR</h1>
        <div class='hero-line'></div>
        <p class='hero-subtitle'>AI-Powered Fake News Detection System</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Metrics Row
    if results:
        best_acc = max(r.get('accuracy', 0) for r in results.values())
        best_f1 = max(r.get('f1', 0) for r in results.values())
        best_auc = max(r.get('auc', 0) for r in results.values())
        total_articles = len(training_data) if training_data is not None else 0
    else:
        best_acc, best_f1, best_auc, total_articles = 0, 0, 0, 0
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class='metric-container'>
            <div class='metric-icon'>🎯</div>
            <div class='metric-value'>{best_acc*100:.1f}%</div>
            <div class='metric-label'>Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class='metric-container'>
            <div class='metric-icon'>📊</div>
            <div class='metric-value'>{best_f1*100:.1f}%</div>
            <div class='metric-label'>F1 Score</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class='metric-container'>
            <div class='metric-icon'>📈</div>
            <div class='metric-value'>{best_auc*100:.1f}%</div>
            <div class='metric-label'>AUC Score</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class='metric-container'>
            <div class='metric-icon'>📚</div>
            <div class='metric-value'>{total_articles//1000}K</div>
            <div class='metric-label'>Articles</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Charts Row
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<div class='section-header'>Model Performance</div>", unsafe_allow_html=True)
        
        if results:
            model_names = [n.replace('_', ' ').title() for n in results.keys()]
            f1_scores = [r.get('f1', 0) for r in results.values()]
            
            neon_blue = '#00f5ff' if is_dark else '#3b82f6'
            neon_purple = '#bf00ff' if is_dark else '#8b5cf6'
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=model_names,
                y=f1_scores,
                marker=dict(
                    color=f1_scores,
                    colorscale=[[0, neon_blue], [1, neon_purple]],
                    line=dict(color=neon_blue, width=1)
                ),
                text=[f'{s*100:.2f}%' for s in f1_scores],
                textposition='outside',
                textfont=dict(color=neon_blue, size=14, family='Orbitron')
            ))
            
            fig.update_layout(
                template=plotly_template,
                paper_bgcolor=plotly_bg,
                plot_bgcolor=plotly_bg,
                font=dict(family='Space Grotesk', color=plotly_font_color),
                xaxis=dict(gridcolor=plotly_grid, title=''),
                yaxis=dict(gridcolor=plotly_grid, title='F1 Score', range=[0.95, 1.01]),
                height=350,
                margin=dict(t=20, b=20)
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("<div class='section-header'>Data Distribution</div>", unsafe_allow_html=True)
        
        if training_data is not None:
            labels = training_data['label'].value_counts()
            
            neon_green = '#00ff88' if is_dark else '#10b981'
            neon_red = '#ff3366' if is_dark else '#ef4444'
            
            fig = go.Figure(data=[go.Pie(
                labels=['Real News', 'Fake News'],
                values=[labels.get(0, 0), labels.get(1, 0)],
                hole=0.65,
                marker=dict(colors=[neon_green, neon_red]),
                textinfo='percent',
                textfont=dict(size=16, family='Orbitron', color='white' if is_dark else 'black'),
                hovertemplate='%{label}<br>%{value:,} articles<br>%{percent}<extra></extra>'
            )])
            
            neon_blue = '#00f5ff' if is_dark else '#3b82f6'
            
            fig.update_layout(
                template=plotly_template,
                paper_bgcolor=plotly_bg,
                plot_bgcolor=plotly_bg,
                font=dict(family='Space Grotesk', color=plotly_font_color),
                height=350,
                margin=dict(t=20, b=20),
                showlegend=True,
                legend=dict(
                    orientation='h',
                    yanchor='bottom',
                    y=-0.1,
                    xanchor='center',
                    x=0.5,
                    font=dict(size=12)
                ),
                annotations=[dict(
                    text=f'{len(training_data)//1000}K',
                    x=0.5, y=0.5,
                    font=dict(size=28, family='Orbitron', color=neon_blue),
                    showarrow=False
                )]
            )
            
            st.plotly_chart(fig, use_container_width=True)

elif page == "📊 Model Analytics":
    st.markdown("""
    <div class='hero-container'>
        <h1 class='hero-title'>MODEL ANALYTICS</h1>
        <div class='hero-line'></div>
        <p class='hero-subtitle'>Detailed Performance Metrics</p>
    </div>
    """, unsafe_allow_html=True)
    
    if results:
        # Metrics Table
        st.markdown("<div class='section-header'>Performance Metrics</div>", unsafe_allow_html=True)
        
        metrics_df = pd.DataFrame(results).T
        metrics_df.index = [n.replace('_', ' ').title() for n in metrics_df.index]
        metrics_df = metrics_df[['accuracy', 'precision', 'recall', 'f1', 'auc']]
        metrics_df.columns = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
        
        # Try to use background_gradient if matplotlib is available
        try:
            styled_df = metrics_df.style.format("{:.4f}") \
                .background_gradient(cmap='cool', subset=['Accuracy', 'F1-Score', 'AUC']) \
                .set_properties(**{'font-family': 'Space Grotesk'})
        except ImportError:
            # Fallback without background_gradient if matplotlib is not installed
            styled_df = metrics_df.style.format("{:.4f}") \
                .set_properties(**{'font-family': 'Space Grotesk'})
        
        st.dataframe(
            styled_df,
            use_container_width=True,
            height=150
        )
        
        # Radar Chart
        st.markdown("<div class='section-header'>Comparative Analysis</div>", unsafe_allow_html=True)
        
        categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
        
        fig = go.Figure()
        
        colors = ['#00f5ff', '#bf00ff', '#ff00ff', '#00ff88', '#ffaa00'] if is_dark else ['#3b82f6', '#8b5cf6', '#a855f7', '#10b981', '#f59e0b']
        for i, (name, metrics) in enumerate(results.items()):
            values = [metrics.get(c.lower().replace('-', ''), 0) for c in categories]
            values.append(values[0])
            
            color_idx = i % len(colors)
            color = colors[color_idx]
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=categories + [categories[0]],
                fill='toself',
                name=name.replace('_', ' ').title(),
                line=dict(color=color, width=2),
                fillcolor=f'rgba({int(color[1:3], 16)}, {int(color[3:5], 16)}, {int(color[5:7], 16)}, 0.1)'
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0.98, 1.0],
                    gridcolor=plotly_grid,
                    linecolor=plotly_grid
                ),
                angularaxis=dict(
                    gridcolor=plotly_grid,
                    linecolor=plotly_grid
                ),
                bgcolor=plotly_bg
            ),
            template=plotly_template,
            paper_bgcolor=plotly_bg,
            font=dict(family='Space Grotesk', color=plotly_font_color),
            height=500,
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=-0.15,
                xanchor='center',
                x=0.5
            )
        )
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No model results available. Train models first.")

elif page == "🔬 Analyze Article":
    st.markdown("""
    <div class='hero-container'>
        <h1 class='hero-title'>ARTICLE SCANNER</h1>
        <div class='hero-line'></div>
        <p class='hero-subtitle'>Real-Time Misinformation Detection</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Show status of extractors
    if extractors is None:
        st.error("⚠️ Feature extractors not loaded. Please ensure the pipeline has been run.")
    else:
        st.success(f"✅ Feature extractors loaded (Keys: {list(extractors.keys())})")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("<div class='section-header'>Input Article</div>", unsafe_allow_html=True)
        text = st.text_area(
            "Article Text",
            height=280,
            placeholder="Paste the article text here for analysis...",
            label_visibility="collapsed"
        )
    
    with col2:
        st.markdown("<div class='section-header'>Configuration</div>", unsafe_allow_html=True)
        
        model_options = list(models.keys()) if models else ["No models"]
        model_name = st.selectbox("Select Model", model_options, label_visibility="collapsed")
        
        st.markdown(f"""
        <div class='info-box'>
            <p><strong style='color: var(--neon-blue);'>💡 Best Practices:</strong></p>
            <p style='font-size: 0.85rem; margin-top: 0.5rem;'>
            • Include complete article text<br>
            • Keep original formatting<br>
            • Include headline if available
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        analyze_btn = st.button("🔍 ANALYZE ARTICLE", use_container_width=True)
    
    if analyze_btn:
        if text and models and model_name in models:
            with st.spinner("Analyzing..."):
                pred, conf, err = predict(text, models[model_name], extractors)
                
                if err:
                    st.error(f"❌ Analysis Error: {err}")
                else:
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    if pred == 0:
                        st.markdown(f"""
                        <div class='result-real'>
                            <div class='result-icon'>✅</div>
                            <div class='result-title'>CREDIBLE</div>
                            <div class='result-confidence'>Confidence: {conf*100:.1f}%</div>
                            <div class='confidence-bar'>
                                <div class='confidence-fill confidence-fill-real' style='width: {conf*100}%;'></div>
                            </div>
                            <p style='color: var(--text-secondary); margin-top: 1rem; font-family: Space Grotesk;'>
                                This article appears to be from a legitimate source.
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class='result-fake'>
                            <div class='result-icon'>⚠️</div>
                            <div class='result-title'>SUSPICIOUS</div>
                            <div class='result-confidence'>Confidence: {conf*100:.1f}%</div>
                            <div class='confidence-bar'>
                                <div class='confidence-fill confidence-fill-fake' style='width: {conf*100}%;'></div>
                            </div>
                            <p style='color: var(--text-secondary); margin-top: 1rem; font-family: Space Grotesk;'>
                                This article shows signs of potential misinformation.
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Text Statistics
                    st.markdown("<div class='section-header'>Text Analysis</div>", unsafe_allow_html=True)
                    
                    words = text.split()
                    sentences = [s for s in text.split('.') if s.strip()]
                    
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Words", f"{len(words):,}")
                    c2.metric("Sentences", len(sentences))
                    c3.metric("Avg Length", f"{len(words)/max(len(sentences),1):.1f}")
                    c4.metric("Unique", f"{len(set(words)):,}")
        else:
            st.warning("Please enter article text to analyze.")

elif page == "📈 Data Insights":
    st.markdown("""
    <div class='hero-container'>
        <h1 class='hero-title'>DATA INSIGHTS</h1>
        <div class='hero-line'></div>
        <p class='hero-subtitle'>Training Data Analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    if training_data is not None:
        training_data['text_length'] = training_data['content_body'].str.len()
        
        # Stats Overview
        st.markdown("<div class='section-header'>Dataset Overview</div>", unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class='metric-container'>
                <div class='metric-icon'>📊</div>
                <div class='metric-value'>{len(training_data)//1000}K</div>
                <div class='metric-label'>Total Articles</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            real_count = (training_data['label'] == 0).sum()
            st.markdown(f"""
            <div class='metric-container'>
                <div class='metric-icon'>✅</div>
                <div class='metric-value'>{real_count//1000}K</div>
                <div class='metric-label'>Real News</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            fake_count = (training_data['label'] == 1).sum()
            st.markdown(f"""
            <div class='metric-container'>
                <div class='metric-icon'>⚠️</div>
                <div class='metric-value'>{fake_count//1000}K</div>
                <div class='metric-label'>Fake News</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            avg_len = training_data['text_length'].mean()
            st.markdown(f"""
            <div class='metric-container'>
                <div class='metric-icon'>📏</div>
                <div class='metric-value'>{avg_len/1000:.1f}K</div>
                <div class='metric-label'>Avg Chars</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Charts
        col1, col2 = st.columns(2)
        
        neon_green = '#00ff88' if is_dark else '#10b981'
        neon_red = '#ff3366' if is_dark else '#ef4444'
        neon_blue = '#00f5ff' if is_dark else '#3b82f6'
        neon_purple = '#bf00ff' if is_dark else '#8b5cf6'
        
        with col1:
            st.markdown("<div class='section-header'>Text Length Distribution</div>", unsafe_allow_html=True)
            
            fig = go.Figure()
            
            real_lens = training_data[training_data['label'] == 0]['text_length']
            fake_lens = training_data[training_data['label'] == 1]['text_length']
            
            fig.add_trace(go.Histogram(
                x=real_lens, name='Real',
                marker_color=neon_green, opacity=0.7,
                nbinsx=50
            ))
            fig.add_trace(go.Histogram(
                x=fake_lens, name='Fake',
                marker_color=neon_red, opacity=0.7,
                nbinsx=50
            ))
            
            fig.update_layout(
                barmode='overlay',
                template=plotly_template,
                paper_bgcolor=plotly_bg,
                plot_bgcolor=plotly_bg,
                font=dict(family='Space Grotesk', color=plotly_font_color),
                xaxis=dict(gridcolor=plotly_grid, title='Characters'),
                yaxis=dict(gridcolor=plotly_grid, title='Count'),
                height=350,
                legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("<div class='section-header'>Source Breakdown</div>", unsafe_allow_html=True)
            
            if 'source' in training_data.columns:
                source_counts = training_data['source'].value_counts().head(6)
                
                fig = go.Figure(data=[go.Bar(
                    x=source_counts.values,
                    y=source_counts.index,
                    orientation='h',
                    marker=dict(
                        color=source_counts.values,
                        colorscale=[[0, neon_blue], [1, neon_purple]]
                    ),
                    text=source_counts.values,
                    textposition='outside',
                    textfont=dict(color=neon_blue, family='Orbitron')
                )])
                
                fig.update_layout(
                    template=plotly_template,
                    paper_bgcolor=plotly_bg,
                    plot_bgcolor=plotly_bg,
                    font=dict(family='Space Grotesk', color=plotly_font_color),
                    xaxis=dict(gridcolor=plotly_grid),
                    yaxis=dict(gridcolor=plotly_grid),
                    height=350
                )
                
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No training data found.")

elif page == "⚙️ System Info":
    st.markdown("""
    <div class='hero-container'>
        <h1 class='hero-title'>SYSTEM INFO</h1>
        <div class='hero-line'></div>
        <p class='hero-subtitle'>Technical Documentation</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        <div class='neon-card'>
            <div class='section-header' style='margin-top: 0;'>🎯 Project Overview</div>
            <p style='font-family: Space Grotesk; color: var(--text-secondary); line-height: 1.7;'>
                AI-powered misinformation detection system utilizing machine learning 
                to classify news articles as credible or suspicious with high accuracy.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class='neon-card'>
            <div class='section-header' style='margin-top: 0;'>🔧 Technology Stack</div>
            <div class='stats-grid'>
                <div class='stat-item'>
                    <div class='stat-value'>🐍</div>
                    <div class='stat-label'>Python</div>
                </div>
                <div class='stat-item'>
                    <div class='stat-value'>🤖</div>
                    <div class='stat-label'>Scikit-learn</div>
                </div>
                <div class='stat-item'>
                    <div class='stat-value'>📊</div>
                    <div class='stat-label'>Plotly</div>
                </div>
                <div class='stat-item'>
                    <div class='stat-value'>🎨</div>
                    <div class='stat-label'>Streamlit</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class='neon-card'>
            <div class='section-header' style='margin-top: 0;'>📊 Feature Engineering</div>
            <p style='font-family: Space Grotesk; color: var(--text-secondary); line-height: 1.7;'>
                <strong style='color: var(--neon-blue);'>TF-IDF Vectorization:</strong> 5,000 features<br>
                <strong style='color: var(--neon-blue);'>Linguistic Analysis:</strong> 9 features<br>
                <strong style='color: var(--neon-blue);'>Total Features:</strong> 5,009
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class='neon-card'>
            <div class='section-header' style='margin-top: 0;'>🧠 Models</div>
            <p style='font-family: Space Grotesk; color: var(--text-secondary); line-height: 1.7;'>
                • Logistic Regression<br>
                • Linear SVM (LinearSVC)<br>
                • Random Forest (100 trees)
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class='neon-card'>
            <div class='section-header' style='margin-top: 0;'>📚 Training Data</div>
            <p style='font-family: Space Grotesk; color: var(--text-secondary); line-height: 1.7;'>
                <strong style='color: var(--neon-blue);'>Source:</strong> Kaggle Fake News Dataset<br>
                <strong style='color: var(--neon-blue);'>Total:</strong> ~45,000 articles<br>
                <strong style='color: var(--neon-blue);'>Split:</strong> 80% train / 20% validation
            </p>
        </div>
        """, unsafe_allow_html=True)
