"""
Interactive Dashboard for Misinformation Detection
Fixed to work with updated pipeline
Run with: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import glob
import os
from datetime import datetime
from scipy.sparse import load_npz
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data if needed
try:
    import nltk
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    import string
    
    # Ensure NLTK data is available
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
except ImportError:
    st.error("NLTK not installed. Please run: pip install nltk")

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Misinformation Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- LOAD DATA AND MODELS ---------------- #

@st.cache_resource
def load_models(models_dir='models/'):
    """Load trained models."""
    models = {}
    
    if not os.path.exists(models_dir):
        st.error(f"❌ Models directory '{models_dir}' not found!")
        st.info("💡 Please run the pipeline first: python orchestrator.py")
        return None
    
    try:
        model_files = {
            'Logistic Regression': f'{models_dir}logistic_regression.pkl',
            'Random Forest': f'{models_dir}random_forest.pkl',
            'SVM': f'{models_dir}svm.pkl'
        }
        
        for model_name, filepath in model_files.items():
            if os.path.exists(filepath):
                with open(filepath, 'rb') as f:
                    models[model_name] = pickle.load(f)
        
        if not models:
            st.error("❌ No model files found in models/ directory")
            st.info("💡 Please run: python orchestrator.py")
            return None
            
        return models
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None

@st.cache_resource
def find_latest_features_dir():
    """Find the most recent features directory."""
    feature_dirs = glob.glob('features_*/')
    if feature_dirs:
        # Sort by modification time and get the latest
        latest = max(feature_dirs, key=os.path.getmtime)
        return latest
    return None

@st.cache_resource
def load_feature_extractor():
    """Load feature extractor (TF-IDF vectorizer and scaler)."""
    features_dir = find_latest_features_dir()
    
    if not features_dir:
        st.error("❌ No features directory found!")
        st.info("💡 Please run the pipeline first: python orchestrator.py")
        return None
    
    try:
        # Load the feature metadata to understand the structure
        metadata_file = f'{features_dir}metadata.json'
        if os.path.exists(metadata_file):
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
                st.sidebar.success(f"✅ Using features from: {features_dir}")
        
        # Load feature names
        feature_names_file = f'{features_dir}feature_names.json'
        if os.path.exists(feature_names_file):
            with open(feature_names_file, 'r') as f:
                feature_names = json.load(f)
        else:
            feature_names = None
        
        # Try to load pickled extractors
        extractor_file = f'{features_dir}feature_extractors.pkl'
        if os.path.exists(extractor_file):
            with open(extractor_file, 'rb') as f:
                extractors = pickle.load(f)
                return extractors
        
        st.warning("⚠️ Feature extractor file not found. Predictions may not work.")
        return None
        
    except Exception as e:
        st.error(f"Error loading feature extractor: {e}")
        return None

@st.cache_data
def load_results(models_dir='models/'):
    """Load training results."""
    try:
        filepath = f'{models_dir}baseline_results.json'
        if not os.path.exists(filepath):
            st.warning(f"Results file not found: {filepath}")
            return None
        with open(filepath, 'r') as f:
            results = json.load(f)
            
        # Check for synthetic labels warning
        synthetic_file = f'{models_dir}synthetic_labels_info.json'
        if os.path.exists(synthetic_file):
            with open(synthetic_file, 'r') as f:
                synthetic_info = json.load(f)
                return results, synthetic_info
        
        return results, None
    except Exception as e:
        st.error(f"Error loading results: {e}")
        return None, None

@st.cache_data
def load_collected_data():
    """Load the most recent collected news data."""
    csv_files = glob.glob('kenyan_news*.csv')
    
    if not csv_files:
        return None
    
    # Get most recent file
    latest_file = max(csv_files, key=os.path.getctime)
    
    try:
        df = pd.read_csv(latest_file)
        return df, latest_file
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None, None

@st.cache_data
def load_preprocessed_data():
    """Load preprocessed data with labels."""
    csv_files = glob.glob('preprocessed_data*.csv')
    
    if not csv_files:
        return None
    
    latest_file = max(csv_files, key=os.path.getctime)
    
    try:
        df = pd.read_csv(latest_file)
        return df, latest_file
    except Exception as e:
        st.error(f"Error loading preprocessed data: {e}")
        return None, None

# ---------------- HELPER FUNCTIONS ---------------- #

def extract_linguistic_features(text):
    """Extract linguistic features from text."""
    # Basic counts
    word_count = len(text.split())
    char_count = len(text)
    
    # Sentence features
    sentences = sent_tokenize(text)
    sentence_count = len(sentences)
    avg_sentence_length = word_count / max(sentence_count, 1)
    
    # Punctuation features
    punctuation_count = sum(1 for c in text if c in string.punctuation)
    punctuation_density = punctuation_count / max(char_count, 1)
    
    # Capital ratio
    capital_ratio = sum(1 for c in text if c.isupper()) / max(char_count, 1)
    
    # Question and exclamation marks
    question_marks = text.count('?')
    exclamation_marks = text.count('!')
    
    # Average word length
    words = text.split()
    avg_word_length = sum(len(w) for w in words) / max(len(words), 1)
    
    # Title length (first line or first 100 chars)
    title_length = len(text.split('\n')[0]) if '\n' in text else len(text[:100])
    
    return np.array([[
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

def preprocess_text_for_tfidf(text):
    """Preprocess text for TF-IDF transformation."""
    if not isinstance(text, str):
        return ""
    
    # Clean
    text_clean = text.lower()
    
    # Tokenize
    tokens = word_tokenize(text_clean)
    
    # Remove punctuation and stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in string.punctuation and w not in stop_words]
    
    # Lemmatize
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    
    return ' '.join(tokens)

def predict_article(text, model, extractors):
    """Make prediction on article text."""
    try:
        # Preprocess for TF-IDF
        processed = preprocess_text_for_tfidf(text)
        
        # Transform with TF-IDF
        X_tfidf = extractors['tfidf'].transform([processed])
        
        # Extract linguistic features
        linguistic_features = extract_linguistic_features(text)
        
        # Scale linguistic features
        linguistic_features_scaled = extractors['scaler'].transform(linguistic_features)
        
        # Combine features
        from scipy.sparse import hstack
        X_combined = hstack([X_tfidf, linguistic_features_scaled])
        
        # Predict
        prediction = model.predict(X_combined)[0]
        probability = model.predict_proba(X_combined)[0]
        
        return prediction, probability, None
    except Exception as e:
        return None, None, str(e)

# ---------------- SIDEBAR ---------------- #

st.sidebar.title("🔍 Misinformation Detector")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📊 Model Performance", "🔍 Check Article", "📈 Analytics", "ℹ️ About"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Project Info")
st.sidebar.info(
    "**Group 13**: Machine Learning and NLP\n\n"
    "An explainable framework for detecting contextual misinformation in Kenyan news."
)

# ---------------- HOME PAGE ---------------- #

if page == "🏠 Home":
    st.title("🔍 Misinformation Detection System")
    st.markdown("### An Explainable NLP Framework for Kenyan News")
    
    col1, col2, col3 = st.columns(3)
    
    # Load data for stats
    result = load_preprocessed_data()
    
    if result:
        df, filename = result
        
        with col1:
            st.metric("Total Articles", f"{len(df):,}")
        with col2:
            if 'weak_label' in df.columns:
                credible = (df['weak_label'] == 0).sum()
                st.metric("Credible Articles", f"{credible:,}")
            else:
                st.metric("Credible Articles", "N/A")
        with col3:
            if 'weak_label' in df.columns:
                suspicious = (df['weak_label'] == 1).sum()
                st.metric("Suspicious Articles", f"{suspicious:,}")
            else:
                st.metric("Suspicious Articles", "N/A")
        
        st.info(f"📂 Using data from: {filename}")
    else:
        st.warning("⚠️ No data loaded. Please run the pipeline first.")
    
    st.markdown("---")
    
    # Overview
    st.markdown("### 📋 Project Overview")
    
    st.markdown("""
    This system uses advanced Machine Learning and Natural Language Processing to detect 
    contextual misinformation in Kenyan online news. Unlike traditional fake news detectors 
    that only catch outright fabrications, our system identifies subtle manipulation techniques:
    
    - **Sensationalized Headlines**: Clickbait and exaggerated claims
    - **Emotional Manipulation**: Content designed to provoke strong reactions
    - **Political Bias**: Loaded language and one-sided framing
    - **Unverified Claims**: Statements without proper attribution
    """)
    
    st.markdown("### 🎯 Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **🤖 Hybrid ML Approach**
        - Traditional ML models (Logistic Regression, SVM, Random Forest)
        - Advanced transformer embeddings (DistilBERT)
        - Combines interpretability with accuracy
        """)
        
        st.markdown("""
        **📊 Weak Supervision**
        - Automated labeling using multiple heuristics
        - Source credibility analysis
        - Linguistic pattern detection
        """)
    
    with col2:
        st.markdown("""
        **💡 Explainable AI**
        - SHAP analysis for predictions
        - Highlights specific words/patterns
        - Transparent decision-making
        """)
        
        st.markdown("""
        **📈 Real-time Analysis**
        - Live article checking
        - Trend visualization
        - Source comparison
        """)

# ---------------- MODEL PERFORMANCE PAGE ---------------- #

elif page == "📊 Model Performance":
    st.title("📊 Model Performance Evaluation")
    
    results_data = load_results()
    
    if results_data:
        results, synthetic_info = results_data
        
        # Show warning if using synthetic labels
        if synthetic_info:
            st.warning("⚠️ **IMPORTANT: Models trained with SYNTHETIC labels**")
            st.markdown(f"""
            The models were trained with {synthetic_info['n_synthetic']} synthetically generated 
            suspicious labels using the '{synthetic_info['method']}' method.
            
            **This means:**
            - Models are for DEMONSTRATION purposes only
            - Predictions may not be accurate for real-world use
            - Real labeled data is needed for production deployment
            
            **To improve:**
            1. Adjust weak supervision thresholds in preprocessing
            2. Collect data from known unreliable sources
            3. Manually label suspicious examples
            """)
        
        st.markdown("### 📈 Model Comparison")
        
        # Create comparison dataframe
        models_data = []
        for model_name, metrics in results.items():
            if 'calibrated' not in model_name:
                models_data.append({
                    'Model': model_name.replace('_', ' ').title(),
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1-Score': metrics['f1'],
                    'AUC': metrics['auc']
                })
        
        df_models = pd.DataFrame(models_data)
        
        # Display metrics table
        st.dataframe(
            df_models.style.highlight_max(axis=0, subset=['F1-Score', 'AUC'], color='lightgreen')
                          .format(precision=4),
            use_container_width=True
        )
        
        # Visualize metrics
        col1, col2 = st.columns(2)
        
        with col1:
            # Bar chart for F1-scores
            fig1 = px.bar(
                df_models,
                x='Model',
                y='F1-Score',
                title='F1-Score Comparison',
                color='F1-Score',
                color_continuous_scale='Viridis'
            )
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Radar chart for all metrics
            fig2 = go.Figure()
            
            for _, row in df_models.iterrows():
                fig2.add_trace(go.Scatterpolar(
                    r=[row['Accuracy'], row['Precision'], row['Recall'], row['F1-Score'], row['AUC']],
                    theta=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC'],
                    name=row['Model']
                ))
            
            fig2.update_layout(title='Metric Comparison (Radar Chart)')
            st.plotly_chart(fig2, use_container_width=True)
        
        # Confusion matrices
        st.markdown("### 🎯 Confusion Matrices")
        
        cols = st.columns(len(models_data))
        
        for idx, (model_name, metrics) in enumerate(results.items()):
            if 'calibrated' not in model_name:
                with cols[idx]:
                    cm = np.array(metrics['confusion_matrix'])
                    
                    fig = go.Figure(data=go.Heatmap(
                        z=cm,
                        x=['Credible', 'Suspicious'],
                        y=['Credible', 'Suspicious'],
                        colorscale='Blues',
                        text=cm,
                        texttemplate='%{text}',
                        textfont={"size": 16}
                    ))
                    
                    fig.update_layout(
                        title=model_name.replace('_', ' ').title(),
                        xaxis_title='Predicted',
                        yaxis_title='Actual',
                        height=300
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
    else:
        st.error("❌ No results available")
        st.info("💡 Please run the pipeline first: python orchestrator.py")

# ---------------- CHECK ARTICLE PAGE ---------------- #

elif page == "🔍 Check Article":
    st.title("🔍 Check Article for Misinformation")
    
    # Load models and extractors
    models = load_models()
    extractors = load_feature_extractor()
    
    if models is None or extractors is None:
        st.error("### ⚠️ Models or Feature Extractors Not Available")
        st.markdown("""
        **To use this feature, you need to run the complete pipeline:**
        
        ```bash
        python orchestrator.py
        ```
        
        This will:
        1. Collect news articles
        2. Preprocess and label data
        3. Extract features
        4. Train models
        
        Once complete, restart the dashboard.
        """)
        st.stop()
    
    # Check for synthetic labels warning
    results_data = load_results()
    if results_data:
        _, synthetic_info = results_data
        if synthetic_info:
            st.warning("⚠️ Models were trained with synthetic labels. Predictions are for demonstration only.")
    
    # Model selection
    model_name = st.selectbox(
        "Select Model",
        list(models.keys())
    )
    
    # Text input
    st.markdown("### 📝 Enter Article Text")
    
    article_text = st.text_area(
        "Paste article content here",
        value="",
        height=200,
        placeholder="Paste the article text you want to check..."
    )
    
    if st.button("🔍 Analyze Article", type="primary"):
        if article_text:
            with st.spinner("Analyzing..."):
                prediction, probability, error = predict_article(
                    article_text,
                    models[model_name],
                    extractors
                )
                
                if error:
                    st.error(f"❌ Analysis failed: {error}")
                    st.info("This might be due to incompatible feature dimensions. Make sure the models match the feature extractor.")
                else:
                    # Display result
                    st.markdown("---")
                    st.markdown("### 📊 Analysis Results")
                    
                    col1, col2, col3 = st.columns([2, 2, 1])
                    
                    with col1:
                        if prediction == 1:
                            st.error(f"⚠️ **SUSPICIOUS CONTENT DETECTED**")
                        else:
                            st.success(f"✅ **LIKELY CREDIBLE**")
                    
                    with col2:
                        confidence = probability[prediction] * 100
                        st.metric("Confidence", f"{confidence:.1f}%")
                    
                    with col3:
                        risk = "HIGH" if prediction == 1 and confidence > 70 else "MEDIUM" if prediction == 1 else "LOW"
                        st.metric("Risk Level", risk)
                    
                    # Probability breakdown
                    st.markdown("### 📈 Probability Breakdown")
                    
                    fig = go.Figure(data=[
                        go.Bar(
                            x=['Credible', 'Suspicious'],
                            y=[probability[0] * 100, probability[1] * 100],
                            marker_color=['green', 'red']
                        )
                    ])
                    fig.update_layout(
                        yaxis_title="Probability (%)",
                        height=300
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Warning indicators
                    if prediction == 1:
                        st.markdown("### ⚠️ Warning Indicators Detected")
                        
                        warnings_found = []
                        text_lower = article_text.lower()
                        
                        # Check for sensationalism
                        sensational_words = ['shocking', 'unprecedented', 'explosive', 'you won\'t believe', 'breaking']
                        if any(word in text_lower for word in sensational_words):
                            warnings_found.append("🔴 Sensational language detected")
                        
                        # Check for emotional manipulation
                        emotional_words = ['outrage', 'fury', 'panic', 'disaster', 'crisis']
                        if any(word in text_lower for word in emotional_words):
                            warnings_found.append("🔴 Emotional manipulation indicators")
                        
                        # Check for hedge words
                        if 'sources say' in text_lower or 'reportedly' in text_lower or 'allegedly' in text_lower:
                            warnings_found.append("🟡 Unverified claims (hedge words)")
                        
                        # Check for excessive punctuation
                        if article_text.count('!') > 3:
                            warnings_found.append("🟡 Excessive exclamation marks")
                        
                        # Check for all caps
                        if sum(1 for c in article_text if c.isupper()) / max(len(article_text), 1) > 0.3:
                            warnings_found.append("🟡 Excessive capitalization")
                        
                        if warnings_found:
                            for warning in warnings_found:
                                st.warning(warning)
                        else:
                            st.info("No obvious warning signs detected, but the model flagged this as suspicious based on linguistic patterns.")
        else:
            st.warning("Please enter article text to analyze")

# ---------------- ANALYTICS PAGE ---------------- #

elif page == "📈 Analytics":
    st.title("📈 Dataset Analytics")
    
    result = load_preprocessed_data()
    
    if result:
        df, filename = result
        
        # Overview stats
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Articles", f"{len(df):,}")
        with col2:
            st.metric("Unique Sources", df['source_name'].nunique() if 'source_name' in df.columns else "N/A")
        with col3:
            st.metric("Avg Words/Article", f"{df['word_count'].mean():.0f}" if 'word_count' in df.columns else "N/A")
        with col4:
            st.metric("Total Words", f"{df['word_count'].sum():,}" if 'word_count' in df.columns else "N/A")
        
        st.markdown("---")
        
        # Distribution charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Label distribution
            if 'weak_label' in df.columns:
                label_counts = df['weak_label'].value_counts()
                
                # Create complete data for pie chart
                credible_count = label_counts.get(0, 0)
                suspicious_count = label_counts.get(1, 0)
                
                fig1 = px.pie(
                    values=[credible_count, suspicious_count],
                    names=['Credible', 'Suspicious'],
                    title='Article Classification Distribution',
                    color_discrete_sequence=['green', 'red']
                )
                st.plotly_chart(fig1, use_container_width=True)
                
                # Show warning if imbalanced
                if len(label_counts) == 1:
                    st.warning("⚠️ Dataset contains only one class. Models may not be reliable.")
            else:
                st.info("Label information not available")
        
        with col2:
            # Category distribution
            if 'category' in df.columns:
                category_counts = df['category'].value_counts()
                fig2 = px.bar(
                    x=category_counts.index,
                    y=category_counts.values,
                    title='Articles by Category',
                    labels={'x': 'Category', 'y': 'Count'},
                    color=category_counts.values,
                    color_continuous_scale='Viridis'
                )
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("Category information not available")
        
        # Source analysis
        if 'source_name' in df.columns:
            st.markdown("### 📰 Source Analysis")
            
            agg_dict = {'article_id': 'count' if 'article_id' in df.columns else 'size'}
            if 'word_count' in df.columns:
                agg_dict['word_count'] = 'mean'
            if 'weak_label' in df.columns:
                agg_dict['weak_label'] = lambda x: (x == 1).sum() / len(x) * 100 if len(x) > 0 else 0
            
            source_stats = df.groupby('source_name').agg(agg_dict).round(2)
            
            col_names = ['Articles']
            if 'word_count' in agg_dict:
                col_names.append('Avg Words')
            if 'weak_label' in agg_dict:
                col_names.append('Suspicious %')
            
            source_stats.columns = col_names
            source_stats = source_stats.sort_values('Articles', ascending=False)
            
            st.dataframe(source_stats, use_container_width=True)
        
        # Word count distribution
        if 'word_count' in df.columns and 'weak_label' in df.columns:
            st.markdown("### 📊 Word Count Distribution")
            
            if len(df['weak_label'].unique()) > 1:
                fig3 = px.histogram(
                    df,
                    x='word_count',
                    nbins=50,
                    title='Distribution of Article Lengths',
                    labels={'word_count': 'Word Count'},
                    color='weak_label',
                    color_discrete_map={0: 'green', 1: 'red'},
                    barmode='overlay',
                    opacity=0.7
                )
            else:
                fig3 = px.histogram(
                    df,
                    x='word_count',
                    nbins=50,
                    title='Distribution of Article Lengths',
                    labels={'word_count': 'Word Count'},
                    color_discrete_sequence=['blue']
                )
            
            fig3.update_layout(
                xaxis_title="Word Count",
                yaxis_title="Number of Articles"
            )
            st.plotly_chart(fig3, use_container_width=True)
    else:
        st.error("❌ No data available for analytics")
        st.info("💡 Please run the pipeline first: python orchestrator.py")


# ---------------- ABOUT PAGE ---------------- #

elif page == "ℹ️ About":
    st.title("ℹ️ About This Project")
    
    st.markdown("""
    ## 🎓 Project Information
    
    **Course**: Machine Learning and NLP  
    **Group**: Group 13  
    **Project**: Misinformation Detection System
    
    ### 👥 Team Members
    - Jason Bitega (P15/1922/2022)
    - Chege Michael Nyaga (P15/1908/2022)
    - Eliora Jelagat (P15/144469/2022)
    - Gatundu Michael (P15/1909/2022)
    
    ---
    
    ### 🎯 Project Goals
    
    Our system addresses the critical challenge of contextual misinformation in Kenyan online news.
    Unlike traditional fake news detectors, we focus on detecting:
    
    1. **Sensationalized Headlines** - Clickbait and exaggerated claims
    2. **Emotional Manipulation** - Content designed to provoke strong reactions
    3. **Political Bias** - Loaded language and biased framing
    4. **Unverified Claims** - Statements without proper attribution
    
    ### 🛠️ Technology Stack
    
    - **Machine Learning**: Scikit-learn, PyTorch
    - **NLP**: NLTK, Transformers (DistilBERT)
    - **Explainability**: SHAP
    - **Visualization**: Streamlit, Plotly
    - **Data Collection**: BeautifulSoup, Feedparser
    
    ### 📚 Methodology
    
    1. **Data Collection**: Scraping Kenyan news sources via RSS feeds
    2. **Weak Supervision**: Automated labeling using multiple heuristics
    3. **Feature Engineering**: TF-IDF + Linguistic features + DistilBERT embeddings
    4. **Model Training**: Baseline models + Hybrid Neural Network
    5. **Explainability**: SHAP analysis for transparency
    
    ### 🔬 Results
    
    Our hybrid approach achieves high accuracy while maintaining interpretability,
    making it suitable for real-world deployment in news verification systems.
    
    ---
    
    ### 📧 Contact
    
    For questions or feedback about this project, please contact the team members.
    """)

# ---------------- FOOTER ---------------- #

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Misinformation Detection System | Group 13 | 2025"
    "</div>",
    unsafe_allow_html=True
)