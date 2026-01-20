"""
SHAP-based Model Explainability
Stage 4 of the pipeline
"""

import numpy as np
import pandas as pd
import pickle
import logging
from scipy.sparse import load_npz
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    logger.warning("⚠️  SHAP not installed. Install with: pip install shap")

# ---------------- SHAP EXPLAINER ---------------- #

class ModelExplainer:
    """Generate SHAP explanations for misinformation detection models."""
    
    def __init__(self, model, feature_names=None):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None
    
    def create_explainer(self, X_background, explainer_type='tree'):
        """Create appropriate SHAP explainer based on model type."""
        
        if not HAS_SHAP:
            logger.error("SHAP not available")
            return False
        
        logger.info(f"Creating {explainer_type} explainer...")
        
        # Convert sparse to dense if needed
        from scipy.sparse import issparse
        if issparse(X_background):
            X_background = X_background.toarray()
        
        # Sample background data for efficiency
        if len(X_background) > 100:
            background_sample = shap.sample(X_background, 100)
        else:
            background_sample = X_background
        
        try:
            if explainer_type == 'tree':
                # For tree-based models (Random Forest)
                self.explainer = shap.TreeExplainer(self.model)
            elif explainer_type == 'linear':
                # For linear models (Logistic Regression)
                self.explainer = shap.LinearExplainer(self.model, background_sample)
            else:
                # For other models (SVM) - use kernel explainer
                self.explainer = shap.KernelExplainer(
                    self.model.predict_proba, 
                    background_sample
                )
            
            logger.info("Explainer created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create explainer: {e}")
            return False
    
    def explain_predictions(self, X_test, max_samples=100):
        """Generate SHAP values for test data."""
        
        if self.explainer is None:
            logger.error("Explainer not initialized")
            return None
        
        logger.info(f"Computing SHAP values for {min(len(X_test), max_samples)} samples...")
        
        # Convert sparse to dense
        from scipy.sparse import issparse
        if issparse(X_test):
            X_test = X_test.toarray()
        
        # Limit samples for efficiency
        X_explain = X_test[:max_samples]
        
        try:
            # Compute SHAP values
            self.shap_values = self.explainer.shap_values(X_explain)
            
            # For binary classification, get values for positive class
            if isinstance(self.shap_values, list):
                # KernelExplainer returns list [neg_class, pos_class]
                self.shap_values = self.shap_values[1]
            elif len(self.shap_values.shape) == 3:
                # TreeExplainer returns (n_samples, n_features, n_classes)
                self.shap_values = self.shap_values[:, :, 1]
            
            logger.info(f"SHAP values computed: {self.shap_values.shape}")
            return self.shap_values
            
        except Exception as e:
            logger.error(f"Failed to compute SHAP values: {e}")
            return None
    
    def plot_summary(self, X_test, output_path='shap_summary.png'):
        """Create SHAP summary plot."""
        
        if self.shap_values is None:
            logger.error("SHAP values not computed")
            return False
        
        try:
            import matplotlib.pyplot as plt
            
            logger.info("Creating SHAP summary plot...")
            
            from scipy.sparse import issparse
            if issparse(X_test):
                X_test = X_test.toarray()
            
            X_explain = X_test[:len(self.shap_values)]
            
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                self.shap_values, 
                X_explain,
                feature_names=self.feature_names,
                max_display=20,
                show=False
            )
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Summary plot saved to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create summary plot: {e}")
            return False
    
    def plot_feature_importance(self, output_path='feature_importance.png'):
        """Plot mean absolute SHAP values (feature importance)."""
        
        if self.shap_values is None:
            return False
        
        try:
            import matplotlib.pyplot as plt
            
            logger.info("Creating feature importance plot...")
            
            # Calculate mean absolute SHAP values
            mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
            
            # Get top 20 features
            top_indices = np.argsort(mean_abs_shap)[-20:][::-1]
            top_values = mean_abs_shap[top_indices]
            
            if self.feature_names:
                top_names = [self.feature_names[i] for i in top_indices]
            else:
                top_names = [f"Feature {i}" for i in top_indices]
            
            # Plot
            plt.figure(figsize=(10, 8))
            plt.barh(range(len(top_values)), top_values)
            plt.yticks(range(len(top_values)), top_names)
            plt.xlabel('Mean |SHAP value|')
            plt.title('Top 20 Most Important Features')
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Feature importance saved to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create importance plot: {e}")
            return False
    
    def explain_single_prediction(self, X_instance, true_label=None, pred_label=None):
        """Generate explanation for a single prediction."""
        
        if self.explainer is None:
            return None
        
        from scipy.sparse import issparse
        if issparse(X_instance):
            X_instance = X_instance.toarray()
        
        # Compute SHAP values for this instance
        shap_vals = self.explainer.shap_values(X_instance)
        
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        
        # Get top contributing features
        top_indices = np.argsort(np.abs(shap_vals[0]))[-10:][::-1]
        
        explanation = {
            'true_label': true_label,
            'predicted_label': pred_label,
            'top_features': []
        }
        
        for idx in top_indices:
            feature_name = self.feature_names[idx] if self.feature_names else f"Feature_{idx}"
            shap_value = shap_vals[0][idx]
            feature_value = X_instance[0][idx]
            
            explanation['top_features'].append({
                'feature': feature_name,
                'value': float(feature_value),
                'shap_value': float(shap_value),
                'impact': 'Increases suspicion' if shap_value > 0 else 'Decreases suspicion'
            })
        
        return explanation

# ---------------- GENERATE EXPLANATIONS FOR ALL MODELS ---------------- #

def generate_explanations(models_dir='models/', features_dir='features/', output_dir='explanations/'):
    """Generate SHAP explanations for all trained models."""
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    if not HAS_SHAP:
        logger.error("SHAP not installed. Cannot generate explanations.")
        return
    
    logger.info(f"\n{'='*70}")
    logger.info(f"GENERATING MODEL EXPLANATIONS")
    logger.info(f"{'='*70}\n")
    
    # Load data
    logger.info("Loading data...")
    import os
    X_test = load_npz(os.path.join(features_dir, 'classical_features.npz'))
    y_test = np.load(os.path.join(features_dir, 'labels.npy'))
    
    # Load feature names
    try:
        with open(os.path.join(features_dir, 'metadata.json'), 'r') as f:
            import json
            metadata = json.load(f)
            n_tfidf = metadata.get('n_features_tfidf', 0)
            linguistic_names = metadata.get('feature_names_linguistic', [])
            
            # Create generic names for TF-IDF features
            tfidf_names = [f"tfidf_{i}" for i in range(n_tfidf)]
            feature_names = tfidf_names + linguistic_names
            
            logger.info(f"Loaded {len(tfidf_names)} TF-IDF features and {len(linguistic_names)} linguistic features")
    except Exception as e:
        logger.warning(f"Could not load feature names: {e}")
        feature_names = None
    
    logger.info(f"Test data shape: {X_test.shape}")
    
    # Convert sparse matrix to dense for SHAP (COO matrices don't support indexing)
    from scipy.sparse import issparse
    if issparse(X_test):
        logger.info("Converting sparse matrix to dense array...")
        X_test = X_test.toarray()
    
    # Models to explain
    models_to_explain = {
        'logistic_regression': 'linear',
        'random_forest': 'tree',
    }
    
    for model_name, explainer_type in models_to_explain.items():
        logger.info(f"\n{'='*70}")
        logger.info(f"Explaining: {model_name.upper()}")
        logger.info(f"{'='*70}")
        
        try:
            # Load model
            model_path = os.path.join(models_dir, f'{model_name}.pkl')
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            
            logger.info(f"Loaded model from {model_path}")
            
            # Create explainer
            explainer = ModelExplainer(model, feature_names)
            
            # Use subset for background
            background = X_test[:500]
            explainer.create_explainer(background, explainer_type)
            
            # Compute SHAP values
            shap_values = explainer.explain_predictions(X_test, max_samples=50)
            
            if shap_values is not None:
                # Save plots
                explainer.plot_summary(
                    X_test, 
                    output_path=os.path.join(output_dir, f'{model_name}_shap_summary.png')
                )
                
                explainer.plot_feature_importance(
                    output_path=os.path.join(output_dir, f'{model_name}_feature_importance.png')
                )
                
                # Save SHAP values
                np.save(os.path.join(output_dir, f'{model_name}_shap_values.npy'), shap_values)
                
                logger.info(f"[SUCCESS] Explanations generated for {model_name}")
            
        except Exception as e:
            logger.error(f"Failed to explain {model_name}: {e}")
            continue
    
    logger.info(f"\n{'='*70}")
    logger.info(f"EXPLANATION GENERATION COMPLETE")
    logger.info(f"{'='*70}")
    logger.info(f"Outputs saved to: {output_dir}")
    logger.info(f"{'='*70}\n")

# ---------------- ARTICLE EXPLANATION GENERATOR ---------------- #

def explain_article(article_text, model, vectorizer, explainer, top_n=10):
    """Generate explanation for a single article."""
    
    # Vectorize article
    X = vectorizer.transform([article_text])
    
    # Get prediction
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0]
    
    # Get SHAP values
    from scipy.sparse import issparse
    if issparse(X):
        X = X.toarray()
    
    shap_vals = explainer.shap_values(X)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    
    # Get top features
    feature_names = vectorizer.get_feature_names_out()
    top_indices = np.argsort(np.abs(shap_vals[0]))[-top_n:][::-1]
    
    explanation = {
        'prediction': 'Suspicious' if prediction == 1 else 'Credible',
        'confidence': float(probability[prediction]),
        'top_indicators': []
    }
    
    for idx in top_indices:
        word = feature_names[idx]
        shap_value = shap_vals[0][idx]
        
        explanation['top_indicators'].append({
            'word': word,
            'impact': float(shap_value),
            'direction': 'suspicious' if shap_value > 0 else 'credible'
        })
    
    return explanation

# ---------------- MAIN ---------------- #

if __name__ == "__main__":
    import sys
    
    models_dir = sys.argv[1] if len(sys.argv) > 1 else 'models/'
    features_dir = sys.argv[2] if len(sys.argv) > 2 else 'features/'
    output_dir = sys.argv[3] if len(sys.argv) > 3 else 'explanations/'
    
    generate_explanations(models_dir, features_dir, output_dir)
    
    print(f"\n[SUCCESS] Explanations generated! Check {output_dir} for visualizations.")