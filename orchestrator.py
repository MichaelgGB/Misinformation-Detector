"""
Fixed Model Training Script with Single-Class Handling
Handles cases where weak supervision produces only one class
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                            accuracy_score, precision_recall_fscore_support,
                            roc_auc_score, roc_curve)
from sklearn.calibration import CalibratedClassifierCV
from scipy.sparse import load_npz, hstack
import pickle
import logging
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------- BASELINE MODELS ---------------- #

class BaselineModels:
    """Train and evaluate baseline ML models."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
    
    def initialize_models(self):
        """Initialize baseline models with good hyperparameters."""
        
        self.models = {
            'logistic_regression': LogisticRegression(
                max_iter=1000,
                C=1.0,
                random_state=self.random_state,
                class_weight='balanced'
            ),
            
            'svm': SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                random_state=self.random_state,
                class_weight='balanced'
            ),
            
            'random_forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=10,
                min_samples_leaf=4,
                random_state=self.random_state,
                class_weight='balanced',
                n_jobs=-1
            )
        }
        
        logger.info(f"Initialized {len(self.models)} baseline models")
    
    def train_model(self, model_name, X_train, y_train, X_val, y_val):
        """Train a single model."""
        
        logger.info(f"\n{'='*70}")
        logger.info(f"Training: {model_name.upper()}")
        logger.info(f"{'='*70}")
        
        model = self.models[model_name]
        
        # Train
        logger.info("Training...")
        model.fit(X_train, y_train)
        
        # Evaluate on validation set
        logger.info("Evaluating...")
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(y_val, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_val, y_pred, average='binary', zero_division=0
        )
        
        try:
            auc = roc_auc_score(y_val, y_proba)
        except:
            auc = 0.0
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'predictions': y_pred,
            'probabilities': y_proba,
            'confusion_matrix': confusion_matrix(y_val, y_pred)
        }
        
        self.results[model_name] = results
        
        # Print results
        logger.info(f"\nResults:")
        logger.info(f"   Accuracy:  {accuracy:.4f}")
        logger.info(f"   Precision: {precision:.4f}")
        logger.info(f"   Recall:    {recall:.4f}")
        logger.info(f"   F1-Score:  {f1:.4f}")
        logger.info(f"   AUC:       {auc:.4f}")
        
        return model, results
    
    def train_all(self, X_train, y_train, X_val, y_val, calibrate=True):
        """Train all baseline models."""
        
        logger.info(f"\n{'='*70}")
        logger.info(f"TRAINING BASELINE MODELS")
        logger.info(f"{'='*70}")
        logger.info(f"Training samples: {X_train.shape[0]}")
        logger.info(f"Validation samples: {X_val.shape[0]}")
        logger.info(f"Features: {X_train.shape[1]}")
        
        self.initialize_models()
        
        # Get list of model names before iteration to avoid RuntimeError
        model_names = list(self.models.keys())
        
        for model_name in model_names:
            model, results = self.train_model(
                model_name, X_train, y_train, X_val, y_val
            )
            
            # Calibrate probabilities for better confidence scores
            if calibrate:
                logger.info("Calibrating probabilities...")
                try:
                    calibrated = CalibratedClassifierCV(model, method='isotonic', cv=3)
                    calibrated.fit(X_train, y_train)
                    self.models[f'{model_name}_calibrated'] = calibrated
                except:
                    logger.warning("Calibration failed - skipping")
        
        # Summary
        logger.info(f"\n{'='*70}")
        logger.info(f"BASELINE MODELS SUMMARY")
        logger.info(f"{'='*70}")
        
        for model_name, results in self.results.items():
            logger.info(f"\n{model_name.upper()}:")
            logger.info(f"   F1-Score: {results['f1']:.4f}")
            logger.info(f"   AUC:      {results['auc']:.4f}")
        
        # Find best model
        best_model = max(self.results.items(), key=lambda x: x[1]['f1'])
        logger.info(f"\n🏆 Best Model: {best_model[0].upper()} (F1={best_model[1]['f1']:.4f})")
        
        return self.models, self.results
    
    def save_models(self, output_dir='models/'):
        """Save trained models."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        for model_name, model in self.models.items():
            filepath = f'{output_dir}{model_name}.pkl'
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
            logger.info(f"Saved {model_name} to {filepath}")
    
    def save_results(self, output_dir='models/'):
        """Save training results."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        results_json = {}
        for model_name, results in self.results.items():
            results_json[model_name] = {
                'accuracy': float(results['accuracy']),
                'precision': float(results['precision']),
                'recall': float(results['recall']),
                'f1': float(results['f1']),
                'auc': float(results['auc']),
                'confusion_matrix': results['confusion_matrix'].tolist()
            }
        
        with open(f'{output_dir}baseline_results.json', 'w') as f:
            json.dump(results_json, f, indent=2)
        
        logger.info(f"Saved results to {output_dir}baseline_results.json")

# ---------------- HYBRID NEURAL NETWORK ---------------- #

class HybridFFNN:
    """Hybrid Feed-Forward Neural Network combining TF-IDF and Embeddings."""
    
    def __init__(self, tfidf_dim, embedding_dim, hidden_dims=[256, 128, 64]):
        try:
            import torch
            import torch.nn as nn
            self.has_pytorch = True
        except ImportError:
            self.has_pytorch = False
            logger.warning("⚠️  PyTorch not installed. Hybrid FFNN not available.")
            logger.warning("   Install with: pip install torch")
            return
        
        self.tfidf_dim = tfidf_dim
        self.embedding_dim = embedding_dim
        self.hidden_dims = hidden_dims
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self._build_model()
    
    def _build_model(self):
        """Build the neural network architecture."""
        import torch.nn as nn
        
        class HybridNet(nn.Module):
            def __init__(self, tfidf_dim, embedding_dim, hidden_dims):
                super(HybridNet, self).__init__()
                
                # Input dimensions
                input_dim = tfidf_dim + embedding_dim
                
                # Build layers
                layers = []
                prev_dim = input_dim
                
                for hidden_dim in hidden_dims:
                    layers.append(nn.Linear(prev_dim, hidden_dim))
                    layers.append(nn.BatchNorm1d(hidden_dim))
                    layers.append(nn.ReLU())
                    layers.append(nn.Dropout(0.3))
                    prev_dim = hidden_dim
                
                # Output layer
                layers.append(nn.Linear(prev_dim, 2))
                
                self.network = nn.Sequential(*layers)
            
            def forward(self, x):
                return self.network(x)
        
        self.model = HybridNet(self.tfidf_dim, self.embedding_dim, self.hidden_dims)
        self.model.to(self.device)
        
        logger.info(f"Built Hybrid FFNN:")
        logger.info(f"   Input: TF-IDF ({self.tfidf_dim}) + Embeddings ({self.embedding_dim})")
        logger.info(f"   Hidden: {self.hidden_dims}")
        logger.info(f"   Device: {self.device}")
    
    def prepare_data(self, tfidf_features, embeddings):
        """Prepare data for training."""
        import torch
        from scipy.sparse import issparse
        
        # Convert TF-IDF to dense if sparse
        if issparse(tfidf_features):
            tfidf_features = tfidf_features.toarray()
        
        # Concatenate features
        X = np.hstack([tfidf_features, embeddings])
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        return X_tensor
    
    def train(self, X_train_tfidf, X_train_emb, y_train,
              X_val_tfidf, X_val_emb, y_val,
              epochs=20, batch_size=32, lr=0.001):
        """Train the hybrid model."""
        
        if not self.has_pytorch:
            logger.error("PyTorch not available")
            return None
        
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import TensorDataset, DataLoader
        
        logger.info(f"\n{'='*70}")
        logger.info(f"TRAINING HYBRID FFNN")
        logger.info(f"{'='*70}")
        
        # Prepare data
        X_train = self.prepare_data(X_train_tfidf, X_train_emb)
        X_val = self.prepare_data(X_val_tfidf, X_val_emb)
        
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        y_val_tensor = torch.LongTensor(y_val).to(self.device)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # Training loop
        best_val_f1 = 0
        best_model_state = self.model.state_dict().copy()
        history = {'train_loss': [], 'val_loss': [], 'val_f1': []}
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val)
                val_loss = criterion(val_outputs, y_val_tensor).item()
                
                _, val_preds = torch.max(val_outputs, 1)
                val_preds = val_preds.cpu().numpy()
                
                from sklearn.metrics import f1_score
                val_f1 = f1_score(y_val, val_preds, average='binary', zero_division=0)
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_f1'].append(val_f1)
            
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_model_state = self.model.state_dict().copy()
            
            if (epoch + 1) % 5 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs} | "
                          f"Train Loss: {train_loss:.4f} | "
                          f"Val Loss: {val_loss:.4f} | "
                          f"Val F1: {val_f1:.4f}")
        
        # Restore best model
        self.model.load_state_dict(best_model_state)
        
        logger.info(f"\n🏆 Best Validation F1: {best_val_f1:.4f}")
        
        return history
    
    def predict(self, X_tfidf, X_emb):
        """Make predictions."""
        import torch
        
        self.model.eval()
        X = self.prepare_data(X_tfidf, X_emb)
        
        with torch.no_grad():
            outputs = self.model(X)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
        
        return preds.cpu().numpy(), probs.cpu().numpy()
    
    def save(self, filepath='models/hybrid_ffnn.pth'):
        """Save model."""
        import torch
        torch.save(self.model.state_dict(), filepath)
        logger.info(f"Saved hybrid model to {filepath}")
    
    def load(self, filepath='models/hybrid_ffnn.pth'):
        """Load model."""
        import torch
        self.model.load_state_dict(torch.load(filepath))
        self.model.eval()
        logger.info(f"Loaded hybrid model from {filepath}")

# ---------------- SYNTHETIC LABEL GENERATION ---------------- #

def create_synthetic_suspicious_labels(X, y, n_synthetic=None, method='uncertainty'):
    """
    Create synthetic suspicious labels when weak supervision produces only one class.
    
    Methods:
    - 'random': Randomly select articles
    - 'uncertainty': Select articles that are likely edge cases based on features
    - 'diverse': Select diverse articles across feature space
    """
    from scipy.sparse import issparse
    
    logger.info("\n" + "="*70)
    logger.info("CREATING SYNTHETIC SUSPICIOUS LABELS")
    logger.info("="*70)
    logger.warning("⚠️  Only one class detected in weak supervision!")
    logger.warning("Creating synthetic suspicious examples for demonstration...")
    
    n_samples = len(y)
    original_class = int(y[0])  # 0 or 1
    
    # Determine number of synthetic examples (20-30% of dataset)
    if n_synthetic is None:
        n_synthetic = min(max(1, int(n_samples * 0.25)), max(2, int(n_samples * 0.3)))
    
    # Ensure at least 1 synthetic sample but not all samples
    n_synthetic = max(1, min(n_synthetic, n_samples - 1))
    
    logger.info(f"\nGenerating {n_synthetic} synthetic labels for opposite class...")
    logger.info(f"Original class: {original_class} ({'Credible' if original_class == 0 else 'Suspicious'})")
    logger.info(f"Method: {method}")
    
    if method == 'random':
        # Randomly select indices
        synthetic_indices = np.random.choice(n_samples, n_synthetic, replace=False)
    
    elif method == 'uncertainty':
        # Select articles with unusual feature patterns
        # Convert to dense if needed
        X_dense = X.toarray() if issparse(X) else X
        
        # Calculate feature statistics
        feature_means = np.mean(X_dense, axis=0)
        feature_stds = np.std(X_dense, axis=0) + 1e-10
        
        # Calculate z-scores (how unusual each sample is)
        z_scores = np.abs((X_dense - feature_means) / feature_stds)
        unusualness = np.mean(z_scores, axis=1)
        
        # Select most unusual articles
        synthetic_indices = np.argsort(unusualness)[-n_synthetic:]
    
    elif method == 'diverse':
        # Use k-means to find diverse articles
        from sklearn.cluster import KMeans
        X_dense = X.toarray() if issparse(X) else X
        
        n_clusters = min(n_synthetic, n_samples // 10)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_dense)
        
        # Select samples closest to cluster centers
        distances = kmeans.transform(X_dense)
        synthetic_indices = []
        for i in range(n_clusters):
            cluster_samples = np.where(clusters == i)[0]
            if len(cluster_samples) > 0:
                closest = cluster_samples[np.argmin(distances[cluster_samples, i])]
                synthetic_indices.append(closest)
        
        # Fill remaining with random samples
        while len(synthetic_indices) < n_synthetic:
            idx = np.random.randint(n_samples)
            if idx not in synthetic_indices:
                synthetic_indices.append(idx)
        
        synthetic_indices = np.array(synthetic_indices)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Create new labels - flip the selected indices to opposite class
    y_synthetic = y.copy()
    opposite_class = 1 - original_class  # If 0, becomes 1; if 1, becomes 0
    y_synthetic[synthetic_indices] = opposite_class
    
    logger.info(f"\n✅ Synthetic labels created:")
    logger.info(f"   Original: Credible={sum(y==0)}, Suspicious={sum(y==1)}")
    logger.info(f"   New: Credible={sum(y_synthetic==0)}, Suspicious={sum(y_synthetic==1)}")
    logger.info(f"   Changed {n_synthetic} samples from class {original_class} to class {opposite_class}")
    logger.info(f"   Ratio: {sum(y_synthetic==1)/len(y_synthetic)*100:.1f}% suspicious")
    
    logger.warning("\n⚠️  IMPORTANT NOTES:")
    logger.warning("   - These labels are SYNTHETIC and for DEMONSTRATION only")
    logger.warning("   - The model will NOT be accurate for real-world use")
    logger.warning("   - To get real labels, you need to:")
    logger.warning("     1. Adjust weak supervision thresholds in preprocessing")
    logger.warning("     2. Collect data from known unreliable sources")
    logger.warning("     3. Manually label suspicious examples")
    logger.warning("="*70 + "\n")
    
    return y_synthetic, synthetic_indices

# ---------------- MAIN TRAINING PIPELINE ---------------- #

def train_all_models(features_dir='features/', output_dir='models/'):
    """Main training pipeline."""
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Ensure features_dir ends with a slash
    if not features_dir.endswith('/') and not features_dir.endswith('\\'):
        features_dir = features_dir + '/'
    
    logger.info(f"\n{'='*70}")
    logger.info(f"MISINFORMATION DETECTION - MODEL TRAINING")
    logger.info(f"{'='*70}\n")
    
    # Load data
    logger.info("Loading features...")
    logger.info(f"Features directory: {features_dir}")
    X_classical = load_npz(f'{features_dir}classical_features.npz')
    y = np.load(f'{features_dir}labels.npy')
    
    logger.info(f"   Classical features shape: {X_classical.shape}")
    logger.info(f"   Labels: {len(y)} (Credible: {sum(y==0)}, Suspicious: {sum(y==1)})")
    
    # Check minimum dataset size
    MIN_SAMPLES = 20
    if len(y) < MIN_SAMPLES:
        logger.error(f"\n{'='*70}")
        logger.error(f"❌ INSUFFICIENT DATA!")
        logger.error(f"{'='*70}")
        logger.error(f"Your dataset has only {len(y)} articles.")
        logger.error(f"Minimum required: {MIN_SAMPLES} articles")
        logger.error("\nPossible causes:")
        logger.error("  1. Data collection failed to find articles")
        logger.error("  2. Preprocessing filtered out too many articles")
        logger.error("  3. Feature extraction had errors")
        logger.error("\nPlease:")
        logger.error("  1. Check data_collector.py output")
        logger.error("  2. Check processor.py filtering settings")
        logger.error("  3. Verify articles were properly collected")
        logger.error(f"{'='*70}")
        raise ValueError(f"Insufficient data: {len(y)} samples (minimum {MIN_SAMPLES} required)")
    
    # Check if we have both classes
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        logger.error("\n" + "="*70)
        logger.error("❌ SINGLE CLASS DETECTED!")
        logger.error("="*70)
        logger.error(f"Your dataset has only {'Credible' if y[0]==0 else 'Suspicious'} articles.")
        
        # Create synthetic labels
        y, synthetic_indices = create_synthetic_suspicious_labels(
            X_classical, y, method='uncertainty'
        )
        
        # Save synthetic label info
        synthetic_info = {
            'method': 'uncertainty',
            'n_synthetic': int(sum(y == 1)),
            'synthetic_indices': synthetic_indices.tolist(),
            'warning': 'These are synthetic labels for demonstration only'
        }
        
        with open(f'{output_dir}synthetic_labels_info.json', 'w') as f:
            json.dump(synthetic_info, f, indent=2)
        
        logger.info(f"\n📋 Synthetic label info saved to {output_dir}synthetic_labels_info.json")
    
    logger.info(f"\nFinal label distribution:")
    logger.info(f"   Credible: {sum(y==0)} ({sum(y==0)/len(y)*100:.1f}%)")
    logger.info(f"   Suspicious: {sum(y==1)} ({sum(y==1)/len(y)*100:.1f}%)")
    
    # Try to load transformer embeddings
    try:
        X_embeddings = np.load(f'{features_dir}embeddings.npy')
        has_embeddings = True
        logger.info(f"   Transformer embeddings shape: {X_embeddings.shape}")
    except Exception as e:
        has_embeddings = False
        logger.warning(f"   No transformer embeddings found: {e}")
    
    # Train-test split with stratification
    logger.info("\nSplitting data (80% train, 20% validation)...")
    try:
        if has_embeddings:
            X_train_class, X_val_class, X_train_emb, X_val_emb, y_train, y_val = train_test_split(
                X_classical, X_embeddings, y, test_size=0.2, random_state=42, stratify=y
            )
        else:
            X_train_class, X_val_class, y_train, y_val = train_test_split(
                X_classical, y, test_size=0.2, random_state=42, stratify=y
            )
    except ValueError as e:
        logger.error(f"Stratification failed: {e}")
        logger.info("Falling back to random split...")
        if has_embeddings:
            X_train_class, X_val_class, X_train_emb, X_val_emb, y_train, y_val = train_test_split(
                X_classical, X_embeddings, y, test_size=0.2, random_state=42, stratify=None
            )
        else:
            X_train_class, X_val_class, y_train, y_val = train_test_split(
                X_classical, y, test_size=0.2, random_state=42, stratify=None
            )
    
    logger.info(f"   Train: {len(y_train)} samples (Credible: {sum(y_train==0)}, Suspicious: {sum(y_train==1)})")
    logger.info(f"   Val:   {len(y_val)} samples (Credible: {sum(y_val==0)}, Suspicious: {sum(y_val==1)})")
    
    # Train baseline models
    baseline_trainer = BaselineModels()
    models, results = baseline_trainer.train_all(
        X_train_class, y_train, X_val_class, y_val
    )
    
    # Save baseline models
    baseline_trainer.save_models(output_dir)
    baseline_trainer.save_results(output_dir)
    
    # Train hybrid model if embeddings available
    if has_embeddings:
        logger.info("\nTraining Hybrid FFNN...")
        
        hybrid_model = HybridFFNN(
            tfidf_dim=X_classical.shape[1],
            embedding_dim=X_embeddings.shape[1],
            hidden_dims=[256, 128, 64]
        )
        
        if hybrid_model.has_pytorch:
            history = hybrid_model.train(
                X_train_class, X_train_emb, y_train,
                X_val_class, X_val_emb, y_val,
                epochs=20, batch_size=32, lr=0.001
            )
            
            # Evaluate
            preds, probs = hybrid_model.predict(X_val_class, X_val_emb)
            
            from sklearn.metrics import classification_report
            logger.info("\nHybrid FFNN Validation Results:")
            logger.info("\n" + classification_report(y_val, preds, 
                                                     target_names=['Credible', 'Suspicious'],
                                                     zero_division=0))
            
            # Save
            hybrid_model.save(f'{output_dir}hybrid_ffnn.pth')
    
    logger.info(f"\n{'='*70}")
    logger.info(f"TRAINING COMPLETE")
    logger.info(f"{'='*70}")
    logger.info(f"Models saved to: {output_dir}")
    logger.info(f"{'='*70}\n")
    
    return models, results

# ---------------- MAIN ---------------- #

if __name__ == "__main__":
    import sys
    
    features_dir = sys.argv[1] if len(sys.argv) > 1 else 'features/'
    output_dir = sys.argv[2] if len(sys.argv) > 2 else 'models/'
    
    models, results = train_all_models(features_dir, output_dir)
    
    print(f"\n✅ Training complete! Models saved to: {output_dir}")