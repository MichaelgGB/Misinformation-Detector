"""
Model Training: Baseline Models + Hybrid Neural Network
Stage 3 of the pipeline
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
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
            
            'svm': LinearSVC(
                C=1.0,
                max_iter=2000,
                random_state=self.random_state,
                class_weight='balanced',
                dual=True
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
        import time
        
        logger.info(f"\n{'='*70}")
        logger.info(f"🚀 Training: {model_name.upper()}")
        logger.info(f"   Train samples: {len(y_train):,} | Val samples: {len(y_val):,}")
        logger.info(f"   Features: {X_train.shape[1]:,}")
        logger.info(f"{'='*70}")
        
        model = self.models[model_name]
        
        # Train
        logger.info("⏳ Training in progress...")
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        logger.info(f"✅ Training done ({train_time:.1f}s)")
        
        # Evaluate on validation set
        logger.info("📈 Evaluating...")
        y_pred = model.predict(X_val)
        
        # Handle models without predict_proba (like LinearSVC)
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_val)[:, 1]
        elif hasattr(model, 'decision_function'):
            # Use decision function and convert to pseudo-probabilities
            y_scores = model.decision_function(X_val)
            y_proba = 1 / (1 + np.exp(-y_scores))  # Sigmoid
        else:
            y_proba = y_pred.astype(float)
        
        # Metrics
        accuracy = accuracy_score(y_val, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_val, y_pred, average='binary'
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
        total_models = len(model_names)
        
        import time
        training_start = time.time()
        
        for idx, model_name in enumerate(model_names, 1):
            logger.info(f"\n📊 Progress: Training model {idx}/{total_models}")
            model_start = time.time()
            
            model, results = self.train_model(
                model_name, X_train, y_train, X_val, y_val
            )
            
            model_time = time.time() - model_start
            logger.info(f"⏱️  {model_name} completed in {model_time:.1f} seconds")
            
            # Calibrate probabilities for better confidence scores
            if calibrate:
                logger.info("Calibrating probabilities...")
                try:
                    calibrated = CalibratedClassifierCV(model, method='isotonic', cv=3)
                    calibrated.fit(X_train, y_train)
                    self.models[f'{model_name}_calibrated'] = calibrated
                except:
                    logger.warning("Calibration failed - skipping")
        
        total_time = time.time() - training_start
        logger.info(f"\n✅ All {total_models} models trained in {total_time:.1f} seconds ({total_time/60:.1f} min)")
        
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
            logger.warning("[WARNING] PyTorch not installed. Hybrid FFNN not available.")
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
        best_model_state = self.model.state_dict().copy()  # Initialize with current state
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

# ---------------- MAIN TRAINING PIPELINE ---------------- #

def train_all_models(features_dir='features/', output_dir='models/'):
    """Main training pipeline."""
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"\n{'='*70}")
    logger.info(f"MISINFORMATION DETECTION - MODEL TRAINING")
    logger.info(f"{'='*70}\n")
    
    # Load data
    logger.info("Loading features...")
    X_classical = load_npz(f'{features_dir}/classical_features.npz')
    y = np.load(f'{features_dir}/labels.npy')
    
    logger.info(f"   Classical features shape: {X_classical.shape}")
    logger.info(f"   Labels: {len(y)} (Credible: {sum(y==0)}, Suspicious: {sum(y==1)})")
    
    # Check if we have both classes
    if len(np.unique(y)) < 2:
        logger.error("\n" + "="*70)
        logger.error("ERROR: Cannot train classifier - only one class present!")
        logger.error("="*70)
        logger.error(f"Your dataset has only {'Credible' if y[0]==0 else 'Suspicious'} articles.")
        logger.error("\nTo fix this, you need to:")
        logger.error("1. Adjust weak supervision thresholds in preprocessing.py")
        logger.error("2. Collect more diverse data sources (including tabloids, blogs)")
        logger.error("3. Manually label some examples as suspicious")
        logger.error("4. Create synthetic suspicious examples")
        logger.error("\nFor now, creating a dummy dataset for demonstration...")
        
        # Create some synthetic suspicious examples for demonstration
        n_synthetic = min(20, len(y) // 4)
        synthetic_indices = np.random.choice(len(y), n_synthetic, replace=False)
        y[synthetic_indices] = 1
        
        logger.info(f"\nCreated {n_synthetic} synthetic suspicious examples")
        logger.info(f"New distribution: Credible: {sum(y==0)}, Suspicious: {sum(y==1)}")
        logger.warning("\n[NOTE] These are randomly assigned for demo purposes only!")
        logger.warning("The model won't be accurate without real suspicious examples.\n")
    
    logger.info(f"   Labels: {len(y)} (Credible: {sum(y==0)}, Suspicious: {sum(y==1)})")
    
    # Try to load transformer embeddings
    try:
        X_embeddings = np.load(f'{features_dir}embeddings.npy')
        has_embeddings = True
        logger.info(f"   Transformer embeddings shape: {X_embeddings.shape}")
    except:
        has_embeddings = False
        logger.warning("   No transformer embeddings found")
    
    # Train-test split
    logger.info("\nSplitting data (80% train, 20% validation)...")
    if has_embeddings:
        X_train_class, X_val_class, X_train_emb, X_val_emb, y_train, y_val = train_test_split(
            X_classical, X_embeddings, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        X_train_class, X_val_class, y_train, y_val = train_test_split(
            X_classical, y, test_size=0.2, random_state=42, stratify=y
        )
    
    logger.info(f"   Train: {len(y_train)} samples")
    logger.info(f"   Val:   {len(y_val)} samples")
    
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
                                                     target_names=['Credible', 'Suspicious']))
            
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
    
    print(f"\n[SUCCESS] Training complete! Models saved to: {output_dir}")