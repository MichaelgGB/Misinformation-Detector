"""
Complete Pipeline Orchestrator for Misinformation Detection System
Runs end-to-end pipeline from data collection to model training
Production-ready with comprehensive error handling
"""

import subprocess
import sys
import os
import shutil
import glob
import logging
from datetime import datetime
import json
import time

# Fix Windows encoding
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Setup logging
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = f"{log_dir}/pipeline_{session_id}.log"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# ==================== PIPELINE ORCHESTRATOR ====================

class PipelineOrchestrator:
    """Orchestrates the complete ML pipeline."""
    
    def __init__(self, session_id=None, cleanup=True):
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.cleanup = cleanup
        self.artifacts = {
            'collected_data': None,
            'preprocessed_data': None,
            'features_dir': None,
            'models_dir': 'models/',
            'explanations_dir': 'explanations/'
        }
        self.start_time = None
        self.end_time = None
        
        logger.info(f"{'='*70}")
        logger.info(f"PIPELINE SESSION: {self.session_id}")
        logger.info(f"{'='*70}")
    
    def run_command(self, command, description):
        """Run a command and handle errors."""
        logger.info(f"\n{'='*70}")
        logger.info(f"STAGE: {description}")
        logger.info(f"{'='*70}")
        logger.info(f"Command: {' '.join(command)}")
        logger.info(f"Starting at: {datetime.now().strftime('%H:%M:%S')}")
        
        try:
            stage_start = time.time()
            
            # Run the command
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace'
            )
            
            # Log output
            if result.stdout:
                logger.info(f"\nOutput:\n{result.stdout}")
            
            stage_duration = time.time() - stage_start
            logger.info(f"\n[SUCCESS] {description} completed successfully!")
            logger.info(f"Duration: {stage_duration:.1f} seconds")
            
            return True, result.stdout
            
        except subprocess.CalledProcessError as e:
            logger.error(f"\n[FAILED] {description} failed!")
            logger.error(f"Error code: {e.returncode}")
            if e.stdout:
                logger.error(f"Output:\n{e.stdout}")
            if e.stderr:
                logger.error(f"Error:\n{e.stderr}")
            return False, None
        except Exception as e:
            logger.error(f"\n[ERROR] Unexpected error in {description}: {e}")
            return False, None
    
    def stage_1_data_collection(self):
        """Stage 1: Collect news articles or use existing dataset."""
        logger.info("\n" + "[*]"*35)
        logger.info("STAGE 1: DATA COLLECTION")
        logger.info("[*]"*35)
        
        # First, check if we already have a recent dataset
        csv_files = glob.glob("kenyan_news_dataset_*.csv")
        
        if csv_files:
            # Get the most recent one
            latest_file = max(csv_files, key=os.path.getctime)
            
            # Check if it's recent (less than 1 hour old)
            file_age = time.time() - os.path.getctime(latest_file)
            hours_old = file_age / 3600
            
            logger.info(f"[FILE] Found existing dataset: {latest_file}")
            logger.info(f"   Age: {hours_old:.1f} hours old")
            
            # If recent, ask to use it
            if hours_old < 1:
                logger.info("\n[INFO] Recent dataset found. Skip collection? (recommended)")
                logger.info("   Using existing dataset...")
                self.artifacts['collected_data'] = latest_file
                
                # Log statistics
                import pandas as pd
                df = pd.read_csv(self.artifacts['collected_data'])
                logger.info(f"\n   Total articles: {len(df)}")
                logger.info(f"   Sources: {df['source_name'].nunique()}")
                logger.info(f"   Total words: {df['word_count'].sum():,}")
                
                if len(df) < 10:
                    logger.error(f"\n[ERROR] Dataset too small ({len(df)} articles)")
                    logger.error("   Need at least 10 articles for training")
                    logger.error("   Run: python data_collection.py")
                    return False
                
                return True
        
        # No recent dataset, run collection
        logger.info("No recent dataset found. Running data collection...")
        logger.info("[INFO] This may take 10-30 minutes depending on RSS feed responses...")
        logger.info("💡 TIP: Press Ctrl+C to interrupt and use existing data\n")
        
        # Run data collection
        success, output = self.run_command(
            [sys.executable, 'data_collection.py'],
            "Data Collection"
        )
        
        if not success:
            # Check if we have any dataset file we can use
            csv_files = glob.glob("kenyan_news_dataset_*.csv")
            if csv_files:
                logger.warning("\n[WARNING] Collection failed but found existing dataset")
                latest_file = max(csv_files, key=os.path.getctime)
                logger.info(f"[FILE] Using: {latest_file}")
                self.artifacts['collected_data'] = latest_file
                return True
            return False
        
        # Find the newly created dataset file
        csv_files = glob.glob("kenyan_news_dataset_*.csv")
        
        if csv_files:
            latest_file = max(csv_files, key=os.path.getctime)
            self.artifacts['collected_data'] = latest_file
            logger.info(f"[FILE] Using dataset: {self.artifacts['collected_data']}")
            
            # Log statistics
            import pandas as pd
            df = pd.read_csv(self.artifacts['collected_data'])
            logger.info(f"   Total articles: {len(df)}")
            logger.info(f"   Sources: {df['source_name'].nunique()}")
            logger.info(f"   Total words: {df['word_count'].sum():,}")
            
            if len(df) < 10:
                logger.error(f"\n[ERROR] Dataset too small ({len(df)} articles)")
                logger.error("   Need at least 10 articles for training")
                return False
            
            return True
        else:
            logger.error("[ERROR] No dataset file found!")
            return False
    
    def stage_2_preprocessing(self):
        """Stage 2: Preprocess data and apply weak supervision."""
        logger.info("\n" + "[*]"*35)
        logger.info("STAGE 2: PREPROCESSING & LABELING")
        logger.info("[*]"*35)
        
        if not self.artifacts['collected_data']:
            logger.error("[ERROR] No collected data available!")
            return False
        
        # Get list of preprocessed files before running
        existing_files = set(glob.glob("preprocessed_data_*.csv"))
        
        success, output = self.run_command(
            [sys.executable, 'preprocessing.py', self.artifacts['collected_data']],
            "Preprocessing & Weak Supervision"
        )
        
        if not success:
            return False
        
        # Get new files after running
        current_files = set(glob.glob("preprocessed_data_*.csv"))
        new_files = current_files - existing_files
        
        if new_files:
            # Use the newly created file
            self.artifacts['preprocessed_data'] = list(new_files)[0]
            logger.info(f"[FILE] Preprocessed data: {self.artifacts['preprocessed_data']}")
        else:
            # Fallback: get the most recent one
            preprocessed_files = list(current_files)
            if preprocessed_files:
                self.artifacts['preprocessed_data'] = max(preprocessed_files, key=os.path.getctime)
                logger.info(f"[FILE] Preprocessed data: {self.artifacts['preprocessed_data']}")
            else:
                logger.error("[ERROR] No preprocessed data file found!")
                logger.error("   Check if preprocessing.py completed successfully")
                return False
        
        # Log statistics
        try:
            import pandas as pd
            df = pd.read_csv(self.artifacts['preprocessed_data'])
            logger.info(f"   Articles after preprocessing: {len(df)}")
            if 'weak_label' in df.columns:
                credible = (df['weak_label']==0).sum()
                suspicious = (df['weak_label']==1).sum()
                logger.info(f"   Credible: {credible}")
                logger.info(f"   Suspicious: {suspicious}")
        except Exception as e:
            logger.warning(f"Could not read preprocessed file: {e}")
        
        return True
    
    def stage_3_feature_engineering(self, use_transformers=True):
        """Stage 3: Extract features."""
        logger.info("\n" + "[*]"*35)
        logger.info("STAGE 3: FEATURE ENGINEERING")
        logger.info("[*]"*35)
        
        if not self.artifacts['preprocessed_data']:
            logger.error("[ERROR] No preprocessed data available!")
            return False
        
        # Get list of feature directories before running
        existing_dirs = set(glob.glob("features_*"))
        
        command = [sys.executable, 'feature_engineering.py', self.artifacts['preprocessed_data']]
        if not use_transformers:
            command.append('--no-transformers')
        
        success, output = self.run_command(
            command,
            "Feature Engineering"
        )
        
        if not success:
            return False
        
        # Get new directories after running
        current_dirs = set(glob.glob("features_*"))
        new_dirs = current_dirs - existing_dirs
        
        if new_dirs:
            # Use the newly created directory
            self.artifacts['features_dir'] = list(new_dirs)[0]
            logger.info(f"📁 Features directory: {self.artifacts['features_dir']}")
        else:
            # Fallback: get the most recent one
            feature_dirs = list(current_dirs)
            if feature_dirs:
                self.artifacts['features_dir'] = max(feature_dirs, key=os.path.getctime)
                logger.info(f"[DIR] Features directory: {self.artifacts['features_dir']}")
            else:
                logger.error("[ERROR] No features directory found!")
                logger.error("   Check if feature_engineering.py completed successfully")
                return False
        
        # Log feature info
        metadata_file = os.path.join(self.artifacts['features_dir'], 'metadata.json')
        if os.path.exists(metadata_file):
            try:
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    logger.info(f"   Samples: {metadata.get('n_samples', 'N/A')}")
                    logger.info(f"   TF-IDF features: {metadata.get('n_features_tfidf', 'N/A')}")
                    logger.info(f"   Linguistic features: {metadata.get('n_features_linguistic', 'N/A')}")
                    logger.info(f"   Has transformers: {metadata.get('has_transformers', False)}")
            except Exception as e:
                logger.warning(f"Could not read metadata: {e}")
        
        return True
    
    def stage_4_model_training(self):
        """Stage 4: Train models."""
        logger.info("\n" + "[*]"*35)
        logger.info("STAGE 4: MODEL TRAINING")
        logger.info("[*]"*35)
        
        if not self.artifacts['features_dir']:
            logger.error("[ERROR] No features directory available!")
            return False
        
        success, output = self.run_command(
            [sys.executable, 'model_training.py', self.artifacts['features_dir']],
            "Model Training"
        )
        
        if not success:
            return False
        
        # Verify models were created
        model_files = glob.glob('models/*.pkl')
        if model_files:
            logger.info(f"📦 Models trained: {len(model_files)}")
            for model_file in model_files:
                logger.info(f"   - {os.path.basename(model_file)}")
            return True
        else:
            logger.error("[ERROR] No model files found!")
            return False
    
    def stage_5_explainability(self):
        """Stage 5: Generate SHAP explanations (optional)."""
        logger.info("\n" + "[*]"*35)
        logger.info("STAGE 5: EXPLAINABILITY (OPTIONAL)")
        logger.info("[*]"*35)
        
        if not self.artifacts['features_dir']:
            logger.error("[ERROR] No features directory available!")
            return None
        
        # Check if SHAP is installed
        try:
            import shap
        except ImportError:
            logger.warning("[WARNING] SHAP not installed. Skipping explainability stage.")
            logger.info("   Install with: pip install shap")
            return True  # Not critical, return True to continue
        
        success, output = self.run_command(
            [sys.executable, 'explainability.py', 'models/', self.artifacts['features_dir']],
            "SHAP Explainability"
        )
        
        if success:
            explanation_files = glob.glob('explanations/*.png')
            logger.info(f"[INFO] Explanations generated: {len(explanation_files)}")
        else:
            logger.warning("[WARNING] Explainability stage failed, but continuing...")
        
        return True  # Non-critical, don't fail pipeline
    
    def cleanup_artifacts(self):
        """Clean up intermediate files after successful pipeline run."""
        logger.info("\n" + "[*]"*35)
        logger.info("CLEANUP: REMOVING INTERMEDIATE FILES")
        logger.info("[*]"*35)
        
        if not self.cleanup:
            logger.info("⏭️  Cleanup disabled. Keeping all intermediate files.")
            return
        
        files_to_delete = []
        dirs_to_delete = []
        
        # Delete the timestamped dataset (data is safe in database)
        if self.artifacts['collected_data'] and os.path.exists(self.artifacts['collected_data']):
            # Only delete if it's a timestamped file
            if 'kenyan_news_dataset_' in self.artifacts['collected_data']:
                files_to_delete.append(self.artifacts['collected_data'])
        
        # Preprocessed data
        if self.artifacts['preprocessed_data'] and os.path.exists(self.artifacts['preprocessed_data']):
            files_to_delete.append(self.artifacts['preprocessed_data'])
        
        # Features directory
        if self.artifacts['features_dir'] and os.path.exists(self.artifacts['features_dir']):
            dirs_to_delete.append(self.artifacts['features_dir'])
        
        # Delete files
        for file_path in files_to_delete:
            try:
                os.remove(file_path)
                logger.info(f"🗑️  Deleted: {file_path}")
            except Exception as e:
                logger.warning(f"[WARNING] Could not delete {file_path}: {e}")
        
        # Delete directories
        for dir_path in dirs_to_delete:
            try:
                shutil.rmtree(dir_path)
                logger.info(f"🗑️  Deleted directory: {dir_path}")
            except Exception as e:
                logger.warning(f"[WARNING] Could not delete {dir_path}: {e}")
        
        logger.info("\n[SUCCESS] Cleanup completed!")
        logger.info("📌 Kept: news_articles.db (contains all data)")
        logger.info("📌 Kept: kenyan_news_master.csv (latest export)")
        logger.info("📌 Kept: models/ (trained models)")
        logger.info("📌 Kept: explanations/ (SHAP visualizations)")
        logger.info("📌 Kept: logs/ (pipeline logs)")
        logger.info("\n💡 To get data again, just run: python data_collection.py")
    
    def create_session_manifest(self, success):
        """Create a manifest file documenting this pipeline run."""
        manifest = {
            'session_id': self.session_id,
            'start_time': self.start_time.isoformat() if self.start_time else None,
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'duration_seconds': (self.end_time - self.start_time).total_seconds() if (self.end_time and self.start_time) else None,
            'success': success,
            'artifacts': self.artifacts,
            'cleanup_performed': self.cleanup,
            'python_version': sys.version,
            'timestamp': datetime.now().isoformat()
        }
        
        manifest_file = f"logs/manifest_{self.session_id}.json"
        with open(manifest_file, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2)
        
        logger.info(f"\n[LOG] Session manifest saved: {manifest_file}")
        return manifest_file
    
    def run_pipeline(self, use_transformers=True, skip_explainability=False, skip_collection=False):
        """Run the complete pipeline."""
        self.start_time = datetime.now()
        
        logger.info(f"\n{'='*70}")
        logger.info(f"🚀 STARTING MISINFORMATION DETECTION PIPELINE")
        logger.info(f"{'='*70}")
        logger.info(f"Session ID: {self.session_id}")
        logger.info(f"Start Time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"Cleanup After Success: {self.cleanup}")
        logger.info(f"Use Transformers: {use_transformers}")
        logger.info(f"Skip Collection: {skip_collection}")
        logger.info(f"{'='*70}")
        
        stages = []
        
        # Add data collection stage if not skipped
        if not skip_collection:
            stages.append(("Data Collection", self.stage_1_data_collection))
        else:
            # If skipping, just find existing dataset
            logger.info("\n[INFO] Skipping data collection, using existing dataset...")
            csv_files = glob.glob("kenyan_news_dataset_*.csv")
            if csv_files:
                latest_file = max(csv_files, key=os.path.getctime)
                self.artifacts['collected_data'] = latest_file
                logger.info(f"[FILE] Using: {latest_file}")
            elif os.path.exists("kenyan_news_master.csv"):
                self.artifacts['collected_data'] = "kenyan_news_master.csv"
                logger.info("[FILE] Using master dataset: kenyan_news_master.csv")
            else:
                logger.error("[ERROR] No dataset found! Run: python data_collection.py")
                return False
        
        stages.extend([
            ("Preprocessing", self.stage_2_preprocessing),
            ("Feature Engineering", lambda: self.stage_3_feature_engineering(use_transformers)),
            ("Model Training", self.stage_4_model_training),
        ])
        
        if not skip_explainability:
            stages.append(("Explainability", self.stage_5_explainability))
        
        # Execute stages
        for stage_name, stage_func in stages:
            success = stage_func()
            
            if not success and stage_name != "Explainability":
                logger.error(f"\n{'='*70}")
                logger.error(f"[ERROR] PIPELINE FAILED AT: {stage_name}")
                logger.error(f"{'='*70}")
                
                self.end_time = datetime.now()
                self.create_session_manifest(success=False)
                
                logger.info(f"\n[LOG] Check logs for details: {log_file}")
                return False
        
        # All stages completed successfully
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()
        
        logger.info(f"\n{'='*70}")
        logger.info(f"[SUCCESS] PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info(f"{'='*70}")
        logger.info(f"Total Duration: {duration/60:.1f} minutes ({duration:.0f} seconds)")
        logger.info(f"End Time: {self.end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Show summary
        self.print_summary()
        
        # Create manifest
        self.create_session_manifest(success=True)
        
        # Cleanup if enabled
        if self.cleanup:
            logger.info(f"\n{'='*70}")
            self.cleanup_artifacts()
        
        logger.info(f"\n{'='*70}")
        logger.info(f"🎉 ALL DONE!")
        logger.info(f"{'='*70}")
        logger.info(f"\nNext steps:")
        logger.info(f"  1. Run the dashboard: streamlit run dashboard.py")
        logger.info(f"  2. Check trained models in: models/")
        logger.info(f"  3. View explanations in: explanations/")
        logger.info(f"  4. Review logs: {log_file}")
        logger.info(f"  5. Collect more data: python data_collection.py")
        logger.info(f"{'='*70}\n")
        
        return True
    
    def print_summary(self):
        """Print pipeline summary."""
        logger.info(f"\n[SUMMARY] PIPELINE SUMMARY")
        logger.info(f"{'='*70}")
        
        # Check models directory
        model_files = glob.glob('models/*.pkl') + glob.glob('models/*.pth')
        logger.info(f"Models trained: {len(model_files)}")
        
        # Check if results exist
        if os.path.exists('models/baseline_results.json'):
            with open('models/baseline_results.json', 'r') as f:
                results = json.load(f)
                logger.info(f"\nModel Performance:")
                for model_name, metrics in results.items():
                    if 'calibrated' not in model_name:
                        logger.info(f"  {model_name}:")
                        logger.info(f"    F1-Score: {metrics.get('f1', 0):.4f}")
                        logger.info(f"    Accuracy: {metrics.get('accuracy', 0):.4f}")
        
        # Check explanations
        explanation_files = glob.glob('explanations/*.png')
        if explanation_files:
            logger.info(f"\nExplanations generated: {len(explanation_files)}")
        
        logger.info(f"{'='*70}")

# ==================== MAIN EXECUTION ====================

def main():
    """Main execution function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Run the complete misinformation detection pipeline'
    )
    parser.add_argument(
        '--skip-collection',
        action='store_true',
        help='Skip data collection, use existing dataset file'
    )
    parser.add_argument(
        '--no-cleanup',
        action='store_true',
        help='Keep intermediate files (collected data, preprocessed data, features)'
    )
    parser.add_argument(
        '--no-transformers',
        action='store_true',
        help='Skip transformer embeddings (faster but less accurate)'
    )
    parser.add_argument(
        '--skip-explainability',
        action='store_true',
        help='Skip SHAP explainability stage'
    )
    parser.add_argument(
        '--session-id',
        type=str,
        help='Custom session ID (default: timestamp)'
    )
    
    args = parser.parse_args()
    
    # Create orchestrator
    orchestrator = PipelineOrchestrator(
        session_id=args.session_id,
        cleanup=not args.no_cleanup
    )
    
    # Run pipeline
    success = orchestrator.run_pipeline(
        use_transformers=not args.no_transformers,
        skip_explainability=args.skip_explainability,
        skip_collection=args.skip_collection
    )
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()