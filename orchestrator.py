"""
Unified Pipeline Orchestrator
Runs the complete misinformation detection pipeline:
1. Data Collection (RSS feeds) → Update kenyan_news_master.csv
2. Combine with fake_news_dataset.csv (full 20K articles)
3. Preprocessing (with skip-labeling for pre-labeled data)
4. Feature Engineering
5. Model Training
6. Explainability
"""

import subprocess
import sys
import os
import json
import argparse
from datetime import datetime
from pathlib import Path
import pandas as pd


class PipelineOrchestrator:
    def __init__(self, skip_collection=False, no_cleanup=False, no_transformers=False, skip_explainability=False):
        self.skip_collection = skip_collection
        self.no_cleanup = no_cleanup
        self.no_transformers = no_transformers
        self.skip_explainability = skip_explainability
        
        self.base_dir = Path(__file__).parent
        self.logs_dir = self.base_dir / "logs"
        self.logs_dir.mkdir(exist_ok=True)
        
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.artifacts = {
            "session_id": self.session_id,
            "stages_completed": [],
            "files_created": [],
            "errors": []
        }
        
        # File paths
        self.kenyan_master = self.base_dir / "kenyan_news_master.csv"
        self.fake_news_dataset = self.base_dir / "fake_news_dataset.csv"
        self.combined_output = self.base_dir / "combined_training_data.csv"
        self.preprocessed_output = None
        self.features_dir = None
        
    def log(self, message, level="INFO"):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [{level}] {message}")
        
    def run_command(self, cmd, description):
        """Run a command and handle errors"""
        self.log(f"Starting: {description}")
        self.log(f"Command: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.base_dir),
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace'
            )
            
            if result.stdout:
                print(result.stdout)
            if result.stderr:
                print(result.stderr, file=sys.stderr)
                
            if result.returncode != 0:
                self.log(f"Command failed with return code {result.returncode}", "ERROR")
                self.artifacts["errors"].append({
                    "stage": description,
                    "error": result.stderr[:500] if result.stderr else "Unknown error"
                })
                return False
                
            self.log(f"Completed: {description}", "SUCCESS")
            return True
            
        except Exception as e:
            self.log(f"Exception running command: {e}", "ERROR")
            self.artifacts["errors"].append({
                "stage": description,
                "error": str(e)
            })
            return False
    
    def stage_1_data_collection(self):
        """Collect news from RSS feeds and update kenyan_news_master.csv"""
        self.log("=" * 60)
        self.log("STAGE 1: DATA COLLECTION")
        self.log("=" * 60)
        
        if self.skip_collection:
            self.log("Skipping data collection (--skip-collection flag)")
            self.artifacts["stages_completed"].append("data_collection_skipped")
            return True
        
        # Run data collector
        cmd = [sys.executable, "data_collection.py"]
        success = self.run_command(cmd, "Data Collection from RSS Feeds")
        
        if not success:
            return False
        
        # Find the latest collected CSV
        collected_files = list(self.base_dir.glob("kenyan_news_*.csv"))
        collected_files = [f for f in collected_files if f.name != "kenyan_news_master.csv"]
        
        if collected_files:
            latest_collected = max(collected_files, key=lambda x: x.stat().st_mtime)
            self.log(f"Found collected data: {latest_collected.name}")
            
            # Update master CSV
            self.update_kenyan_master(latest_collected)
            self.artifacts["files_created"].append(str(latest_collected))
        else:
            self.log("No new data collected, using existing master", "WARNING")
        
        self.artifacts["stages_completed"].append("data_collection")
        return True
    
    def update_kenyan_master(self, new_data_path):
        """Merge new collected data into kenyan_news_master.csv"""
        self.log(f"Updating {self.kenyan_master.name} with new data...")
        
        try:
            # Load new data
            new_df = pd.read_csv(new_data_path, encoding='utf-8')
            self.log(f"New data: {len(new_df)} articles")
            
            if self.kenyan_master.exists():
                # Load existing master
                master_df = pd.read_csv(self.kenyan_master, encoding='utf-8')
                self.log(f"Existing master: {len(master_df)} articles")
                
                # Combine and deduplicate
                combined = pd.concat([master_df, new_df], ignore_index=True)
                
                # Deduplicate based on headline/title
                title_col = 'headline' if 'headline' in combined.columns else 'title'
                if title_col in combined.columns:
                    before_dedup = len(combined)
                    combined = combined.drop_duplicates(subset=[title_col], keep='first')
                    self.log(f"Removed {before_dedup - len(combined)} duplicates")
            else:
                combined = new_df
            
            # Save updated master
            combined.to_csv(self.kenyan_master, index=False, encoding='utf-8')
            self.log(f"Updated master: {len(combined)} total articles")
            
        except Exception as e:
            self.log(f"Error updating master: {e}", "ERROR")
    
    def stage_2_combine_datasets(self):
        """Use fake_news_dataset.csv for training (20K labeled articles)"""
        self.log("=" * 60)
        self.log("STAGE 2: PREPARE TRAINING DATA")
        self.log("=" * 60)
        
        try:
            # Check for fake_news_dataset.csv
            if not self.fake_news_dataset.exists():
                self.log(f"fake_news_dataset.csv not found at {self.fake_news_dataset}", "ERROR")
                return False
            
            # Load fake news dataset (FULL - all 20K labeled articles)
            self.log("Loading fake_news_dataset.csv (full labeled dataset)...")
            fake_df = pd.read_csv(self.fake_news_dataset, encoding='utf-8')
            self.log(f"Training dataset: {len(fake_df)} articles")
            
            # Show label distribution
            if 'label' in fake_df.columns:
                label_counts = fake_df['label'].value_counts()
                self.log(f"Label distribution: {dict(label_counts)}")
            
            # Convert string labels to numeric (fake=1, real=0)
            if fake_df['label'].dtype == 'object':
                fake_df['label_numeric'] = fake_df['label'].map({'fake': 1, 'real': 0, 'Fake': 1, 'Real': 0})
            else:
                fake_df['label_numeric'] = fake_df['label']
            
            # Standardize columns for training
            training_data = pd.DataFrame({
                'headline': fake_df['title'] if 'title' in fake_df.columns else fake_df.get('headline', ''),
                'content_body': fake_df['text'] if 'text' in fake_df.columns else fake_df.get('content_body', ''),
                'source_name': fake_df['source'] if 'source' in fake_df.columns else fake_df.get('source_name', 'Unknown'),
                'label': fake_df['label_numeric']  # 0=real, 1=fake
            })
            
            # Clean data
            training_data = training_data.dropna(subset=['content_body'])
            training_data = training_data[training_data['content_body'].str.len() > 50]
            
            # Save training dataset
            training_data.to_csv(self.combined_output, index=False, encoding='utf-8')
            self.log(f"Training dataset saved: {len(training_data)} articles")
            self.log(f"  - Real (label=0): {len(training_data[training_data['label'] == 0])}")
            self.log(f"  - Fake (label=1): {len(training_data[training_data['label'] == 1])}")
            
            # Log Kenyan articles info (for inference later)
            if self.kenyan_master.exists():
                kenyan_df = pd.read_csv(self.kenyan_master, encoding='utf-8')
                self.log(f"Kenyan articles available for inference: {len(kenyan_df)}")
            
            self.artifacts["files_created"].append(str(self.combined_output))
            self.artifacts["stages_completed"].append("prepare_training_data")
            return True
            
        except Exception as e:
            self.log(f"Error preparing training data: {e}", "ERROR")
            self.artifacts["errors"].append({"stage": "prepare_training_data", "error": str(e)})
            return False
    
    def stage_3_preprocessing(self):
        """Run preprocessing with --skip-labeling (labels already exist)"""
        self.log("=" * 60)
        self.log("STAGE 3: PREPROCESSING")
        self.log("=" * 60)
        
        cmd = [
            sys.executable, "preprocessing.py",
            str(self.combined_output),  # positional argument
            "--skip-labeling"  # Use existing labels
        ]
        
        success = self.run_command(cmd, "Preprocessing with pre-labeled data")
        
        if success:
            # Find the preprocessed output
            preprocessed_files = list(self.base_dir.glob("preprocessed_combined_training_data*.csv"))
            if preprocessed_files:
                self.preprocessed_output = max(preprocessed_files, key=lambda x: x.stat().st_mtime)
                self.log(f"Preprocessed output: {self.preprocessed_output.name}")
                self.artifacts["files_created"].append(str(self.preprocessed_output))
            
            self.artifacts["stages_completed"].append("preprocessing")
        
        return success
    
    def stage_4_feature_engineering(self):
        """Run feature engineering"""
        self.log("=" * 60)
        self.log("STAGE 4: FEATURE ENGINEERING")
        self.log("=" * 60)
        
        if not self.preprocessed_output or not self.preprocessed_output.exists():
            # Try to find any preprocessed file
            preprocessed_files = list(self.base_dir.glob("preprocessed_*.csv"))
            if preprocessed_files:
                self.preprocessed_output = max(preprocessed_files, key=lambda x: x.stat().st_mtime)
            else:
                self.log("No preprocessed file found!", "ERROR")
                return False
        
        cmd = [
            sys.executable, "feature_engineering.py",
            str(self.preprocessed_output)  # positional argument
        ]
        
        if self.no_transformers:
            cmd.append("--no-transformers")
        
        success = self.run_command(cmd, "Feature Engineering")
        
        if success:
            # Find the features directory
            feature_dirs = [d for d in self.base_dir.iterdir() if d.is_dir() and d.name.startswith("features_")]
            if feature_dirs:
                self.features_dir = max(feature_dirs, key=lambda x: x.stat().st_mtime)
                self.log(f"Features directory: {self.features_dir.name}")
                self.artifacts["files_created"].append(str(self.features_dir))
            
            self.artifacts["stages_completed"].append("feature_engineering")
        
        return success
    
    def stage_5_model_training(self):
        """Run model training"""
        self.log("=" * 60)
        self.log("STAGE 5: MODEL TRAINING")
        self.log("=" * 60)
        
        if not self.features_dir:
            # Try to find features directory
            feature_dirs = [d for d in self.base_dir.iterdir() if d.is_dir() and d.name.startswith("features_")]
            if feature_dirs:
                self.features_dir = max(feature_dirs, key=lambda x: x.stat().st_mtime)
            else:
                self.log("No features directory found!", "ERROR")
                return False
        
        cmd = [
            sys.executable, "model_training.py",
            str(self.features_dir)  # positional argument
        ]
        
        success = self.run_command(cmd, "Model Training")
        
        if success:
            self.artifacts["stages_completed"].append("model_training")
            
            # Check for model files
            models_dir = self.base_dir / "models"
            if models_dir.exists():
                model_files = list(models_dir.glob("*.pkl"))
                self.artifacts["files_created"].extend([str(f) for f in model_files])
        
        return success
    
    def stage_6_explainability(self):
        """Run explainability analysis"""
        self.log("=" * 60)
        self.log("STAGE 6: EXPLAINABILITY")
        self.log("=" * 60)
        
        if self.skip_explainability:
            self.log("Skipping explainability (--skip-explainability flag)")
            self.artifacts["stages_completed"].append("explainability_skipped")
            return True
        
        if not self.features_dir:
            feature_dirs = [d for d in self.base_dir.iterdir() if d.is_dir() and d.name.startswith("features_")]
            if feature_dirs:
                self.features_dir = max(feature_dirs, key=lambda x: x.stat().st_mtime)
            else:
                self.log("No features directory found!", "ERROR")
                return False
        
        cmd = [
            sys.executable, "explainability.py",
            "models/",  # models_dir (positional arg 1)
            str(self.features_dir)  # features_dir (positional arg 2)
        ]
        
        success = self.run_command(cmd, "Explainability Analysis")
        
        if success:
            self.artifacts["stages_completed"].append("explainability")
            
            # Check for explanation files
            explanations_dir = self.base_dir / "explanations"
            if explanations_dir.exists():
                explanation_files = list(explanations_dir.glob("*"))
                self.artifacts["files_created"].extend([str(f) for f in explanation_files])
        
        return success
    
    def cleanup_artifacts(self):
        """Clean up intermediate files"""
        if self.no_cleanup:
            self.log("Skipping cleanup (--no-cleanup flag)")
            return
        
        self.log("Cleaning up intermediate files...")
        
        # Clean up old collected CSVs (keep only master)
        collected_files = list(self.base_dir.glob("kenyan_news_*.csv"))
        for f in collected_files:
            if f.name != "kenyan_news_master.csv":
                try:
                    f.unlink()
                    self.log(f"Deleted: {f.name}")
                except Exception as e:
                    self.log(f"Could not delete {f.name}: {e}", "WARNING")
    
    def create_session_manifest(self):
        """Save session manifest"""
        manifest_path = self.logs_dir / f"manifest_{self.session_id}.json"
        
        self.artifacts["end_time"] = datetime.now().isoformat()
        
        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(self.artifacts, f, indent=2, default=str)
        
        self.log(f"Session manifest saved: {manifest_path.name}")
    
    def print_summary(self):
        """Print pipeline summary"""
        self.log("=" * 60)
        self.log("PIPELINE SUMMARY")
        self.log("=" * 60)
        
        self.log(f"Session ID: {self.session_id}")
        self.log(f"Stages completed: {', '.join(self.artifacts['stages_completed'])}")
        
        if self.artifacts["errors"]:
            self.log(f"Errors encountered: {len(self.artifacts['errors'])}", "WARNING")
            for err in self.artifacts["errors"]:
                self.log(f"  - {err['stage']}: {err['error'][:100]}", "ERROR")
        else:
            self.log("No errors encountered!", "SUCCESS")
        
        self.log("")
        self.log("To view results, run:")
        self.log("  streamlit run dashboard.py")
        self.log("=" * 60)
    
    def run(self):
        """Run the complete pipeline"""
        self.log("=" * 60)
        self.log("MISINFORMATION DETECTION PIPELINE")
        self.log(f"Session: {self.session_id}")
        self.log("=" * 60)
        
        self.artifacts["start_time"] = datetime.now().isoformat()
        
        stages = [
            ("Data Collection", self.stage_1_data_collection),
            ("Combine Datasets", self.stage_2_combine_datasets),
            ("Preprocessing", self.stage_3_preprocessing),
            ("Feature Engineering", self.stage_4_feature_engineering),
            ("Model Training", self.stage_5_model_training),
            ("Explainability", self.stage_6_explainability),
        ]
        
        for stage_name, stage_func in stages:
            try:
                success = stage_func()
                if not success:
                    self.log(f"Stage '{stage_name}' failed. Stopping pipeline.", "ERROR")
                    break
            except Exception as e:
                self.log(f"Exception in stage '{stage_name}': {e}", "ERROR")
                self.artifacts["errors"].append({"stage": stage_name, "error": str(e)})
                break
        
        # Cleanup and save manifest
        self.cleanup_artifacts()
        self.create_session_manifest()
        self.print_summary()


def main():
    parser = argparse.ArgumentParser(description="Run the misinformation detection pipeline")
    parser.add_argument("--skip-collection", action="store_true", 
                        help="Skip data collection stage")
    parser.add_argument("--no-cleanup", action="store_true",
                        help="Don't clean up intermediate files")
    parser.add_argument("--no-transformers", action="store_true",
                        help="Skip transformer-based features")
    parser.add_argument("--skip-explainability", action="store_true",
                        help="Skip explainability analysis")
    
    args = parser.parse_args()
    
    orchestrator = PipelineOrchestrator(
        skip_collection=args.skip_collection,
        no_cleanup=args.no_cleanup,
        no_transformers=args.no_transformers,
        skip_explainability=args.skip_explainability
    )
    
    orchestrator.run()


if __name__ == "__main__":
    main()
