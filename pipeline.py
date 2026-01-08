"""
Simple Pipeline Runner
Quick script to run the entire pipeline with sensible defaults
"""

import subprocess
import sys

def main():
    print("""
╔════════════════════════════════════════════════════════════════════╗
║                                                                    ║
║          🔍 MISINFORMATION DETECTION PIPELINE                      ║
║                                                                    ║
║  This script will automatically run the complete pipeline:        ║
║    1. Collect news articles from Kenyan sources                   ║
║    2. Preprocess and label data                                   ║
║    3. Extract features (TF-IDF + DistilBERT)                      ║
║    4. Train models (Logistic Reg, SVM, RF, Hybrid)               ║
║    5. Generate SHAP explanations                                  ║
║    6. Clean up intermediate files                                 ║
║                                                                    ║
╚════════════════════════════════════════════════════════════════════╝
""")
    
    print("\nOptions:")
    print("1. Full pipeline with transformers (recommended, ~30-60 min)")
    print("2. Fast pipeline without transformers (~10-20 min)")
    print("3. Keep intermediate files (for debugging)")
    print("4. Cancel")
    
    choice = input("\nSelect option (1-4): ").strip()
    
    if choice == '4':
        print("Cancelled.")
        return
    
    # Build command
    command = [sys.executable, 'orchestrator.py']
    
    if choice == '2':
        command.append('--no-transformers')
        print("\n⚡ Running FAST pipeline (without transformers)")
    elif choice == '3':
        command.append('--no-cleanup')
        print("\n🔍 Running with intermediate file preservation")
    else:
        print("\n🚀 Running FULL pipeline (with transformers)")
    
    print("\nStarting pipeline...")
    print("This may take a while. You can monitor progress in the logs.\n")
    print("="*70)
    
    try:
        # Run the pipeline
        result = subprocess.run(command, check=True)
        
        print("\n" + "="*70)
        print("✅ Pipeline completed successfully!")
        print("\nNext steps:")
        print("  Run dashboard: streamlit run dashboard.py")
        print("="*70 + "\n")
        
    except subprocess.CalledProcessError as e:
        print("\n" + "="*70)
        print(f"❌ Pipeline failed with error code {e.returncode}")
        print("Check the logs directory for details.")
        print("="*70 + "\n")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user.")
        print("Intermediate files may be left on disk.")
        sys.exit(1)

if __name__ == "__main__":
    main()