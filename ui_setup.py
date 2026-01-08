"""
Dashboard Setup Helper
Checks and fixes file locations for the dashboard
"""

import os
import glob
import shutil

def check_and_setup():
    """Check for required files and set up dashboard."""
    
    print("=" * 70)
    print("DASHBOARD SETUP CHECK")
    print("=" * 70)
    
    issues = []
    fixes = []
    
    # 1. Check for models directory
    print("\n1. Checking models directory...")
    if os.path.exists('models/'):
        model_files = glob.glob('models/*.pkl')
        print(f"   ✅ Found models/ directory")
        print(f"   ✅ Found {len(model_files)} model files")
        for mf in model_files:
            print(f"      - {os.path.basename(mf)}")
    else:
        print("   ❌ models/ directory not found")
        issues.append("models/ directory missing")
        print("      Run: python model_training.py <features_dir>/")
    
    # 2. Check for features directory
    print("\n2. Checking features directory...")
    feature_dirs = glob.glob('features_*/')
    
    if feature_dirs:
        latest_feature_dir = sorted(feature_dirs)[-1]
        print(f"   ✅ Found {len(feature_dirs)} feature directories")
        print(f"   Latest: {latest_feature_dir}")
        
        # Check for required files
        required_files = [
            'classical_features.pkl',
            'classical_features.npz',
            'labels.npy',
            'data_with_features.csv'
        ]
        
        for rf in required_files:
            if os.path.exists(os.path.join(latest_feature_dir, rf)):
                print(f"      ✅ {rf}")
            else:
                print(f"      ❌ {rf} missing")
                issues.append(f"{rf} missing from {latest_feature_dir}")
        
        # Create symlink or copy to default location
        if not os.path.exists('features/'):
            print(f"\n   Creating 'features/' link to {latest_feature_dir}...")
            try:
                # Try symlink first (works on Linux/Mac)
                os.symlink(latest_feature_dir, 'features/', target_is_directory=True)
                print("   ✅ Created symlink")
                fixes.append("Created features/ symlink")
            except (OSError, NotImplementedError):
                # Fallback: copy files (Windows)
                print("   Copying files to features/ directory...")
                os.makedirs('features/', exist_ok=True)
                for rf in required_files:
                    src = os.path.join(latest_feature_dir, rf)
                    if os.path.exists(src):
                        shutil.copy2(src, 'features/')
                print("   ✅ Copied feature files")
                fixes.append("Copied feature files to features/")
        else:
            print("   ✅ features/ directory already exists")
    else:
        print("   ❌ No features_*/ directories found")
        issues.append("No feature directories found")
        print("      Run: python feature_engineering.py <preprocessed_data.csv>")
    
    # 3. Check for results
    print("\n3. Checking training results...")
    if os.path.exists('models/baseline_results.json'):
        print("   ✅ Training results found")
    else:
        print("   ⚠️  Training results not found (optional)")
    
    # 4. Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    if not issues:
        print("\n✅ All required files found!")
        print("\nYou can now run the dashboard:")
        print("   streamlit run dashboard.py")
    else:
        print("\n❌ Issues found:")
        for issue in issues:
            print(f"   - {issue}")
        
        if fixes:
            print("\n✅ Applied fixes:")
            for fix in fixes:
                print(f"   - {fix}")
            print("\nTry running the dashboard again:")
            print("   streamlit run dashboard.py")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    check_and_setup()