"""
Quick start script for short-term forecasting
This script runs the complete pipeline: download data -> train models -> generate forecast
"""
import os
import sys

def main():
    print("="*60)
    print("SHORT-TERM FORECASTING - COMPLETE PIPELINE")
    print("="*60)
    
    # Step 1: Download/Prepare data
    print("\n[STEP 1/3] Downloading/Preparing data...")
    print("-"*60)
    try:
        from download_data import main as download_main
        download_main()
    except Exception as e:
        print(f"Warning: Data download failed: {e}")
        print("Creating synthetic dataset...")
        from download_data import create_synthetic_dataset
        os.makedirs("data/raw", exist_ok=True)
        create_synthetic_dataset()
    
    # Step 2: Train models
    print("\n[STEP 2/3] Training models...")
    print("-"*60)
    try:
        from train_short_term import main as train_main
        train_main()
    except Exception as e:
        print(f"Error training models: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Step 3: Generate forecast
    print("\n[STEP 3/3] Generating forecast...")
    print("-"*60)
    try:
        from forecast import main as forecast_main
        forecast_main()
    except Exception as e:
        print(f"Error generating forecast: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n" + "="*60)
    print("✓ PIPELINE COMPLETE!")
    print("="*60)
    print("\nCheck the 'results/' directory for forecast outputs.")
    print("Check the 'models/' directory for trained models.")

if __name__ == "__main__":
    main()

