"""
Script to download and prepare time series dataset from Kaggle
"""
import os
import pandas as pd
import zipfile
from kaggle.api.kaggle_api_extended import KaggleApi
from config import RAW_DATA_DIR, DATA_DIR

def setup_kaggle():
    """Setup Kaggle API credentials"""
    # Check if kaggle.json exists
    kaggle_dir = os.path.expanduser("~/.kaggle")
    if not os.path.exists(kaggle_dir):
        print("Creating .kaggle directory...")
        os.makedirs(kaggle_dir)
    
    if not os.path.exists(os.path.join(kaggle_dir, "kaggle.json")):
        print("\n" + "="*60)
        print("KAGGLE API SETUP REQUIRED")
        print("="*60)
        print("Please follow these steps:")
        print("1. Go to https://www.kaggle.com/your-account/account")
        print("2. Scroll down to 'API' section")
        print("3. Click 'Create New API Token'")
        print("4. Save the kaggle.json file to:", kaggle_dir)
        print("\nAlternatively, you can set environment variables:")
        print("  KAGGLE_USERNAME=your_username")
        print("  KAGGLE_KEY=your_api_key")
        print("="*60)
        return False
    return True

def download_dataset(dataset_name="rossmann-store-sales"):
    """
    Download dataset from Kaggle
    Using Rossmann Store Sales dataset as it's perfect for daily sales forecasting
    """
    try:
        api = KaggleApi()
        api.authenticate()
        
        # Create directories
        os.makedirs(RAW_DATA_DIR, exist_ok=True)
        
        print(f"Downloading dataset: {dataset_name}...")
        
        # Try different dataset options
        datasets_to_try = [
            f"c/{dataset_name}",
            dataset_name,
            f"competitions/{dataset_name}",
        ]
        
        downloaded = False
        for ds in datasets_to_try:
            try:
                print(f"Trying: {ds}...")
                api.dataset_download_files(ds, path=RAW_DATA_DIR, unzip=True)
                print(f"Successfully downloaded: {ds}")
                downloaded = True
                break
            except Exception as e:
                print(f"Failed to download {ds}: {str(e)}")
                continue
        
        if not downloaded:
            print("\nCreating synthetic dataset for demonstration...")
            create_synthetic_dataset()
        
        return True
        
    except Exception as e:
        print(f"Error downloading dataset: {str(e)}")
        print("Creating synthetic dataset for demonstration...")
        create_synthetic_dataset()
        return False

def create_synthetic_dataset():
    """Create a synthetic sales dataset with daily patterns"""
    import numpy as np
    from datetime import datetime, timedelta
    
    print("Generating synthetic retail sales data...")
    
    # Generate 2 years of daily data
    start_date = datetime(2022, 1, 1)
    end_date = datetime(2024, 12, 31)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Create synthetic sales data with:
    # - Weekly seasonality (weekend higher sales)
    # - Monthly seasonality
    # - Yearly trend
    # - Random noise
    
    n_days = len(dates)
    day_of_week = dates.dayofweek
    day_of_month = dates.day
    month = dates.month
    
    # Base trend (gradual increase)
    trend = np.linspace(100, 150, n_days)
    
    # Weekly pattern (higher on weekends)
    weekly_pattern = 20 * np.sin(2 * np.pi * day_of_week / 7) + 30
    
    # Monthly pattern
    monthly_pattern = 10 * np.sin(2 * np.pi * day_of_month / 30)
    
    # Yearly seasonality
    yearly_pattern = 15 * np.sin(2 * np.pi * dates.dayofyear / 365)
    
    # Random noise
    noise = np.random.normal(0, 5, n_days)
    
    # Combine all components
    sales = trend + weekly_pattern + monthly_pattern + yearly_pattern + noise
    sales = np.maximum(sales, 10)  # Ensure positive values
    
    # Create DataFrame
    df = pd.DataFrame({
        'Date': dates,
        'Sales': sales.round(2),
        'DayOfWeek': day_of_week,
        'DayOfMonth': day_of_month,
        'Month': month,
        'Year': dates.year,
        'Quarter': dates.quarter,
        'DayOfYear': dates.dayofyear,
    })
    
    # Save to CSV
    output_file = os.path.join(RAW_DATA_DIR, "sales_data.csv")
    df.to_csv(output_file, index=False)
    print(f"Synthetic dataset saved to: {output_file}")
    print(f"Dataset shape: {df.shape}")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    
    return df

if __name__ == "__main__":
    print("="*60)
    print("FORECASTING DATA DOWNLOAD SETUP")
    print("="*60)
    
    # Create data directory
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    
    # Setup Kaggle
    if setup_kaggle():
        # Try to download real dataset
        download_dataset()
    else:
        # Create synthetic dataset
        create_synthetic_dataset()
    
    print("\nData preparation complete!")
    print(f"Check the data in: {RAW_DATA_DIR}")

