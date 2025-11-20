"""
Script to generate forecasts using trained models
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import glob
import joblib

from data_preprocessor import DataPreprocessor
from models.short_term_models import XGBoostForecast, LightGBMForecast, ProphetForecast
from config import RAW_DATA_DIR, MODELS_DIR, RESULTS_DIR, SHORT_TERM_FORECAST_DAYS

def find_data_file():
    """Find the data file"""
    csv_files = glob.glob(os.path.join(RAW_DATA_DIR, "*.csv"))
    if csv_files:
        return csv_files[0]
    
    possible_names = ['train.csv', 'sales.csv', 'sales_data.csv', 'data.csv']
    for name in possible_names:
        path = os.path.join(RAW_DATA_DIR, name)
        if os.path.exists(path):
            return path
    
    return None

def load_best_model():
    """Load the best trained model"""
    model_files = glob.glob(os.path.join(MODELS_DIR, "*_best.joblib"))
    if not model_files:
        print("No trained models found. Please run train_short_term.py first.")
        return None
    
    # Try to load XGBoost first (usually best)
    for model_file in model_files:
        if 'xgboost' in model_file.lower():
            try:
                model = XGBoostForecast()
                model.load_model(model_file)
                print(f"Loaded model: {model_file}")
                return model
            except Exception as e:
                print(f"Error loading XGBoost: {e}")
                continue
    
    # Try LightGBM
    for model_file in model_files:
        if 'lightgbm' in model_file.lower():
            try:
                model = LightGBMForecast()
                model.load_model(model_file)
                print(f"Loaded model: {model_file}")
                return model
            except Exception as e:
                print(f"Error loading LightGBM: {e}")
                continue
    
    # Try any other model
    for model_file in model_files:
        try:
            # Try loading as a model instance
            loaded_obj = joblib.load(model_file)
            if hasattr(loaded_obj, 'predict'):
                print(f"Loaded model: {model_file}")
                return loaded_obj
        except Exception as e:
            print(f"Error loading {model_file}: {e}")
            continue
    
    return None

def generate_forecast(model, preprocessor, df, forecast_days=SHORT_TERM_FORECAST_DAYS):
    """Generate forecast for next N days"""
    # Prepare data
    training_data, feature_cols, _ = preprocessor.prepare_short_term_data(df, forecast_days=0)
    
    # Prepare forecast features
    forecast_features = preprocessor.prepare_forecast_data(df, feature_cols, forecast_days)
    
    # Generate predictions
    if model.name == 'Prophet':
        # Prophet needs to predict using the model's internal method
        try:
            predictions = model.predict(periods=forecast_days)
        except:
            # If prediction fails, use day patterns as fallback
            predictions = forecast_features['DayPattern'].values
    else:
        predictions = model.predict(forecast_features)
    
    # Create forecast dataframe
    last_date = df['Date'].max()
    forecast_dates = pd.date_range(
        start=last_date + timedelta(days=1),
        periods=forecast_days,
        freq='D'
    )
    
    forecast_df = pd.DataFrame({
        'Date': forecast_dates,
        'Forecast': predictions,
        'DayOfWeek': forecast_dates.dayofweek,
        'DayName': forecast_dates.day_name()
    })
    
    return forecast_df

def main():
    print("="*60)
    print("SHORT-TERM FORECASTING")
    print("="*60)
    
    # Load data
    data_file = find_data_file()
    if not data_file:
        print("ERROR: No data file found!")
        return
    
    print(f"\nLoading data from: {data_file}")
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data(data_file)
    
    print(f"Data loaded: {len(df)} records")
    print(f"Last date: {df['Date'].max()}")
    
    # Load model
    model = load_best_model()
    if not model:
        print("ERROR: Could not load model!")
        return
    
    # Generate forecast
    print(f"\nGenerating {SHORT_TERM_FORECAST_DAYS}-day forecast...")
    forecast_df = generate_forecast(model, preprocessor, df, SHORT_TERM_FORECAST_DAYS)
    
    # Display forecast
    print("\n" + "="*60)
    print("FORECAST RESULTS")
    print("="*60)
    print(forecast_df.to_string(index=False))
    
    # Save forecast
    forecast_file = os.path.join(RESULTS_DIR, f"forecast_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    forecast_df.to_csv(forecast_file, index=False)
    print(f"\nForecast saved to: {forecast_file}")
    
    # Summary statistics
    print("\n" + "="*60)
    print("FORECAST SUMMARY")
    print("="*60)
    print(f"Average daily forecast: {forecast_df['Forecast'].mean():.2f}")
    print(f"Total forecast (next {SHORT_TERM_FORECAST_DAYS} days): {forecast_df['Forecast'].sum():.2f}")
    print(f"Min forecast: {forecast_df['Forecast'].min():.2f} on {forecast_df.loc[forecast_df['Forecast'].idxmin(), 'Date']}")
    print(f"Max forecast: {forecast_df['Forecast'].max():.2f} on {forecast_df.loc[forecast_df['Forecast'].idxmax(), 'Date']}")

if __name__ == "__main__":
    main()

