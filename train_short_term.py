"""
Main script for training short-term forecasting models
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import glob

from data_preprocessor import DataPreprocessor
from models.short_term_models import (
    XGBoostForecast, LightGBMForecast, ProphetForecast, LSTMForecast, EnsembleForecast
)
from config import (
    RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR,
    SHORT_TERM_WEEKS, SHORT_TERM_FORECAST_DAYS, TEST_SIZE, TARGET_ACCURACY
)

# Create directories
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

def find_data_file():
    """Find the data file in raw data directory"""
    csv_files = glob.glob(os.path.join(RAW_DATA_DIR, "*.csv"))
    if csv_files:
        return csv_files[0]
    
    # Check for train.csv or similar
    possible_names = ['train.csv', 'sales.csv', 'sales_data.csv', 'data.csv']
    for name in possible_names:
        path = os.path.join(RAW_DATA_DIR, name)
        if os.path.exists(path):
            return path
    
    return None

def split_data(df, test_size=TEST_SIZE):
    """Split data into train and test sets"""
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df

def evaluate_models(models, X_test, y_test, X_train, y_train):
    """Evaluate all models and return results"""
    results = []
    
    for model in models:
        try:
            print(f"\n{'='*60}")
            print(f"Evaluating {model.name}...")
            print(f"{'='*60}")
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            metrics = model.calculate_accuracy(y_test.values, y_pred)
            
            print(f"MAE: {metrics['MAE']:.2f}")
            print(f"RMSE: {metrics['RMSE']:.2f}")
            print(f"MAPE: {metrics['MAPE']:.2f}%")
            print(f"R2 Score: {metrics['R2']:.4f}")
            print(f"Accuracy: {metrics['Accuracy']:.2f}%")
            
            metrics['Model'] = model.name
            results.append(metrics)
            
            # Save model if accuracy is good
            if metrics['Accuracy'] >= TARGET_ACCURACY * 100:
                model_path = os.path.join(MODELS_DIR, f"{model.name.lower()}_best.joblib")
                model.save_model(model_path)
                print(f"✓ Model saved: {model_path}")
            
        except Exception as e:
            print(f"Error evaluating {model.name}: {str(e)}")
            import traceback
            traceback.print_exc()
    
    return results

def main():
    print("="*60)
    print("SHORT-TERM FORECASTING MODEL TRAINING")
    print("="*60)
    
    # Load data
    data_file = find_data_file()
    if not data_file:
        print("ERROR: No data file found!")
        print(f"Please run download_data.py first or place data in: {RAW_DATA_DIR}")
        return
    
    print(f"\nLoading data from: {data_file}")
    preprocessor = DataPreprocessor(weeks=SHORT_TERM_WEEKS)
    df = preprocessor.load_data(data_file)
    
    print(f"Data loaded: {len(df)} records")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"Sales range: {df['Sales'].min():.2f} to {df['Sales'].max():.2f}")
    
    # Prepare data
    print("\nPreparing data for short-term forecasting...")
    training_data, feature_cols, matched_data = preprocessor.prepare_short_term_data(
        df, forecast_days=SHORT_TERM_FORECAST_DAYS
    )
    
    print(f"Training data: {len(training_data)} records")
    print(f"Features: {feature_cols}")
    
    # Split into train and test
    train_df, test_df = split_data(training_data, test_size=TEST_SIZE)
    
    print(f"\nTrain set: {len(train_df)} records")
    print(f"Test set: {len(test_df)} records")
    
    # Prepare features
    X_train = train_df[feature_cols]
    y_train = train_df['Sales']
    X_test = test_df[feature_cols]
    y_test = test_df['Sales']
    
    # Initialize models
    models = []
    
    # XGBoost
    try:
        xgb_model = XGBoostForecast()
        print(f"\nTraining {xgb_model.name}...")
        xgb_model.train(X_train, y_train, X_test, y_test)
        models.append(xgb_model)
    except Exception as e:
        print(f"Could not train XGBoost: {str(e)}")
    
    # LightGBM
    try:
        lgb_model = LightGBMForecast()
        print(f"\nTraining {lgb_model.name}...")
        lgb_model.train(X_train, y_train, X_test, y_test)
        models.append(lgb_model)
    except Exception as e:
        print(f"Could not train LightGBM: {str(e)}")
    
    # Prophet (needs special handling)
    try:
        prophet_model = ProphetForecast()
        print(f"\nTraining {prophet_model.name}...")
        # Prophet needs full dataframe with Date and Sales columns
        prophet_model.train(train_df, target_col='Sales', date_col='Date')
        models.append(prophet_model)
    except Exception as e:
        print(f"Could not train Prophet: {str(e)}")
    
    # Evaluate models
    print("\n" + "="*60)
    print("EVALUATING MODELS")
    print("="*60)
    
    results = []
    
    # Evaluate traditional ML models
    ml_models = [m for m in models if m.name in ['XGBoost', 'LightGBM']]
    if ml_models:
        results.extend(evaluate_models(ml_models, X_test, y_test, X_train, y_train))
    
    # Evaluate Prophet separately (different prediction format)
    prophet_models = [m for m in models if m.name == 'Prophet']
    if prophet_models:
        for model in prophet_models:
            try:
                print(f"\nEvaluating {model.name}...")
                # Prophet predictions
                periods = len(test_df)
                y_pred = model.predict(periods=periods)
                
                # Align predictions with test set
                y_test_prophet = test_df['Sales'].values[:len(y_pred)]
                y_pred = y_pred[:len(y_test_prophet)]
                
                metrics = model.calculate_accuracy(y_test_prophet, y_pred)
                print(f"MAE: {metrics['MAE']:.2f}")
                print(f"RMSE: {metrics['RMSE']:.2f}")
                print(f"MAPE: {metrics['MAPE']:.2f}%")
                print(f"R2 Score: {metrics['R2']:.4f}")
                print(f"Accuracy: {metrics['Accuracy']:.2f}%")
                
                metrics['Model'] = model.name
                results.append(metrics)
            except Exception as e:
                print(f"Error evaluating {model.name}: {str(e)}")
    
    # Create ensemble if we have multiple models
    if len(ml_models) >= 2:
        try:
            print(f"\n{'='*60}")
            print("Creating Ensemble Model...")
            print(f"{'='*60}")
            
            ensemble = EnsembleForecast(ml_models)
            y_pred_ensemble = ensemble.predict(X_test)
            metrics = ensemble.calculate_accuracy(y_test.values, y_pred_ensemble)
            
            print(f"Ensemble Accuracy: {metrics['Accuracy']:.2f}%")
            metrics['Model'] = 'Ensemble'
            results.append(metrics)
        except Exception as e:
            print(f"Error creating ensemble: {str(e)}")
    
    # Save results
    results_df = pd.DataFrame(results)
    results_file = os.path.join(RESULTS_DIR, f"short_term_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    results_df.to_csv(results_file, index=False)
    print(f"\nResults saved to: {results_file}")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(results_df.to_string(index=False))
    
    # Find best model
    if len(results) > 0:
        best_model = results_df.loc[results_df['Accuracy'].idxmax()]
        print(f"\n✓ Best Model: {best_model['Model']} with {best_model['Accuracy']:.2f}% accuracy")
        
        if best_model['Accuracy'] >= TARGET_ACCURACY * 100:
            print(f"✓ Target accuracy of {TARGET_ACCURACY*100}% achieved!")
        else:
            print(f"⚠ Target accuracy of {TARGET_ACCURACY*100}% not reached. Best: {best_model['Accuracy']:.2f}%")
    
    print("\nTraining complete!")

if __name__ == "__main__":
    main()

