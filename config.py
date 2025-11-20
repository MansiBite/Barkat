"""
Configuration file for forecasting parameters
"""
import os

# Data configuration
DATA_DIR = "data"
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = "models"
RESULTS_DIR = "results"

# Forecasting parameters
SHORT_TERM_WEEKS = 3  # Use past 3 weeks for short-term forecasting
SHORT_TERM_FORECAST_DAYS = 7  # Forecast next 7 days
LONG_TERM_QUARTERS = 8  # Use past 2 years (8 quarters) for long-term

# Model training parameters
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1
RANDOM_STATE = 42

# Target accuracy
TARGET_ACCURACY = 0.95  # 95% accuracy

# Kaggle dataset (will be configured based on available dataset)
KAGGLE_DATASET = "competitions/store-item-demand forecasting"  # Example - can be changed
KAGGLE_DATASET_NAME = "store-item-demand-forecasting"

