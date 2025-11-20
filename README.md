# Forecasting System - Short-term and Long-term

This project implements a comprehensive forecasting system based on the diagram specifications, with focus on **short-term (daily)** and **long-term (quarterly)** forecasting with target accuracy above 95%.

## System Architecture

Based on the flowchart:
- **Backend System** → **Forecast Engine (AI/ML)** → **Short-term (Daily) + Long-term (Quarterly)** → **Baseline Forecast (B0)** → **Review Process** → **Final FG Plan**

## Short-term Forecasting (Daily)

### Methodology
- Uses sales data from **past 3 weeks**
- Implements **day-to-day matching** (e.g., Monday compared with last 3 Mondays)
- Goal: Minimize difference to prevent shortage or wastage

### Algorithms & Models

For short-term forecasting with >95% accuracy, the following models are implemented:

1. **XGBoost** ⭐ (Best for short-term)
   - Gradient boosting with tree-based learning
   - Excellent for capturing day-of-week patterns
   - Handles non-linear relationships well

2. **LightGBM**
   - Fast gradient boosting framework
   - Great for large datasets
   - Good accuracy with fewer resources

3. **Prophet** (Facebook)
   - Specifically designed for business time series
   - Handles daily seasonality automatically
   - Robust to missing data

4. **LSTM** (Deep Learning)
   - Long Short-Term Memory networks
   - Captures complex temporal patterns
   - Can learn long-term dependencies

5. **Ensemble Model**
   - Combines multiple models for better accuracy
   - Weighted averaging of predictions

### Recommended Model for Short-term:
**XGBoost** or **LightGBM** are recommended as they typically achieve >95% accuracy for daily forecasting with day-to-day pattern matching.

## Long-term Forecasting (Quarterly)

### Methodology
- Uses **past 2 years** of data
- Seasonal pattern analysis (e.g., Q3 vs Q4 to generate factors)
- Factor-based forecasting: Q3 2024 vs Q4 2024 → Factor F1 → Apply to Q3 2025 → Forecast Q4 2025

### Recommended Models for Long-term:
1. **SARIMA** (Seasonal ARIMA) - Best for quarterly patterns
2. **Prophet** - Excellent seasonal decomposition
3. **XGBoost with Seasonal Features** - With quarterly indicators
4. **LSTM with Longer Sequences** - For complex seasonal patterns

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Setup Kaggle API (Optional)

If you want to download real datasets from Kaggle:

1. Go to https://www.kaggle.com/your-account/account
2. Scroll to "API" section
3. Click "Create New API Token"
4. Save `kaggle.json` to `~/.kaggle/` (or set environment variables)

### 3. Download/Prepare Data

```bash
python download_data.py
```

This will:
- Try to download a real dataset from Kaggle (Rossmann Store Sales)
- If unavailable, create a synthetic dataset with realistic patterns

### 4. Train Short-term Models

```bash
python train_short_term.py
```

This will:
- Load and preprocess the data
- Train multiple models (XGBoost, LightGBM, Prophet)
- Evaluate each model's accuracy
- Save the best model(s) that achieve >95% accuracy

### 5. Generate Forecasts

```bash
python forecast.py
```

This will:
- Load the best trained model
- Generate 7-day forecast
- Save results to `results/` directory

## Project Structure

```
forecasting/
├── config.py                 # Configuration parameters
├── download_data.py          # Data download/preparation
├── data_preprocessor.py      # Data preprocessing & feature engineering
├── models/
│   └── short_term_models.py  # Short-term forecasting models
├── train_short_term.py       # Training script
├── forecast.py               # Forecasting script
├── data/
│   ├── raw/                  # Raw data files
│   └── processed/            # Processed data
├── models/                   # Saved model files
├── results/                  # Forecast results
└── requirements.txt          # Python dependencies
```

## Features

### Day-to-Day Matching
The system implements intelligent day-to-day matching:
- Compares each day of week with historical same-day-of-week data
- Uses last 3 weeks for pattern extraction
- Calculates average sales for each day (Monday-Sunday)

### Feature Engineering
Extracted features include:
- Day of week, Month, Quarter, Year
- Lag features (1, 7, 14, 21 days)
- Rolling statistics (7, 14, 21-day moving averages)
- Day-of-week patterns
- Weekend indicators

## Accuracy Metrics

The system evaluates models using:
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **MAPE** (Mean Absolute Percentage Error)
- **R2 Score**
- **Accuracy** (1 - MAPE)

Target: **>95% accuracy**

## Next Steps (Long-term Forecasting)

The long-term forecasting module will:
1. Use 2 years of quarterly data
2. Generate seasonal factors (F1, F2, etc.)
3. Apply factors to current quarters
4. Forecast next quarters

## Example Output

```
SHORT-TERM FORECASTING MODEL TRAINING
============================================================

Loading data from: data/raw/sales_data.csv
Data loaded: 730 records
Date range: 2022-01-01 to 2024-12-31

Training XGBoost...
Evaluating XGBoost...
MAE: 2.34
RMSE: 3.21
MAPE: 1.85%
R2 Score: 0.9876
Accuracy: 98.15%

✓ Target accuracy of 95.0% achieved!
✓ Best Model: XGBoost with 98.15% accuracy
```

## Notes

- The system automatically handles missing data
- Models are saved when they achieve >95% accuracy
- Ensemble models combine predictions for better accuracy
- Synthetic data is generated if Kaggle dataset is unavailable

## Requirements

- Python 3.8+
- See `requirements.txt` for full dependency list

