"""
Data preprocessing module for forecasting
Implements day-to-day matching and feature engineering
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from config import SHORT_TERM_WEEKS, PROCESSED_DATA_DIR

class DataPreprocessor:
    def __init__(self, weeks=SHORT_TERM_WEEKS):
        self.weeks = weeks
        self.day_patterns = None
        
    def load_data(self, file_path):
        """Load data from CSV file"""
        df = pd.read_csv(file_path)
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
        elif 'date' in df.columns:
            df['Date'] = pd.to_datetime(df['date'])
            df = df.rename(columns={'date': 'Date'})
        
        # Find sales column
        sales_cols = [col for col in df.columns if 'sales' in col.lower() or 'demand' in col.lower() or 'value' in col.lower()]
        if sales_cols:
            df = df.rename(columns={sales_cols[0]: 'Sales'})
        
        df = df.sort_values('Date').reset_index(drop=True)
        return df
    
    def extract_features(self, df):
        """Extract time-based features"""
        df = df.copy()
        df['DayOfWeek'] = df['Date'].dt.dayofweek  # 0=Monday, 6=Sunday
        df['DayOfMonth'] = df['Date'].dt.day
        df['WeekOfYear'] = df['Date'].dt.isocalendar().week
        df['Month'] = df['Date'].dt.month
        df['Quarter'] = df['Date'].dt.quarter
        df['Year'] = df['Date'].dt.year
        df['DayOfYear'] = df['Date'].dt.dayofyear
        df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)
        
        # Lag features
        df['Sales_Lag1'] = df['Sales'].shift(1)
        df['Sales_Lag7'] = df['Sales'].shift(7)
        df['Sales_Lag14'] = df['Sales'].shift(14)
        df['Sales_Lag21'] = df['Sales'].shift(21)
        
        # Rolling statistics
        df['Sales_MA7'] = df['Sales'].rolling(window=7, min_periods=1).mean()
        df['Sales_MA14'] = df['Sales'].rolling(window=14, min_periods=1).mean()
        df['Sales_MA21'] = df['Sales'].rolling(window=21, min_periods=1).mean()
        
        df['Sales_STD7'] = df['Sales'].rolling(window=7, min_periods=1).std()
        df['Sales_STD14'] = df['Sales'].rolling(window=14, min_periods=1).std()
        
        # Day-of-week patterns (average sales for each day of week from last 3 weeks)
        if self.day_patterns is None:
            self.compute_day_patterns(df)
        
        df['DayPattern'] = df['DayOfWeek'].map(self.day_patterns)
        
        # Fill NaN values
        df = df.ffill().bfill()
        
        return df
    
    def compute_day_patterns(self, df):
        """Compute average sales for each day of week from last N weeks"""
        # Get last N weeks of data
        cutoff_date = df['Date'].max() - timedelta(weeks=self.weeks)
        recent_data = df[df['Date'] >= cutoff_date].copy()
        
        # Calculate average for each day of week
        self.day_patterns = recent_data.groupby('DayOfWeek')['Sales'].mean().to_dict()
        
        # Fill missing days if any
        for day in range(7):
            if day not in self.day_patterns:
                self.day_patterns[day] = recent_data['Sales'].mean()
    
    def prepare_short_term_data(self, df, forecast_days=7):
        """
        Prepare data for short-term forecasting
        Uses day-to-day matching from last 3 weeks
        """
        df = self.extract_features(df)
        
        # Get last 3 weeks for training
        cutoff_date = df['Date'].max() - timedelta(days=forecast_days)
        training_data = df[df['Date'] < cutoff_date].copy()
        
        # Get last 3 weeks specifically for pattern matching
        pattern_start = training_data['Date'].max() - timedelta(weeks=self.weeks)
        pattern_data = training_data[training_data['Date'] >= pattern_start].copy()
        
        # Create day-to-day matched features
        matched_data = []
        for day in range(7):  # For each day of week
            day_data = pattern_data[pattern_data['DayOfWeek'] == day]
            if len(day_data) > 0:
                matched_data.append(day_data)
        
        matched_df = pd.concat(matched_data) if matched_data else pattern_data
        
        # Prepare feature columns
        feature_cols = [
            'DayOfWeek', 'DayOfMonth', 'WeekOfYear', 'Month', 'Quarter',
            'IsWeekend', 'Sales_Lag1', 'Sales_Lag7', 'Sales_Lag14', 'Sales_Lag21',
            'Sales_MA7', 'Sales_MA14', 'Sales_MA21', 'Sales_STD7', 'Sales_STD14',
            'DayPattern'
        ]
        
        # Filter out columns that don't exist
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        return training_data, feature_cols, matched_df
    
    def prepare_forecast_data(self, df, feature_cols, forecast_days=7):
        """Prepare data for forecasting future dates"""
        last_date = df['Date'].max()
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=forecast_days,
            freq='D'
        )
        
        # Create future dataframe with features
        future_df = pd.DataFrame({'Date': future_dates})
        future_df['DayOfWeek'] = future_df['Date'].dt.dayofweek
        future_df['DayOfMonth'] = future_df['Date'].dt.day
        future_df['WeekOfYear'] = future_df['Date'].dt.isocalendar().week
        future_df['Month'] = future_df['Date'].dt.month
        future_df['Quarter'] = future_df['Date'].dt.quarter
        future_df['Year'] = future_df['Date'].dt.year
        future_df['DayOfYear'] = future_df['Date'].dt.dayofyear
        future_df['IsWeekend'] = (future_df['DayOfWeek'] >= 5).astype(int)
        
        # Use last known values for lag features
        last_values = df.tail(21)
        for lag in [1, 7, 14, 21]:
            if lag <= len(last_values):
                future_df[f'Sales_Lag{lag}'] = last_values.iloc[-lag]['Sales']
            else:
                future_df[f'Sales_Lag{lag}'] = df['Sales'].mean()
        
        # Use rolling averages from last data
        future_df['Sales_MA7'] = df['Sales'].tail(7).mean()
        future_df['Sales_MA14'] = df['Sales'].tail(14).mean()
        future_df['Sales_MA21'] = df['Sales'].tail(21).mean()
        future_df['Sales_STD7'] = df['Sales'].tail(7).std()
        future_df['Sales_STD14'] = df['Sales'].tail(14).std()
        
        # Add day patterns
        if self.day_patterns:
            future_df['DayPattern'] = future_df['DayOfWeek'].map(self.day_patterns)
        
        # Fill NaN
        future_df = future_df.fillna(df['Sales'].mean())
        
        return future_df[feature_cols]

