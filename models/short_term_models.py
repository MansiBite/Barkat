"""
Short-term forecasting models for daily predictions
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import joblib
import os

# Model imports
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except:
    PROPHET_AVAILABLE = False
    print("Prophet not available. Install with: pip install prophet")

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except:
    LIGHTGBM_AVAILABLE = False
    print("LightGBM not available")

try:
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU
    from tensorflow.keras.callbacks import EarlyStopping
    TENSORFLOW_AVAILABLE = True
except:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available")

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from config import MODELS_DIR, TARGET_ACCURACY

os.makedirs(MODELS_DIR, exist_ok=True)

class BaseForecastModel:
    """Base class for forecasting models"""
    def __init__(self, name):
        self.name = name
        self.model = None
        self.scaler = None
        
    def calculate_accuracy(self, y_true, y_pred):
        """Calculate accuracy metrics"""
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mape = mean_absolute_percentage_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Accuracy as 1 - MAPE (for percentage accuracy)
        accuracy = max(0, 1 - mape)
        
        return {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'MAPE': mape * 100,  # As percentage
            'R2': r2,
            'Accuracy': accuracy * 100  # As percentage
        }
    
    def save_model(self, path):
        """Save model to disk"""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
    
    def load_model(self, path):
        """Load model from disk"""
        import pickle
        with open(path, 'rb') as f:
            self.model = pickle.load(f)

class XGBoostForecast(BaseForecastModel):
    """XGBoost model for time series forecasting"""
    def __init__(self):
        super().__init__("XGBoost")
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost not available")
        
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train XGBoost model"""
        self.model = xgb.XGBRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=False
        )
        
        if X_val is not None and y_val is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=50,
                verbose=False
            )
        else:
            self.model.fit(X_train, y_train)
        
        return self.model
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)

class LightGBMForecast(BaseForecastModel):
    """LightGBM model for time series forecasting"""
    def __init__(self):
        super().__init__("LightGBM")
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not available")
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train LightGBM model"""
        train_data = lgb.Dataset(X_train, label=y_train)
        
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1
        }
        
        valid_sets = [train_data]
        if X_val is not None:
            valid_sets.append(lgb.Dataset(X_val, label=y_val, reference=train_data))
        
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=valid_sets,
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
        )
        return self.model
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X, num_iteration=self.model.best_iteration)

class ProphetForecast(BaseForecastModel):
    """Prophet model for time series forecasting"""
    def __init__(self):
        super().__init__("Prophet")
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet not available")
    
    def train(self, df, target_col='Sales', date_col='Date'):
        """Train Prophet model"""
        # Prepare data for Prophet
        prophet_df = df[[date_col, target_col]].copy()
        prophet_df.columns = ['ds', 'y']
        
        self.model = Prophet(
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=True,
            seasonality_mode='multiplicative',
            changepoint_prior_scale=0.05
        )
        
        self.model.fit(prophet_df)
        return self.model
    
    def predict(self, periods=7, freq='D'):
        """Make predictions"""
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        forecast = self.model.predict(future)
        return forecast['yhat'].tail(periods).values
    
    def save_model(self, path):
        """Save Prophet model to disk (uses pickle)"""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
    
    def load_model(self, path):
        """Load Prophet model from disk"""
        import pickle
        with open(path, 'rb') as f:
            self.model = pickle.load(f)

class LSTMForecast(BaseForecastModel):
    """LSTM model for time series forecasting"""
    def __init__(self, sequence_length=21, n_features=1):
        super().__init__("LSTM")
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow not available")
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.scaler = None
    
    def create_sequences(self, data, seq_length):
        """Create sequences for LSTM"""
        X, y = [], []
        for i in range(len(data) - seq_length):
            X.append(data[i:(i + seq_length)])
            y.append(data[i + seq_length])
        return np.array(X), np.array(y)
    
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=100):
        """Train LSTM model"""
        from sklearn.preprocessing import MinMaxScaler
        
        # Scale data
        self.scaler = MinMaxScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        y_train_scaled = self.scaler.fit_transform(y_train.values.reshape(-1, 1)).ravel()
        
        # Create sequences
        X_seq, y_seq = self.create_sequences(X_train_scaled, self.sequence_length)
        
        # Build LSTM model
        self.model = Sequential([
            LSTM(50, activation='relu', return_sequences=True, input_shape=(self.sequence_length, self.n_features)),
            Dropout(0.2),
            LSTM(50, activation='relu'),
            Dropout(0.2),
            Dense(1)
        ])
        
        self.model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        # Prepare validation data if available
        validation_data = None
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            X_val_seq, y_val_seq = self.create_sequences(X_val_scaled, self.sequence_length)
            y_val_scaled = self.scaler.transform(y_val.values.reshape(-1, 1)).ravel()
            validation_data = (X_val_seq, y_val_scaled)
        
        # Train
        early_stop = EarlyStopping(monitor='val_loss' if validation_data else 'loss', patience=10, restore_best_weights=True)
        
        self.model.fit(
            X_seq, y_seq,
            epochs=epochs,
            batch_size=32,
            validation_data=validation_data,
            callbacks=[early_stop],
            verbose=0
        )
        
        return self.model
    
    def predict(self, X):
        """Make predictions"""
        X_scaled = self.scaler.transform(X)
        # For prediction, we need to create sequences
        # This is simplified - in practice, you'd need to maintain state
        X_seq, _ = self.create_sequences(X_scaled, self.sequence_length)
        predictions_scaled = self.model.predict(X_seq, verbose=0)
        predictions = self.scaler.inverse_transform(predictions_scaled)
        return predictions.ravel()

class EnsembleForecast:
    """Ensemble model combining multiple forecasts"""
    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights if weights else [1.0 / len(models)] * len(models)
        self.name = "Ensemble"
    
    def train(self, *args, **kwargs):
        """Train all models"""
        for model in self.models:
            try:
                model.train(*args, **kwargs)
            except Exception as e:
                print(f"Error training {model.name}: {str(e)}")
    
    def predict(self, X):
        """Ensemble prediction"""
        predictions = []
        for model in self.models:
            try:
                pred = model.predict(X)
                predictions.append(pred)
            except Exception as e:
                print(f"Error predicting with {model.name}: {str(e)}")
        
        if not predictions:
            raise ValueError("No models could make predictions")
        
        # Weighted average
        predictions = np.array(predictions)
        ensemble_pred = np.average(predictions, axis=0, weights=self.weights[:len(predictions)])
        return ensemble_pred

