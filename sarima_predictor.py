"""
SARIMA Prediction Module
Fits SARIMA models for stock returns and generates future return predictions
"""

import pandas as pd
import numpy as np
import os
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

try:
    from pmdarima import auto_arima
    AUTO_ARIMA_AVAILABLE = True
except ImportError:
    AUTO_ARIMA_AVAILABLE = False
    print("Warning: pmdarima not available. Using manual parameter selection.")


class SARIMAPredictor:
    """SARIMA model predictor for stock returns"""
    
    def __init__(self, data_dir='Data'):
        self.data_dir = data_dir
        self.stock_returns = None
        self.models = {}
        self.predictions = None
        self.prediction_confidence = None
        
    def load_returns_data(self):
        """Load stock returns data"""
        stock_file = os.path.join(self.data_dir, 'high_volume_stocks.csv')
        if os.path.exists(stock_file):
            stock_data = pd.read_csv(stock_file, index_col=0, parse_dates=True)
            # Calculate returns
            self.stock_returns = stock_data.pct_change().dropna()
            print(f"Loaded returns for {len(self.stock_returns.columns)} stocks")
            return True
        else:
            print(f"Stock data file not found: {stock_file}")
            return False
    
    def check_stationarity(self, series):
        """Check if time series is stationary using Augmented Dickey-Fuller test"""
        try:
            result = adfuller(series.dropna())
            return result[1] <= 0.05  # p-value <= 0.05 means stationary
        except:
            return False
    
    def find_optimal_parameters(self, returns_series, max_p=3, max_d=2, max_q=3, 
                                max_P=2, max_D=1, max_Q=2, s=5):
        """
        Find optimal SARIMA parameters
        
        Parameters:
        - returns_series: pandas Series of returns
        - max_p, max_d, max_q: ARIMA parameters
        - max_P, max_D, max_Q: Seasonal parameters
        - s: Seasonality period (5 for weekly patterns in daily data)
        
        Returns:
        - Tuple of (p, d, q, P, D, Q, s) or None if model fitting fails
        """
        if AUTO_ARIMA_AVAILABLE:
            try:
                # Use auto_arima for automatic parameter selection
                model = auto_arima(
                    returns_series.dropna(),
                    start_p=0, start_q=0,
                    max_p=max_p, max_d=max_d, max_q=max_q,
                    seasonal=True,
                    m=s,
                    start_P=0, start_Q=0,
                    max_P=max_P, max_D=max_D, max_Q=max_Q,
                    stepwise=True,
                    suppress_warnings=True,
                    error_action='ignore',
                    max_order=10,
                    information_criterion='aic'
                )
                order = model.order
                seasonal_order = model.seasonal_order
                return (order[0], order[1], order[2], 
                       seasonal_order[0], seasonal_order[1], seasonal_order[2], s)
            except Exception as e:
                print(f"Auto ARIMA failed: {e}, using default parameters")
        
        # Fallback: Use simple ARIMA(1,1,1) if auto_arima fails
        # Check if stationary
        if self.check_stationarity(returns_series):
            d = 0
        else:
            d = 1
        
        return (1, d, 1, 0, 0, 0, s)
    
    def fit_sarima_model(self, returns_series, order=None, seasonal_order=None):
        """
        Fit SARIMA model to returns series
        
        Parameters:
        - returns_series: pandas Series of returns
        - order: (p, d, q) tuple
        - seasonal_order: (P, D, Q, s) tuple
        
        Returns:
        - Fitted SARIMA model or None
        """
        try:
            clean_series = returns_series.dropna()
            if len(clean_series) < 50:  # Need minimum data points
                return None
            
            if order is None or seasonal_order is None:
                params = self.find_optimal_parameters(clean_series)
                if params is None:
                    return None
                order = (params[0], params[1], params[2])
                seasonal_order = (params[3], params[4], params[5], params[6])
            
            # Fit SARIMA model
            model = SARIMAX(
                clean_series,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            fitted_model = model.fit(disp=False, maxiter=50)
            return fitted_model
            
        except Exception as e:
            return None
    
    def predict_returns(self, model, n_periods=30, return_conf_int=True):
        """
        Generate return predictions from fitted SARIMA model
        
        Parameters:
        - model: Fitted SARIMA model
        - n_periods: Number of periods to forecast
        - return_conf_int: Whether to return confidence intervals
        
        Returns:
        - Dictionary with predictions and optionally confidence intervals
        """
        try:
            forecast = model.forecast(steps=n_periods)
            
            if return_conf_int:
                forecast_obj = model.get_forecast(steps=n_periods)
                conf_int = forecast_obj.conf_int()
                return {
                    'predictions': forecast,
                    'lower_bound': conf_int.iloc[:, 0],
                    'upper_bound': conf_int.iloc[:, 1],
                    'mean_prediction': forecast.mean()
                }
            else:
                return {
                    'predictions': forecast,
                    'mean_prediction': forecast.mean()
                }
        except Exception as e:
            return None
    
    def fit_all_models(self, n_periods=30):
        """
        Fit SARIMA models for all stocks
        
        Parameters:
        - n_periods: Number of periods to forecast
        
        Returns:
        - Dictionary mapping ticker to prediction results
        """
        if self.stock_returns is None:
            if not self.load_returns_data():
                return None
        
        print(f"Fitting SARIMA models for {len(self.stock_returns.columns)} stocks...")
        all_predictions = {}
        successful_models = 0
        
        for i, ticker in enumerate(self.stock_returns.columns):
            if (i + 1) % 10 == 0:
                print(f"Processing stock {i+1}/{len(self.stock_returns.columns)}...")
            
            returns = self.stock_returns[ticker]
            
            # Fit model
            model = self.fit_sarima_model(returns)
            
            if model is not None:
                # Generate predictions
                pred_results = self.predict_returns(model, n_periods=n_periods)
                
                if pred_results:
                    all_predictions[ticker] = {
                        'model': model,
                        'predictions': pred_results['predictions'],
                        'mean_prediction': pred_results['mean_prediction'],
                        'lower_bound': pred_results.get('lower_bound'),
                        'upper_bound': pred_results.get('upper_bound'),
                        'aic': model.aic if hasattr(model, 'aic') else None
                    }
                    successful_models += 1
        
        print(f"Successfully fitted models for {successful_models} stocks")
        self.models = all_predictions
        return all_predictions
    
    def get_predicted_returns_dataframe(self, n_periods=30):
        """
        Create DataFrame with predicted returns for all stocks
        
        Parameters:
        - n_periods: Number of periods to forecast
        
        Returns:
        - DataFrame with predicted returns (columns = tickers, index = future dates)
        """
        if not self.models:
            self.fit_all_models(n_periods=n_periods)
        
        if not self.models:
            return None
        
        # Create future date index
        last_date = self.stock_returns.index[-1]
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=n_periods,
            freq='D'
        )
        
        # Build predictions DataFrame
        predictions_dict = {}
        for ticker, pred_data in self.models.items():
            predictions_dict[ticker] = pred_data['predictions']
        
        predictions_df = pd.DataFrame(predictions_dict, index=future_dates)
        self.predictions = predictions_df
        
        return predictions_df
    
    def get_mean_predicted_returns(self):
        """
        Get mean predicted returns for each stock
        
        Returns:
        - Series with mean predicted returns (index = tickers)
        """
        if not self.models:
            return None
        
        mean_returns = {}
        for ticker, pred_data in self.models.items():
            mean_returns[ticker] = pred_data['mean_prediction']
        
        return pd.Series(mean_returns)
    
    def get_prediction_confidence(self):
        """
        Calculate prediction confidence based on confidence intervals
        
        Returns:
        - DataFrame with confidence metrics
        """
        if not self.models:
            return None
        
        confidence_data = []
        for ticker, pred_data in self.models.items():
            if pred_data.get('lower_bound') is not None:
                pred_std = (pred_data['upper_bound'] - pred_data['lower_bound']).mean() / 4
                confidence = 1 / (1 + pred_std)  # Higher std = lower confidence
            else:
                confidence = 0.5  # Default confidence
            
            confidence_data.append({
                'ticker': ticker,
                'mean_prediction': pred_data['mean_prediction'],
                'confidence': confidence,
                'aic': pred_data.get('aic')
            })
        
        confidence_df = pd.DataFrame(confidence_data)
        self.prediction_confidence = confidence_df
        return confidence_df

if __name__ == "__main__":
    # Example usage
    predictor = SARIMAPredictor()
    
    if predictor.load_returns_data():
        # Fit models
        predictions = predictor.fit_all_models(n_periods=30)
        
        # Get predicted returns DataFrame
        pred_df = predictor.get_predicted_returns_dataframe()
        if pred_df is not None:
            print(f"\nPredicted returns shape: {pred_df.shape}")
            print("\nMean predicted returns (first 10 stocks):")
            mean_preds = predictor.get_mean_predicted_returns()
            print(mean_preds.head(10))
            
            # Get confidence metrics
            confidence = predictor.get_prediction_confidence()
            if confidence is not None:
                print("\nPrediction confidence (first 10 stocks):")
                print(confidence.head(10))

