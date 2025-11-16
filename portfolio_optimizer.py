"""
Portfolio Optimizer Module
Implements correlation-based clustering and Sharpe ratio optimization
"""

import pandas as pd
import numpy as np
import os
from helper import (
    calculate_returns, 
    cluster_stocks, 
    optimize_portfolio,
    optimize_portfolio_with_predictions,
    compare_to_sp500,
    calculate_sharpe_ratio,
    get_asset_metadata
)
from sarima_predictor import SARIMAPredictor

class PortfolioOptimizer:
    """Main portfolio optimization class"""
    
    def __init__(self, data_dir='Data'):
        self.data_dir = data_dir
        self.stock_data = None
        self.stock_returns = None
        self.cluster_results = None
        self.optimization_results = None
        self.sp500_comparison = None
        self.sarima_predictor = None
        self.sarima_predictions = None
        self.use_predictions = False
        
    def load_stock_data(self):
        """Load high-volume stock data"""
        stock_file = os.path.join(self.data_dir, 'high_volume_stocks.csv')
        if os.path.exists(stock_file):
            self.stock_data = pd.read_csv(stock_file, index_col=0, parse_dates=True)
            
            # Filter out stocks with all NaN values or insufficient data
            valid_stocks = []
            for col in self.stock_data.columns:
                col_data = self.stock_data[col].dropna()
                # Keep stocks with at least 50 data points (about 2 months of trading days)
                if len(col_data) >= 50:
                    valid_stocks.append(col)
            
            if len(valid_stocks) < len(self.stock_data.columns):
                print(f"Filtering out {len(self.stock_data.columns) - len(valid_stocks)} stocks with insufficient data")
                self.stock_data = self.stock_data[valid_stocks]
            
            self.stock_returns = calculate_returns(self.stock_data)
            print(f"Loaded {len(self.stock_data.columns)} stocks with valid data")
            return True
        else:
            print(f"Stock data file not found: {stock_file}")
            return False
    
    def perform_clustering(self, method='ward', num_clusters=None):
        """
        Perform correlation-based clustering on stocks
        
        Parameters:
        - method: Clustering method ('ward', 'complete', 'average')
        - num_clusters: Number of clusters (None for automatic)
        """
        if self.stock_returns is None:
            print("Please load stock data first")
            return None
        
        print("Performing correlation-based clustering...")
        self.cluster_results = cluster_stocks(
            self.stock_returns, 
            method=method, 
            optimal_clusters=num_clusters
        )
        
        print(f"Created {self.cluster_results['num_clusters']} clusters")
        return self.cluster_results
    
    def generate_sarima_predictions(self, n_periods=30):
        """
        Generate SARIMA predictions for all stocks
        
        Parameters:
        - n_periods: Number of periods to forecast
        
        Returns:
        - Dictionary with predictions
        """
        if self.stock_returns is None:
            print("Please load stock data first")
            return None
        
        print("Generating SARIMA predictions...")
        if self.sarima_predictor is None:
            self.sarima_predictor = SARIMAPredictor(data_dir=self.data_dir)
            self.sarima_predictor.stock_returns = self.stock_returns
        
        predictions = self.sarima_predictor.fit_all_models(n_periods=n_periods)
        self.sarima_predictions = predictions
        return predictions
    
    def optimize_risky_portfolio(self, risk_free_rate=0.02, use_predictions=False, 
                                 n_prediction_periods=30, use_confidence_weighting=False):
        """
        Optimize risky portfolio by selecting best Sharpe ratio stock from each cluster
        
        Parameters:
        - risk_free_rate: Annual risk-free rate (default 2%)
        - use_predictions: If True, use SARIMA predictions instead of historical returns
        - n_prediction_periods: Number of periods for SARIMA predictions
        - use_confidence_weighting: Weight by prediction confidence if using predictions
        
        Returns:
        - Dictionary with optimization results
        """
        if self.cluster_results is None:
            print("Please perform clustering first")
            return None
        
        self.use_predictions = use_predictions
        
        if use_predictions:
            print("Optimizing portfolio using SARIMA predictions...")
            
            # Generate predictions if not already done
            if self.sarima_predictions is None:
                self.generate_sarima_predictions(n_periods=n_prediction_periods)
            
            if self.sarima_predictions:
                # Get mean predicted returns
                mean_pred_returns = self.sarima_predictor.get_mean_predicted_returns()
                predicted_returns_dict = mean_pred_returns.to_dict()
                
                # Get confidence scores if available
                confidence_df = self.sarima_predictor.get_prediction_confidence()
                confidence_dict = None
                if confidence_df is not None:
                    confidence_dict = dict(zip(confidence_df['ticker'], confidence_df['confidence']))
                
                # Optimize using predictions
                self.optimization_results = optimize_portfolio_with_predictions(
                    predicted_returns_dict,
                    self.cluster_results['assignments'],
                    historical_returns_df=self.stock_returns,
                    risk_free_rate=risk_free_rate,
                    use_confidence_weighting=use_confidence_weighting,
                    confidence_dict=confidence_dict
                )
            else:
                print("SARIMA predictions failed, falling back to historical returns")
                use_predictions = False
        
        if not use_predictions:
            print("Optimizing portfolio by selecting best stocks from each cluster (historical)...")
            self.optimization_results = optimize_portfolio(
                self.stock_returns,
                self.cluster_results['assignments'],
                risk_free_rate=risk_free_rate
            )
        
        selected_count = len(self.optimization_results['selected_stocks'])
        print(f"Selected {selected_count} stocks from {len(self.optimization_results['cluster_stats'])} clusters")
        
        return self.optimization_results
    
    def calculate_portfolio_metrics(self, equal_weights=True, custom_weights=None):
        """
        Calculate portfolio-level metrics
        
        Parameters:
        - equal_weights: If True, use equal weights for all selected stocks
        - custom_weights: Dictionary of custom weights (ticker -> weight)
        
        Returns:
        - Dictionary with portfolio metrics
        """
        if self.optimization_results is None:
            print("Please optimize portfolio first")
            return None
        
        selected_tickers = list(self.optimization_results['selected_stocks'].keys())
        
        if len(selected_tickers) == 0:
            return None
        
        # Get returns for selected stocks
        portfolio_returns_df = self.stock_returns[selected_tickers].copy()
        
        # Set weights
        if custom_weights:
            weights = np.array([custom_weights.get(t, 0) for t in selected_tickers])
            weights = weights / weights.sum()  # Normalize
        else:
            weights = np.ones(len(selected_tickers)) / len(selected_tickers)
        
        # Calculate weighted portfolio returns
        portfolio_returns = (portfolio_returns_df * weights).sum(axis=1)
        
        # Calculate metrics
        portfolio_sharpe = calculate_sharpe_ratio(portfolio_returns)
        portfolio_return = portfolio_returns.mean() * 252  # Annualized
        portfolio_vol = portfolio_returns.std() * np.sqrt(252)  # Annualized
        total_return = (1 + portfolio_returns).prod() - 1
        
        # Calculate drawdown
        cumulative = (1 + portfolio_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        return {
            'portfolio_returns': portfolio_returns,
            'cumulative_returns': cumulative,
            'weights': dict(zip(selected_tickers, weights)),
            'metrics': {
                'sharpe_ratio': portfolio_sharpe,
                'annual_return': portfolio_return,
                'annual_volatility': portfolio_vol,
                'total_return': total_return,
                'max_drawdown': max_drawdown,
                'num_stocks': len(selected_tickers)
            }
        }
    
    def compare_with_sp500(self, portfolio_returns, start_date='2023-01-01'):
        """
        Compare optimized portfolio with S&P 500
        
        Parameters:
        - portfolio_returns: Series of portfolio returns
        - start_date: Start date for comparison
        
        Returns:
        - Dictionary with comparison results
        """
        print("Comparing portfolio with S&P 500...")
        self.sp500_comparison = compare_to_sp500(portfolio_returns, start_date=start_date)
        return self.sp500_comparison
    
    def get_cluster_summary(self):
        """Get summary of cluster analysis"""
        if self.cluster_results is None or self.optimization_results is None:
            return None
        
        summary = []
        cluster_stats = self.optimization_results['cluster_stats']
        metadata = get_asset_metadata('stocks')
        
        for cluster_id, stats in sorted(cluster_stats.items()):
            ticker = stats['selected_stock']
            stock_info = self.optimization_results['selected_stocks'][ticker]
            
            # Get stock name from metadata
            stock_name = ticker
            if not metadata.empty and ticker in metadata['ticker'].values:
                stock_name = metadata[metadata['ticker'] == ticker]['name'].iloc[0]
            
            # Handle both historical and prediction-based metrics
            if self.use_predictions and 'predicted_sharpe_ratio' in stock_info:
                summary.append({
                    'cluster_id': cluster_id,
                    'ticker': ticker,
                    'name': stock_name,
                    'sharpe_ratio': stock_info['predicted_sharpe_ratio'],
                    'annual_return': stock_info['predicted_return'],
                    'volatility': stock_info['predicted_volatility'],
                    'confidence': stock_info.get('confidence'),
                    'cluster_size': stats['cluster_size'],
                    'method': 'SARIMA Prediction'
                })
            else:
                summary.append({
                    'cluster_id': cluster_id,
                    'ticker': ticker,
                    'name': stock_name,
                    'sharpe_ratio': stock_info.get('sharpe_ratio', stock_info.get('predicted_sharpe_ratio', 0)),
                    'annual_return': stock_info.get('mean_return', stock_info.get('predicted_return', 0)),
                    'volatility': stock_info.get('volatility', stock_info.get('predicted_volatility', 0)),
                    'cluster_size': stats['cluster_size'],
                    'method': 'Historical'
                })
        
        return pd.DataFrame(summary)
    
    def get_full_analysis(self, risk_free_rate=0.02, equal_weights=True, 
                         use_predictions=False, n_prediction_periods=30, 
                         use_confidence_weighting=False):
        """
        Run complete analysis pipeline
        
        Parameters:
        - risk_free_rate: Annual risk-free rate
        - equal_weights: Use equal weights for portfolio
        - use_predictions: If True, use SARIMA predictions for optimization
        - n_prediction_periods: Number of periods for SARIMA predictions
        - use_confidence_weighting: Weight by prediction confidence
        
        Returns:
        - Dictionary with all analysis results
        """
        # Load data
        if not self.load_stock_data():
            return None
        
        # Perform clustering
        self.perform_clustering()
        
        # Optimize portfolio (with or without predictions)
        self.optimize_risky_portfolio(
            risk_free_rate=risk_free_rate,
            use_predictions=use_predictions,
            n_prediction_periods=n_prediction_periods,
            use_confidence_weighting=use_confidence_weighting
        )
        
        # Calculate portfolio metrics
        portfolio_metrics = self.calculate_portfolio_metrics(equal_weights=equal_weights)
        
        if portfolio_metrics:
            # Compare with S&P 500
            self.compare_with_sp500(portfolio_metrics['portfolio_returns'])
            
            # Get cluster summary
            cluster_summary = self.get_cluster_summary()
            
            return {
                'cluster_results': self.cluster_results,
                'optimization_results': self.optimization_results,
                'portfolio_metrics': portfolio_metrics,
                'sp500_comparison': self.sp500_comparison,
                'cluster_summary': cluster_summary,
                'sarima_predictions': self.sarima_predictions,
                'used_predictions': self.use_predictions
            }
        
        return None

if __name__ == "__main__":
    # Example usage
    optimizer = PortfolioOptimizer()
    results = optimizer.get_full_analysis()
    
    if results:
        print("\n" + "="*60)
        print("PORTFOLIO OPTIMIZATION RESULTS")
        print("="*60)
        
        print("\nSelected Stocks:")
        print(results['cluster_summary'])
        
        print("\nPortfolio Metrics:")
        for key, value in results['portfolio_metrics']['metrics'].items():
            print(f"  {key}: {value:.4f}")
        
        if results['sp500_comparison']:
            print("\nS&P 500 Comparison:")
            for key, value in results['sp500_comparison']['comparison'].items():
                print(f"  {key}: {value:.4f}")

