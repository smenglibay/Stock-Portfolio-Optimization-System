#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Helper functions for portfolio optimization
"""

import yfinance as yf
import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import os

def get_stock_names(tickers):
    """Get stock names from tickers"""
    names = []
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info
            if 'shortName' in list(info.keys()):
                name = info['shortName']
            elif 'longName' in list(info.keys()):
                name = info['longName']
            else:
                name = ticker
            names.append(name)
        except:
            names.append(ticker)
    return names

def calculate_sharpe_ratio(returns, risk_free_rate=0.02, periods_per_year=252):
    """
    Calculate Sharpe ratio for a series of returns
    
    Parameters:
    - returns: pandas Series of returns
    - risk_free_rate: annual risk-free rate (default 2%)
    - periods_per_year: number of periods per year (252 for daily)
    
    Returns:
    - Sharpe ratio (float)
    """
    if len(returns) == 0 or returns.std() == 0:
        return 0.0
    
    excess_returns = returns - (risk_free_rate / periods_per_year)
    sharpe = np.sqrt(periods_per_year) * excess_returns.mean() / returns.std()
    return sharpe

def calculate_correlation_matrix(returns_df):
    """
    Calculate correlation matrix from returns DataFrame
    
    Parameters:
    - returns_df: DataFrame with returns (columns = assets, index = dates)
    
    Returns:
    - Correlation matrix DataFrame
    """
    return returns_df.corr()

def cluster_stocks(returns_df, method='ward', optimal_clusters=None):
    """
    Perform correlation-based clustering on stocks
    
    Parameters:
    - returns_df: DataFrame with returns (columns = assets, index = dates)
    - method: linkage method ('ward', 'complete', 'average')
    - optimal_clusters: number of clusters (None for automatic via elbow method)
    
    Returns:
    - Dictionary with cluster assignments and linkage matrix
    """
    # Calculate correlation matrix
    corr_matrix = calculate_correlation_matrix(returns_df)
    
    # Convert correlation to distance (1 - correlation)
    distance_matrix = 1 - corr_matrix
    distance_matrix = distance_matrix.fillna(1.0)
    
    # Convert to condensed distance matrix
    condensed_distances = squareform(distance_matrix.values, checks=False)
    
    # Perform hierarchical clustering
    linkage_matrix = linkage(condensed_distances, method=method)
    
    # Determine optimal number of clusters using elbow method if not specified
    if optimal_clusters is None:
        optimal_clusters = find_optimal_clusters(linkage_matrix, max_clusters=min(10, len(returns_df.columns)))
    
    # Assign clusters
    cluster_labels = fcluster(linkage_matrix, optimal_clusters, criterion='maxclust')
    
    # Create cluster assignments dictionary
    cluster_assignments = {}
    for i, ticker in enumerate(returns_df.columns):
        cluster_assignments[ticker] = cluster_labels[i]
    
    return {
        'assignments': cluster_assignments,
        'linkage_matrix': linkage_matrix,
        'num_clusters': optimal_clusters,
        'correlation_matrix': corr_matrix
    }

def find_optimal_clusters(linkage_matrix, max_clusters=10):
    """
    Find optimal number of clusters using elbow method
    
    Parameters:
    - linkage_matrix: linkage matrix from hierarchical clustering
    - max_clusters: maximum number of clusters to test
    
    Returns:
    - Optimal number of clusters
    """
    from scipy.cluster.hierarchy import fcluster
    
    max_clusters = min(max_clusters, len(linkage_matrix) + 1)
    inertias = []
    
    for n_clusters in range(2, max_clusters + 1):
        labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
        # Calculate within-cluster sum of squares (simplified)
        inertia = 0
        for cluster_id in range(1, n_clusters + 1):
            cluster_points = np.where(labels == cluster_id)[0]
            if len(cluster_points) > 0:
                # Use a simple metric based on cluster size and spread
                inertia += len(cluster_points) * (1 - 1/n_clusters)
        inertias.append(inertia)
    
    # Find elbow point (simplified - use second derivative)
    if len(inertias) < 3:
        return max(2, max_clusters // 2)
    
    # Calculate rate of change
    diffs = np.diff(inertias)
    if len(diffs) > 1:
        second_diffs = np.diff(diffs)
        if len(second_diffs) > 0:
            elbow_idx = np.argmax(second_diffs) + 2
            return min(elbow_idx + 2, max_clusters)
    
    return max(2, max_clusters // 2)

def optimize_portfolio(returns_df, cluster_assignments, risk_free_rate=0.02):
    """
    Select best Sharpe ratio stock from each cluster
    
    Parameters:
    - returns_df: DataFrame with returns
    - cluster_assignments: Dictionary mapping ticker to cluster ID
    - risk_free_rate: Annual risk-free rate
    
    Returns:
    - Dictionary with selected stocks and their metrics
    """
    selected_stocks = {}
    cluster_stats = {}
    
    # Group stocks by cluster
    clusters = {}
    for ticker, cluster_id in cluster_assignments.items():
        if ticker in returns_df.columns:
            if cluster_id not in clusters:
                clusters[cluster_id] = []
            clusters[cluster_id].append(ticker)
    
    # Select best stock from each cluster
    for cluster_id, tickers in clusters.items():
        best_sharpe = -np.inf
        best_ticker = None
        best_metrics = None
        
        for ticker in tickers:
            if ticker in returns_df.columns:
                returns = returns_df[ticker].dropna()
                if len(returns) > 0:
                    sharpe = calculate_sharpe_ratio(returns, risk_free_rate)
                    if sharpe > best_sharpe:
                        best_sharpe = sharpe
                        best_ticker = ticker
                        best_metrics = {
                            'sharpe_ratio': sharpe,
                            'mean_return': returns.mean() * 252,  # Annualized
                            'volatility': returns.std() * np.sqrt(252),  # Annualized
                            'total_return': (1 + returns).prod() - 1
                        }
        
        if best_ticker:
            selected_stocks[best_ticker] = best_metrics
            cluster_stats[cluster_id] = {
                'selected_stock': best_ticker,
                'sharpe_ratio': best_sharpe,
                'cluster_size': len(tickers)
            }
    
    return {
        'selected_stocks': selected_stocks,
        'cluster_stats': cluster_stats
    }

def calculate_predicted_sharpe(predicted_returns, predicted_volatility=None, risk_free_rate=0.02):
    """
    Calculate Sharpe ratio from predicted returns
    
    Parameters:
    - predicted_returns: Series or scalar of predicted returns (annualized)
    - predicted_volatility: Predicted volatility (annualized). If None, uses std of predicted returns
    - risk_free_rate: Annual risk-free rate
    
    Returns:
    - Predicted Sharpe ratio
    """
    if isinstance(predicted_returns, pd.Series):
        mean_pred_return = predicted_returns.mean() * 252 if len(predicted_returns) > 0 else 0
        if predicted_volatility is None:
            pred_vol = predicted_returns.std() * np.sqrt(252) if len(predicted_returns) > 0 else 1
        else:
            pred_vol = predicted_volatility
    else:
        # Scalar
        mean_pred_return = predicted_returns * 252 if predicted_returns > 0 else 0
        pred_vol = predicted_volatility if predicted_volatility is not None else 1
    
    if pred_vol == 0:
        return 0.0
    
    excess_return = mean_pred_return - risk_free_rate
    sharpe = excess_return / pred_vol
    return sharpe

def optimize_portfolio_with_predictions(predicted_returns_dict, cluster_assignments, 
                                       historical_returns_df=None, risk_free_rate=0.02,
                                       use_confidence_weighting=False, confidence_dict=None):
    """
    Select best predicted Sharpe ratio stock from each cluster
    
    Parameters:
    - predicted_returns_dict: Dictionary mapping ticker to predicted mean return (daily)
    - cluster_assignments: Dictionary mapping ticker to cluster ID
    - historical_returns_df: Optional DataFrame with historical returns for volatility estimation
    - risk_free_rate: Annual risk-free rate
    - use_confidence_weighting: If True, weight by prediction confidence
    - confidence_dict: Dictionary mapping ticker to confidence score (0-1)
    
    Returns:
    - Dictionary with selected stocks and their metrics
    """
    selected_stocks = {}
    cluster_stats = {}
    
    # Group stocks by cluster
    clusters = {}
    for ticker, cluster_id in cluster_assignments.items():
        if ticker in predicted_returns_dict:
            if cluster_id not in clusters:
                clusters[cluster_id] = []
            clusters[cluster_id].append(ticker)
    
    # Select best stock from each cluster based on predicted Sharpe
    for cluster_id, tickers in clusters.items():
        best_pred_sharpe = -np.inf
        best_ticker = None
        best_metrics = None
        
        for ticker in tickers:
            if ticker in predicted_returns_dict:
                pred_return = predicted_returns_dict[ticker]
                
                # Estimate volatility from historical data if available
                if historical_returns_df is not None and ticker in historical_returns_df.columns:
                    hist_returns = historical_returns_df[ticker].dropna()
                    if len(hist_returns) > 0:
                        pred_vol = hist_returns.std() * np.sqrt(252)  # Annualized
                    else:
                        pred_vol = abs(pred_return) * np.sqrt(252)  # Rough estimate
                else:
                    # Use predicted return as rough volatility estimate
                    pred_vol = abs(pred_return) * np.sqrt(252) if pred_return != 0 else 0.1
                
                # Calculate predicted Sharpe ratio
                pred_sharpe = calculate_predicted_sharpe(
                    pred_return, 
                    pred_vol, 
                    risk_free_rate
                )
                
                # Apply confidence weighting if requested
                if use_confidence_weighting and confidence_dict and ticker in confidence_dict:
                    pred_sharpe *= confidence_dict[ticker]
                
                if pred_sharpe > best_pred_sharpe:
                    best_pred_sharpe = pred_sharpe
                    best_ticker = ticker
                    best_metrics = {
                        'predicted_sharpe_ratio': pred_sharpe,
                        'predicted_return': pred_return * 252,  # Annualized
                        'predicted_volatility': pred_vol,
                        'confidence': confidence_dict.get(ticker, 0.5) if confidence_dict else None
                    }
        
        if best_ticker:
            selected_stocks[best_ticker] = best_metrics
            cluster_stats[cluster_id] = {
                'selected_stock': best_ticker,
                'predicted_sharpe_ratio': best_pred_sharpe,
                'cluster_size': len(tickers)
            }
    
    return {
        'selected_stocks': selected_stocks,
        'cluster_stats': cluster_stats
    }

def compare_to_sp500(portfolio_returns, start_date='2023-01-01', end_date=None):
    """
    Compare portfolio performance to S&P 500
    
    Parameters:
    - portfolio_returns: pandas Series of portfolio returns
    - start_date: Start date for comparison
    - end_date: End date for comparison (None for today)
    
    Returns:
    - Dictionary with comparison metrics
    """
    import yfinance as yf
    from datetime import datetime
    
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")
    
    try:
        # Download S&P 500 data
        sp500 = yf.download('^GSPC', start=start_date, end=end_date, progress=False)
        if 'Close' in sp500.columns:
            sp500_returns = sp500['Close'].pct_change().dropna()
            
            # Align dates
            common_dates = portfolio_returns.index.intersection(sp500_returns.index)
            if len(common_dates) > 0:
                portfolio_aligned = portfolio_returns.loc[common_dates]
                sp500_aligned = sp500_returns.loc[common_dates]
                
                # Calculate metrics
                portfolio_sharpe = calculate_sharpe_ratio(portfolio_aligned)
                sp500_sharpe = calculate_sharpe_ratio(sp500_aligned)
                
                portfolio_vol = portfolio_aligned.std() * np.sqrt(252)
                sp500_vol = sp500_aligned.std() * np.sqrt(252)
                
                portfolio_return = portfolio_aligned.mean() * 252
                sp500_return = sp500_aligned.mean() * 252
                
                # Cumulative returns
                portfolio_cumulative = (1 + portfolio_aligned).cumprod()
                sp500_cumulative = (1 + sp500_aligned).cumprod()
                
                return {
                    'sp500_returns': sp500_aligned,
                    'sp500_cumulative': sp500_cumulative,
                    'portfolio_cumulative': portfolio_cumulative,
                    'comparison': {
                        'portfolio_sharpe': portfolio_sharpe,
                        'sp500_sharpe': sp500_sharpe,
                        'portfolio_return': portfolio_return,
                        'sp500_return': sp500_return,
                        'portfolio_volatility': portfolio_vol,
                        'sp500_volatility': sp500_vol,
                        'outperformance': portfolio_return - sp500_return
                    }
                }
    except Exception as e:
        print(f"Error comparing to S&P 500: {e}")
    
    return None

def get_asset_metadata(asset_type='stocks'):
    """
    Get metadata for assets
    
    Parameters:
    - asset_type: 'stocks', 'bonds', or 'safe'
    
    Returns:
    - DataFrame with metadata
    """
    metadata_path = f'Data/metadata/{asset_type}_metadata.csv'
    if os.path.exists(metadata_path):
        return pd.read_csv(metadata_path)
    return pd.DataFrame()

def calculate_returns(prices_df):
    """
    Calculate returns from prices
    
    Parameters:
    - prices_df: DataFrame with prices
    
    Returns:
    - DataFrame with returns
    """
    return prices_df.pct_change().dropna()