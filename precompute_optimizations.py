"""
Pre-computation Script
Runs all portfolio optimizations, SARIMA predictions, and clustering
Saves results for fast loading in the Streamlit app
"""

import pandas as pd
import numpy as np
import os
import pickle
from datetime import datetime
from portfolio_optimizer import PortfolioOptimizer
from portfolio_allocator import PortfolioAllocator
from helper import get_asset_metadata

def precompute_all_optimizations():
    """Pre-compute all optimizations and save results"""
    
    print("="*60)
    print("PRE-COMPUTING PORTFOLIO OPTIMIZATIONS")
    print("="*60)
    print(f"Started at: {datetime.now()}\n")
    
    # Initialize components
    optimizer = PortfolioOptimizer()
    allocator = PortfolioAllocator()
    
    # Step 1: Load all data
    print("Step 1: Loading data...")
    if not optimizer.load_stock_data():
        print("ERROR: Could not load stock data. Please run Gather_Data.py first.")
        return False
    
    allocator.load_all_data()
    print("[SUCCESS] Data loaded successfully\n")
    
    # Step 2: Perform clustering
    print("Step 2: Performing correlation-based clustering...")
    cluster_results = optimizer.perform_clustering()
    if cluster_results is None:
        print("ERROR: Clustering failed")
        return False
    print(f"[SUCCESS] Created {cluster_results['num_clusters']} clusters\n")
    
    # Step 3: Generate SARIMA predictions
    print("Step 3: Generating SARIMA predictions (this may take several minutes)...")
    sarima_predictions = optimizer.generate_sarima_predictions(n_periods=30)
    if sarima_predictions is None or len(sarima_predictions) == 0:
        print("WARNING: SARIMA predictions failed or incomplete")
    else:
        print(f"[SUCCESS] Generated predictions for {len(sarima_predictions)} stocks\n")
    
    # Step 4: Optimize portfolio with SARIMA predictions
    print("Step 4: Optimizing portfolio using SARIMA predictions...")
    optimization_results = optimizer.optimize_risky_portfolio(
        risk_free_rate=0.02,
        use_predictions=True,
        n_prediction_periods=30,
        use_confidence_weighting=False
    )
    if optimization_results is None:
        print("ERROR: Portfolio optimization failed")
        return False
    print(f"[SUCCESS] Selected {len(optimization_results['selected_stocks'])} stocks\n")
    
    # Step 5: Calculate portfolio metrics
    print("Step 5: Calculating portfolio metrics...")
    portfolio_metrics = optimizer.calculate_portfolio_metrics(equal_weights=True)
    if portfolio_metrics is None:
        print("ERROR: Could not calculate portfolio metrics")
        return False
    print("[SUCCESS] Portfolio metrics calculated\n")
    
    # Step 6: Compare with S&P 500
    print("Step 6: Comparing with S&P 500...")
    sp500_comparison = optimizer.compare_with_sp500(portfolio_metrics['portfolio_returns'])
    if sp500_comparison:
        print("[SUCCESS] S&P 500 comparison completed\n")
    else:
        print("WARNING: S&P 500 comparison failed\n")
    
    # Step 7: Get cluster summary
    print("Step 7: Generating cluster summary...")
    cluster_summary = optimizer.get_cluster_summary()
    if cluster_summary is not None:
        print(f"[SUCCESS] Cluster summary generated ({len(cluster_summary)} stocks)\n")
    
    # Step 8: Construct full portfolios for each risk tolerance
    print("Step 8: Constructing full portfolios for each risk tolerance...")
    selected_tickers = list(optimization_results['selected_stocks'].keys())
    full_portfolios = {}
    
    for tolerance in ['Conservative', 'Moderate', 'Aggressive']:
        try:
            full_portfolio = allocator.construct_full_portfolio(
                selected_stocks=selected_tickers,
                tolerance=tolerance,
                equal_weights=True
            )
            full_portfolios[tolerance] = full_portfolio
            print(f"[SUCCESS] {tolerance} portfolio constructed")
        except Exception as e:
            print(f"WARNING: Failed to construct {tolerance} portfolio: {e}")
    
    print()
    
    # Step 9: Save all results
    print("Step 9: Saving pre-computed results...")
    
    # Create results directory if it doesn't exist
    results_dir = 'Data/precomputed'
    os.makedirs(results_dir, exist_ok=True)
    
    # Extract SARIMA prediction data (avoid pickling the predictor object)
    sarima_data = None
    if optimizer.sarima_predictor:
        try:
            # Get mean predicted returns
            mean_pred_returns = optimizer.sarima_predictor.get_mean_predicted_returns()
            # Get confidence scores
            confidence_df = optimizer.sarima_predictor.get_prediction_confidence()
            # Get predictions DataFrame
            pred_df = optimizer.sarima_predictor.get_predicted_returns_dataframe()
            
            sarima_data = {
                'mean_predicted_returns': mean_pred_returns.to_dict() if mean_pred_returns is not None else None,
                'confidence_scores': confidence_df.to_dict('records') if confidence_df is not None else None,
                'predictions_dataframe': pred_df.to_dict() if pred_df is not None else None
            }
        except Exception as e:
            print(f"WARNING: Could not extract SARIMA data: {e}")
    
    # Prepare results dictionary
    precomputed_results = {
        'timestamp': datetime.now().isoformat(),
        'cluster_results': cluster_results,
        'optimization_results': optimization_results,
        'portfolio_metrics': portfolio_metrics,
        'sp500_comparison': sp500_comparison,
        'cluster_summary': cluster_summary,
        'sarima_predictions': sarima_predictions,
        'sarima_data': sarima_data,  # Extracted data instead of predictor object
        'full_portfolios': full_portfolios,
        'used_predictions': optimizer.use_predictions,
        'stock_data_columns': list(optimizer.stock_data.columns) if optimizer.stock_data is not None else [],
        'num_stocks': len(optimizer.stock_data.columns) if optimizer.stock_data is not None else 0
    }
    
    # Save using pickle
    results_file = os.path.join(results_dir, 'optimization_results.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump(precomputed_results, f)
    
    print(f"[SUCCESS] Results saved to {results_file}\n")
    
    # Also save a summary CSV for easy inspection
    if cluster_summary is not None:
        summary_file = os.path.join(results_dir, 'cluster_summary.csv')
        cluster_summary.to_csv(summary_file, index=False)
        print(f"[SUCCESS] Cluster summary saved to {summary_file}\n")
    
    # Print summary
    print("="*60)
    print("PRE-COMPUTATION COMPLETE")
    print("="*60)
    print(f"Completed at: {datetime.now()}\n")
    print("Summary:")
    print(f"  - Stocks analyzed: {precomputed_results['num_stocks']}")
    print(f"  - Clusters created: {cluster_results['num_clusters']}")
    print(f"  - Stocks selected: {len(optimization_results['selected_stocks'])}")
    print(f"  - SARIMA predictions: {len(sarima_predictions) if sarima_predictions else 0}")
    print(f"  - Portfolio Sharpe Ratio: {portfolio_metrics['metrics']['sharpe_ratio']:.3f}")
    print(f"  - Portfolio Annual Return: {portfolio_metrics['metrics']['annual_return']:.2%}")
    print(f"  - Full portfolios: {len(full_portfolios)}")
    print()
    print("Results are ready for the Streamlit app!")
    
    return True

if __name__ == "__main__":
    success = precompute_all_optimizations()
    if not success:
        print("\nPre-computation failed. Please check the errors above.")
        exit(1)
    else:
        print("\nPre-computation successful! You can now run the Streamlit app.")

