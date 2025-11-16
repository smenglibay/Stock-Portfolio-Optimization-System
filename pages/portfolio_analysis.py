"""
Portfolio Analysis Page
Displays cluster analysis, optimization results, and S&P 500 comparison
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from portfolio_optimizer import PortfolioOptimizer
from portfolio_allocator import PortfolioAllocator
import numpy as np

st.set_page_config(page_title="Portfolio Analysis", layout="wide")

st.title("Portfolio Analysis & Optimization")

# Initialize session state
if 'optimizer' not in st.session_state:
    st.session_state.optimizer = PortfolioOptimizer()
if 'allocator' not in st.session_state:
    st.session_state.allocator = PortfolioAllocator()
    st.session_state.allocator.load_all_data()

# Sidebar controls
st.sidebar.header("Analysis Settings")

risk_free_rate = st.sidebar.slider("Risk-Free Rate (%)", 0.0, 5.0, 2.0, 0.1) / 100
num_clusters = st.sidebar.number_input("Number of Clusters (0 for auto)", 0, 20, 0, 1)
equal_weights = st.sidebar.checkbox("Use Equal Weights", value=True)

# SARIMA Prediction Options
st.sidebar.markdown("---")
st.sidebar.subheader("SARIMA Prediction Options")
use_predictions = st.sidebar.checkbox("Use SARIMA Predictions", value=False, 
                                      help="Use predicted returns instead of historical returns")
n_prediction_periods = st.sidebar.number_input("Prediction Periods (days)", 10, 90, 30, 5,
                                               disabled=not use_predictions)
use_confidence_weighting = st.sidebar.checkbox("Weight by Prediction Confidence", value=False,
                                               disabled=not use_predictions)

run_analysis = st.sidebar.button("Run Portfolio Analysis", type="primary")

if run_analysis:
    progress_text = "Running portfolio analysis with SARIMA predictions..." if use_predictions else "Running portfolio analysis..."
    with st.spinner(progress_text + " This may take several minutes."):
        # Load data if not already loaded
        if st.session_state.optimizer.stock_data is None:
            st.session_state.optimizer.load_stock_data()
        
        # Perform clustering
        cluster_num = None if num_clusters == 0 else num_clusters
        st.session_state.optimizer.perform_clustering(num_clusters=cluster_num)
        
        # Optimize portfolio (with or without SARIMA predictions)
        st.session_state.optimizer.optimize_risky_portfolio(
            risk_free_rate=risk_free_rate,
            use_predictions=use_predictions,
            n_prediction_periods=n_prediction_periods,
            use_confidence_weighting=use_confidence_weighting
        )
        
        # Calculate portfolio metrics
        portfolio_metrics = st.session_state.optimizer.calculate_portfolio_metrics(equal_weights=equal_weights)
        
        if portfolio_metrics:
            # Compare with S&P 500
            st.session_state.optimizer.compare_with_sp500(portfolio_metrics['portfolio_returns'])
            
            # Get cluster summary
            cluster_summary = st.session_state.optimizer.get_cluster_summary()
            
            # Store results
            results = {
                'cluster_results': st.session_state.optimizer.cluster_results,
                'optimization_results': st.session_state.optimizer.optimization_results,
                'portfolio_metrics': portfolio_metrics,
                'sp500_comparison': st.session_state.optimizer.sp500_comparison,
                'cluster_summary': cluster_summary,
                'sarima_predictions': st.session_state.optimizer.sarima_predictions,
                'used_predictions': st.session_state.optimizer.use_predictions
            }
            
            st.session_state.analysis_results = results
            method = "SARIMA predictions" if use_predictions else "historical returns"
            st.success(f"Analysis complete! Used {method} for optimization.")
        else:
            st.error("Analysis failed. Please ensure data files are available.")
            results = None

# Display results if available
if 'analysis_results' in st.session_state:
    results = st.session_state.analysis_results
    
    # Display optimization method used
    if results.get('used_predictions'):
        st.info("Portfolio optimized using **SARIMA predictions** (forward-looking)")
    else:
        st.info("Portfolio optimized using **historical returns**")
    
    # Tabs for different views
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "SARIMA Predictions", 
        "Cluster Analysis", 
        "Selected Stocks", 
        "Portfolio Performance", 
        "S&P 500 Comparison"
    ])
    
    with tab1:
        st.header("SARIMA Predictions")
        
        if results.get('sarima_predictions') and results.get('used_predictions'):
            st.subheader("Prediction Summary")
            
            # Get prediction confidence
            if st.session_state.optimizer.sarima_predictor:
                confidence_df = st.session_state.optimizer.sarima_predictor.get_prediction_confidence()
                if confidence_df is not None:
                    st.write("**Prediction Confidence by Stock:**")
                    st.dataframe(
                        confidence_df.sort_values('confidence', ascending=False).head(20).style.format({
                            'mean_prediction': '{:.4f}',
                            'confidence': '{:.3f}'
                        }),
                        use_container_width=True
                    )
                    
                    # Confidence distribution
                    fig = px.histogram(confidence_df, x='confidence', 
                                     title='Distribution of Prediction Confidence',
                                     labels={'confidence': 'Confidence Score', 'count': 'Number of Stocks'})
                    st.plotly_chart(fig, use_container_width=True)
            
            # Show predicted returns for selected stocks
            if results.get('optimization_results'):
                selected_tickers = list(results['optimization_results']['selected_stocks'].keys())
                if st.session_state.optimizer.sarima_predictor:
                    pred_df = st.session_state.optimizer.sarima_predictor.get_predicted_returns_dataframe()
                    if pred_df is not None and len(selected_tickers) > 0:
                        available_tickers = [t for t in selected_tickers if t in pred_df.columns]
                        if available_tickers:
                            st.subheader("Predicted Returns for Selected Stocks")
                            selected_preds = pred_df[available_tickers]
                            
                            # Plot predicted returns
                            fig = px.line(selected_preds, 
                                        title='Predicted Daily Returns (Next 30 Days)',
                                        labels={'value': 'Predicted Return', 'index': 'Date'})
                            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("SARIMA predictions not available. Enable 'Use SARIMA Predictions' in the sidebar to see predictions.")
    
    with tab2:
        st.header("Stock Clustering Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Cluster Summary")
            st.write(f"**Number of Clusters:** {results['cluster_results']['num_clusters']}")
            st.write(f"**Total Stocks Analyzed:** {len(results['cluster_results']['assignments'])}")
            st.write(f"**Stocks Selected:** {len(results['optimization_results']['selected_stocks'])}")
        
        with col2:
            # Cluster size distribution
            cluster_sizes = {}
            for ticker, cluster_id in results['cluster_results']['assignments'].items():
                cluster_sizes[cluster_id] = cluster_sizes.get(cluster_id, 0) + 1
            
            cluster_df = pd.DataFrame({
                'Cluster ID': list(cluster_sizes.keys()),
                'Size': list(cluster_sizes.values())
            }).sort_values('Cluster ID')
            
            fig = px.bar(cluster_df, x='Cluster ID', y='Size', 
                        title='Stocks per Cluster',
                        labels={'Size': 'Number of Stocks'})
            st.plotly_chart(fig, use_container_width=True)
        
        # Correlation heatmap (sample)
        st.subheader("Correlation Matrix (Sample)")
        corr_matrix = results['cluster_results']['correlation_matrix']
        # Show subset for visualization
        sample_size = min(20, len(corr_matrix))
        corr_sample = corr_matrix.iloc[:sample_size, :sample_size]
        
        fig = px.imshow(corr_sample, 
                       labels=dict(x="Stock", y="Stock", color="Correlation"),
                       x=corr_sample.columns,
                       y=corr_sample.index,
                       color_continuous_scale='RdBu',
                       aspect="auto")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.header("Selected Stocks from Each Cluster")
        
        cluster_summary = results['cluster_summary']
        
        # Display table
        st.dataframe(
            cluster_summary.style.format({
                'sharpe_ratio': '{:.3f}',
                'annual_return': '{:.2%}',
                'volatility': '{:.2%}'
            }),
            use_container_width=True
        )
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Sharpe ratio by cluster
            fig = px.bar(cluster_summary, 
                        x='cluster_id', 
                        y='sharpe_ratio',
                        title='Sharpe Ratio by Cluster',
                        labels={'cluster_id': 'Cluster ID', 'sharpe_ratio': 'Sharpe Ratio'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Return vs Volatility scatter
            fig = px.scatter(cluster_summary,
                           x='volatility',
                           y='annual_return',
                           size='sharpe_ratio',
                           hover_data=['ticker', 'name'],
                           title='Return vs Volatility',
                           labels={'volatility': 'Volatility', 'annual_return': 'Annual Return'})
            st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.header("Portfolio Performance Metrics")
        
        portfolio_metrics = results['portfolio_metrics']
        metrics = portfolio_metrics['metrics']
        
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.3f}")
        with col2:
            st.metric("Annual Return", f"{metrics['annual_return']:.2%}")
        with col3:
            st.metric("Annual Volatility", f"{metrics['annual_volatility']:.2%}")
        with col4:
            st.metric("Max Drawdown", f"{metrics['max_drawdown']:.2%}")
        
        # Cumulative returns chart
        st.subheader("Cumulative Returns")
        cumulative = portfolio_metrics['cumulative_returns']
        fig = px.line(x=cumulative.index, y=cumulative.values,
                     title='Portfolio Cumulative Returns',
                     labels={'x': 'Date', 'y': 'Cumulative Return'})
        st.plotly_chart(fig, use_container_width=True)
        
        # Portfolio weights
        st.subheader("Portfolio Weights")
        weights_df = pd.DataFrame({
            'Ticker': list(portfolio_metrics['weights'].keys()),
            'Weight': list(portfolio_metrics['weights'].values())
        }).sort_values('Weight', ascending=False)
        
        fig = px.pie(weights_df, values='Weight', names='Ticker',
                    title='Portfolio Allocation by Stock')
        st.plotly_chart(fig, use_container_width=True)
    
    with tab5:
        st.header("S&P 500 Comparison")
        
        if results['sp500_comparison']:
            comparison = results['sp500_comparison']['comparison']
            
            # Comparison metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Portfolio Sharpe", f"{comparison['portfolio_sharpe']:.3f}",
                         delta=f"{comparison['portfolio_sharpe'] - comparison['sp500_sharpe']:.3f} vs S&P 500")
            with col2:
                st.metric("Portfolio Return", f"{comparison['portfolio_return']:.2%}",
                         delta=f"{comparison['outperformance']:.2%}")
            with col3:
                st.metric("Portfolio Volatility", f"{comparison['portfolio_volatility']:.2%}",
                         delta=f"{comparison['portfolio_volatility'] - comparison['sp500_volatility']:.2%}")
            
            # Cumulative returns comparison
            st.subheader("Cumulative Returns Comparison")
            portfolio_cum = results['sp500_comparison']['portfolio_cumulative']
            sp500_cum = results['sp500_comparison']['sp500_cumulative']
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=portfolio_cum.index,
                y=portfolio_cum.values,
                mode='lines',
                name='Optimized Portfolio',
                line=dict(color='blue', width=2)
            ))
            fig.add_trace(go.Scatter(
                x=sp500_cum.index,
                y=sp500_cum.values,
                mode='lines',
                name='S&P 500',
                line=dict(color='orange', width=2)
            ))
            fig.update_layout(
                title='Portfolio vs S&P 500 Cumulative Returns',
                xaxis_title='Date',
                yaxis_title='Cumulative Return',
                hovermode='x unified'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Performance comparison table
            st.subheader("Detailed Comparison")
            comparison_df = pd.DataFrame({
                'Metric': ['Sharpe Ratio', 'Annual Return', 'Volatility'],
                'Portfolio': [
                    comparison['portfolio_sharpe'],
                    comparison['portfolio_return'],
                    comparison['portfolio_volatility']
                ],
                'S&P 500': [
                    comparison['sp500_sharpe'],
                    comparison['sp500_return'],
                    comparison['sp500_volatility']
                ],
                'Difference': [
                    comparison['portfolio_sharpe'] - comparison['sp500_sharpe'],
                    comparison['outperformance'],
                    comparison['portfolio_volatility'] - comparison['sp500_volatility']
                ]
            })
            
            st.dataframe(
                comparison_df.style.format({
                    'Portfolio': '{:.4f}',
                    'S&P 500': '{:.4f}',
                    'Difference': '{:.4f}'
                }),
                use_container_width=True
            )
        else:
            st.warning("S&P 500 comparison data not available")
else:
    st.info("Click 'Run Portfolio Analysis' in the sidebar to begin analysis.")
    st.markdown("""
    ### Portfolio Analysis Features:
    
    1. **SARIMA Predictions**: View predicted future returns using time series forecasting
    2. **Cluster Analysis**: View how stocks are grouped based on correlation
    3. **Selected Stocks**: See which stocks were selected from each cluster based on Sharpe ratio
    4. **Portfolio Performance**: Analyze portfolio metrics and cumulative returns
    5. **S&P 500 Comparison**: Compare your optimized portfolio against the S&P 500 benchmark
    
    ### How it works:
    
    **With SARIMA Predictions (Recommended):**
    - SARIMA models are fitted to each stock's historical returns
    - Future returns are predicted for the next 30-90 days
    - Stocks are clustered using correlation-based hierarchical clustering
    - The best **predicted** Sharpe ratio stock is selected from each cluster
    - Portfolio is optimized based on forward-looking predictions
    
    **Without SARIMA Predictions:**
    - Stocks are clustered using correlation-based hierarchical clustering
    - The best historical Sharpe ratio stock is selected from each cluster
    - Portfolio metrics are calculated using equal or custom weights
    - Performance is compared against the S&P 500 index
    
    ### Workflow:
    1. **Download Data** → Run `Gather_Data.py` first (or use Refresh Data button)
    2. **Enable SARIMA** → Check "Use SARIMA Predictions" in sidebar (optional but recommended)
    3. **Run Analysis** → Click "Run Portfolio Analysis"
    4. **Review Results** → Explore predictions, clusters, and performance metrics
    """)

