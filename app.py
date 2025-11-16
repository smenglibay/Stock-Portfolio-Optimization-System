import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pickle
import os
from helper import get_stock_names, get_asset_metadata
from portfolio_allocator import PortfolioAllocator
from portfolio_optimizer import PortfolioOptimizer
cached_stock_names = st.cache_data(get_stock_names, ttl = 3600)

def load_precomputed_results():
    """Load pre-computed optimization results if available"""
    results_file = 'Data/precomputed/optimization_results.pkl'
    if os.path.exists(results_file):
        try:
            with open(results_file, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Error loading precomputed results: {e}")
            return None
    return None


st.set_page_config(page_title="Stock Portfolio Optimization", layout="wide")

st.title("Stock Portfolio Optimization")

# Check if questionnaire is completed
# Users must complete the risk tolerance questionnaire before accessing portfolio recommendations
if 'questionnaire_completed' not in st.session_state:
    st.info("Welcome! Please complete the **Risk Tolerance Questionnaire** first to get your personalized portfolio recommendation.")
    st.markdown("""
    ### Getting Started:
    1. Go to **Risk Tolerance Questionnaire** page (in the sidebar)
    2. Answer the questions to determine your risk profile
    3. Return here to see your optimized portfolio
    """)
    st.stop()







### Tolerance ###

# Get tolerance from questionnaire or allow manual override
# Display user's risk profile from questionnaire results
if 'risk_tolerance' in st.session_state:
    default_tolerance = st.session_state['risk_tolerance']
    st.sidebar.success(f"Your Risk Profile: **{default_tolerance}**")
    st.sidebar.markdown(f"*Risk Score: {st.session_state.get('risk_score', 'N/A')}*")
else:
    default_tolerance = "Moderate"

tolerance = st.sidebar.selectbox("Tolerance (Override):", 
                                 ["Conservative","Moderate","Aggressive"],
                                 index=["Conservative","Moderate","Aggressive"].index(default_tolerance) if default_tolerance in ["Conservative","Moderate","Aggressive"] else 1)
st.sidebar.markdown('<p style="font-size:13px; color:white;">Want to retake the quiz? Check out Risk Tolerance Questionnaire Page</p>', unsafe_allow_html=True)


default_percentages = {
    "Conservative": [20,50,30],
    "Moderate": [60,35,5],
    "Aggressive": [80,15,5]
}


for key in ["bonds_percent","stock_percent","cash_percent","last_tolerance"]:
    if key not in st.session_state:
        st.session_state[key] = 0

if st.session_state.get("last_tolerance") != tolerance:
    st.session_state.bonds_percent = default_percentages[tolerance][0]
    st.session_state.stock_percent = default_percentages[tolerance][1]
    st.session_state.cash_percent = default_percentages[tolerance][2]
    st.session_state.last_tolerance = tolerance

bonds_percent = st.sidebar.number_input("Bonds Percentage", 
                        0, 
                        100,
                        step=1,
                        value = st.session_state.bonds_percent,
                        key="bonds_percent")
stock_percent = st.sidebar.number_input("Stock Percentage", 
                        0, 
                        100,
                        step=1,
                        value = st.session_state.stock_percent,
                        key="stock_percent")
cash_percent = 100-bonds_percent-stock_percent

if cash_percent <0:
    st.error("Sum of Bonds and Stocks is greater than 100%")
    cash_percent = 0

st.sidebar.markdown(f"""
                    <div style="
                    font-family: 'Sans-Serif';
                    font-size: 16px"> Cash Percent (Auto):
                    {cash_percent}</div>""",
                    unsafe_allow_html=True)
st.sidebar.write("")

# Note: Consider adding visual indication when tolerance is manually overridden


# Determine percentages - use optimized if available, otherwise use sidebar
percentages = [bonds_percent, stock_percent, cash_percent]
pie_title = 'Portfolio Allocation'

### Years ###

if False:
    if "range" not in st.session_state:
        st.session_state.range = [1990,2025]


    min_val, max_val = st.sidebar.slider("Years:",
                            1990,
                            2025,
                            tuple(st.session_state.range),
                            step=1,
                            key = "range_slider")

    min_input = st.sidebar.number_input("Beginning", 
                            1990, 
                            2025, 
                            min_val,
                            step=1)
    max_input = st.sidebar.number_input("Ending", 
                            1990, 
                            2025, 
                            max_val,
                            step=1)

    st.session_state.range = [min_input, max_input]






### Pie Chart ###


color_map = {
    "Bonds": "#ebe124",
    "Stock": "#2c32a0",
    "Cash Equivalents": "#d62727"
}


invest_order = ["Bonds","Stock","Cash Equivalents"]

# Initialize components
if 'allocator' not in st.session_state:
    st.session_state.allocator = PortfolioAllocator()
    st.session_state.allocator.load_all_data()

# Try to load pre-computed results first
if 'optimization_complete' not in st.session_state or 'precomputed_data' not in st.session_state:
    precomputed = load_precomputed_results()
    
    if precomputed:
        # Store precomputed data for later use
        st.session_state.precomputed_data = precomputed

# Update portfolio based on current tolerance if precomputed data exists
if 'precomputed_data' in st.session_state:
    user_tolerance = st.session_state.get('risk_tolerance', tolerance)
    precomputed = st.session_state.precomputed_data
    
    # Check if we need to update the portfolio for current tolerance
    if ('analysis_results' not in st.session_state or 
        st.session_state.analysis_results.get('tolerance_used') != user_tolerance):
        
        # Get full portfolio for user's tolerance
        full_portfolio = precomputed['full_portfolios'].get(user_tolerance)
        if not full_portfolio:
            # Fallback to Moderate if user's tolerance not available
            full_portfolio = precomputed['full_portfolios'].get('Moderate')
        
        # Store results in session state
        st.session_state.analysis_results = {
            'cluster_results': precomputed['cluster_results'],
            'optimization_results': precomputed['optimization_results'],
            'portfolio_metrics': precomputed['portfolio_metrics'],
            'sp500_comparison': precomputed['sp500_comparison'],
            'cluster_summary': precomputed['cluster_summary'],
            'sarima_predictions': precomputed.get('sarima_predictions'),
            'used_predictions': precomputed['used_predictions'],
            'full_portfolio': full_portfolio,
            'tolerance_used': user_tolerance,
            'precomputed': True,
            'timestamp': precomputed.get('timestamp')
        }
        st.session_state.optimization_complete = True
        
        # Update pie chart if full portfolio available
        if full_portfolio:
            allocation = full_portfolio['allocation']
            percentages = [
                allocation['bonds'] * 100,
                allocation['stocks'] * 100,
                allocation['safe'] * 100
            ]
            pie_title = 'Optimized Portfolio Allocation'

# If no pre-computed results, compute on the fly (fallback)
if 'precomputed_data' not in st.session_state and 'optimization_complete' not in st.session_state:
    if 'optimizer' not in st.session_state:
        st.session_state.optimizer = PortfolioOptimizer()
    
    if (st.session_state.allocator.stock_data is not None):
        with st.spinner("Computing optimized portfolio with SARIMA predictions... This may take several minutes. Consider running precompute_optimizations.py first for faster loading."):
            # Load stock data
            if st.session_state.optimizer.stock_data is None:
                st.session_state.optimizer.load_stock_data()
            
            # Perform clustering
            if st.session_state.optimizer.cluster_results is None:
                st.session_state.optimizer.perform_clustering()
            
            # Optimize with SARIMA predictions
            if st.session_state.optimizer.optimization_results is None:
                st.session_state.optimizer.optimize_risky_portfolio(
                    risk_free_rate=0.02,
                    use_predictions=True,
                    n_prediction_periods=30,
                    use_confidence_weighting=False
                )
            
            # Calculate portfolio metrics
            if st.session_state.optimizer.optimization_results:
                portfolio_metrics = st.session_state.optimizer.calculate_portfolio_metrics(equal_weights=True)
                if portfolio_metrics:
                    # Compare with S&P 500
                    st.session_state.optimizer.compare_with_sp500(portfolio_metrics['portfolio_returns'])
                    
                    # Get selected stocks for full portfolio construction
                    selected_tickers = list(st.session_state.optimizer.optimization_results['selected_stocks'].keys())
                    
                    # Construct full portfolio with bonds and safe investments based on tolerance
                    user_tolerance = st.session_state.get('risk_tolerance', tolerance)
                    full_portfolio = None
                    if (st.session_state.allocator.stock_data is not None and 
                        st.session_state.allocator.bond_data is not None and
                        st.session_state.allocator.safe_data is not None):
                        try:
                            full_portfolio = st.session_state.allocator.construct_full_portfolio(
                                selected_stocks=selected_tickers,
                                tolerance=user_tolerance,
                                equal_weights=True
                            )
                        except Exception as e:
                            print(f"Error constructing full portfolio: {e}")
                    
                    # Store results
                    st.session_state.analysis_results = {
                        'cluster_results': st.session_state.optimizer.cluster_results,
                        'optimization_results': st.session_state.optimizer.optimization_results,
                        'portfolio_metrics': portfolio_metrics,
                        'sp500_comparison': st.session_state.optimizer.sp500_comparison,
                        'cluster_summary': st.session_state.optimizer.get_cluster_summary(),
                        'sarima_predictions': st.session_state.optimizer.sarima_predictions,
                        'used_predictions': st.session_state.optimizer.use_predictions,
                        'full_portfolio': full_portfolio,
                        'tolerance_used': user_tolerance,
                        'precomputed': False
                    }
                    st.session_state.optimization_complete = True
                    st.success("Portfolio optimization complete!")
                    
                    # Update pie chart percentages if full portfolio is available
                    if full_portfolio:
                        allocation = full_portfolio['allocation']
                        percentages = [
                            allocation['bonds'] * 100,
                            allocation['stocks'] * 100,
                            allocation['safe'] * 100
                        ]
                        pie_title = 'Optimized Portfolio Allocation'

# Update percentages if optimized portfolio is available (if not already updated above)
if ('optimization_complete' in st.session_state and 
    'analysis_results' in st.session_state and
    'full_portfolio' in st.session_state.analysis_results and
    st.session_state.analysis_results['full_portfolio'] and
    pie_title == 'Portfolio Allocation'):
    allocation = st.session_state.analysis_results['full_portfolio']['allocation']
    percentages = [
        allocation['bonds'] * 100,
        allocation['stocks'] * 100,
        allocation['safe'] * 100
    ]
    pie_title = 'Optimized Portfolio Allocation'

# Create pie chart
invest_pie = pd.DataFrame({'Investment':["Bonds","Stock","Cash Equivalents"],
                    'Amount':percentages})
invest_pie = (invest_pie.set_index('Investment').reindex(invest_order, fill_value=0).reset_index())

fig = px.pie(invest_pie, names ='Investment',values='Amount', 
             color = 'Investment',
             category_orders={'Investment':invest_order}, 
             color_discrete_map=color_map,  
             template="plotly_white",
             title = pie_title)
fig.update_layout(width=400, height=400, 
                  legend=dict(orientation="h"),
                  margin=dict(t=100,b=10,l=10,r=10))

# Display portfolio
col1, col2 = st.columns([2,1])
with col1:
    st.subheader("Your Optimized Portfolio")
    
    # Display data loading status for all asset classes
    data_status = []
    if st.session_state.allocator.stock_data is not None:
        data_status.append(f"[OK] Stocks: {len(st.session_state.allocator.stock_data.columns)} loaded")
    else:
        data_status.append("[ERROR] Stocks: Not loaded")
    
    if st.session_state.allocator.bond_data is not None:
        data_status.append(f"[OK] Bonds: {len(st.session_state.allocator.bond_data.columns)} loaded")
    else:
        data_status.append("[ERROR] Bonds: Not loaded")
    
    if st.session_state.allocator.safe_data is not None:
        data_status.append(f"[OK] Safe Investments: {len(st.session_state.allocator.safe_data.columns)} loaded")
    else:
        data_status.append("[ERROR] Safe Investments: Not loaded")
    
    for status in data_status:
        st.write(status)
    
    # Display optimization status and results
    if 'optimization_complete' in st.session_state:
        st.success("Portfolio optimized using SARIMA predictions and ML clustering")
        
        # Get selected stocks
        if 'analysis_results' in st.session_state:
            results = st.session_state.analysis_results
            selected_tickers = list(results['optimization_results']['selected_stocks'].keys())
            st.write(f"**Selected {len(selected_tickers)} stocks from optimized clusters**")
            
            # Show full portfolio allocation if available
            if 'full_portfolio' in results and results['full_portfolio']:
                allocation = results['full_portfolio']['allocation']
                st.write("**Full Portfolio Allocation:**")
                st.write(f"- Stocks: {allocation['stocks']:.1%}")
                st.write(f"- Bonds: {allocation['bonds']:.1%}")
                st.write(f"- Safe Investments: {allocation['safe']:.1%}")
            
            # Show portfolio metrics
            if 'portfolio_metrics' in results:
                metrics = results['portfolio_metrics']['metrics']
                col_met1, col_met2, col_met3 = st.columns(3)
                with col_met1:
                    st.metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.3f}")
                with col_met2:
                    st.metric("Annual Return", f"{metrics['annual_return']:.2%}")
                with col_met3:
                    st.metric("Volatility", f"{metrics['annual_volatility']:.2%}")
    else:
        st.info("Portfolio optimization in progress or data not available. Click 'Refresh Data' if needed.")
    
with col2:
    st.plotly_chart(fig, use_container_width=False, theme=None)

# Display detailed charts and analysis if optimization is complete
if 'optimization_complete' in st.session_state and 'analysis_results' in st.session_state:
    results = st.session_state.analysis_results
    
    st.markdown("---")
    st.header("Portfolio Analysis & Performance")
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs([
        "Performance Metrics", 
        "Selected Stocks", 
        "S&P 500 Comparison",
        "Portfolio Composition"
    ])
    
    with tab1:
        if 'portfolio_metrics' in results:
            metrics = results['portfolio_metrics']['metrics']
            portfolio_returns = results['portfolio_metrics']['portfolio_returns']
            cumulative = results['portfolio_metrics']['cumulative_returns']
            
            # Key metrics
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
            st.subheader("Cumulative Returns Over Time")
            fig_cum = px.line(x=cumulative.index, y=cumulative.values,
                             title='Portfolio Cumulative Returns',
                             labels={'x': 'Date', 'y': 'Cumulative Return'})
            st.plotly_chart(fig_cum, use_container_width=True)
            
            # Returns distribution
            st.subheader("Returns Distribution")
            fig_dist = px.histogram(x=portfolio_returns.values,
                                   title='Daily Returns Distribution',
                                   labels={'x': 'Daily Return', 'y': 'Frequency'},
                                   nbins=50)
            st.plotly_chart(fig_dist, use_container_width=True)
    
    with tab2:
        if 'cluster_summary' in results and results['cluster_summary'] is not None:
            cluster_summary = results['cluster_summary']
            
            st.subheader("Selected Stocks from Each Cluster")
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
                fig_sharpe = px.bar(cluster_summary, 
                                   x='cluster_id', 
                                   y='sharpe_ratio',
                                   title='Sharpe Ratio by Cluster',
                                   labels={'cluster_id': 'Cluster ID', 'sharpe_ratio': 'Sharpe Ratio'})
                st.plotly_chart(fig_sharpe, use_container_width=True)
            
            with col2:
                # Return vs Volatility scatter
                fig_scatter = px.scatter(cluster_summary,
                                       x='volatility',
                                       y='annual_return',
                                       size='sharpe_ratio',
                                       hover_data=['ticker', 'name'],
                                       title='Return vs Volatility',
                                       labels={'volatility': 'Volatility', 'annual_return': 'Annual Return'})
                st.plotly_chart(fig_scatter, use_container_width=True)
    
    with tab3:
        if 'sp500_comparison' in results and results['sp500_comparison']:
            comparison = results['sp500_comparison']['comparison']
            
            st.subheader("Portfolio vs S&P 500")
            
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
            portfolio_cum = results['sp500_comparison']['portfolio_cumulative']
            sp500_cum = results['sp500_comparison']['sp500_cumulative']
            
            fig_compare = go.Figure()
            fig_compare.add_trace(go.Scatter(
                x=portfolio_cum.index,
                y=portfolio_cum.values,
                mode='lines',
                name='Optimized Portfolio',
                line=dict(color='blue', width=2)
            ))
            fig_compare.add_trace(go.Scatter(
                x=sp500_cum.index,
                y=sp500_cum.values,
                mode='lines',
                name='S&P 500',
                line=dict(color='orange', width=2)
            ))
            fig_compare.update_layout(
                title='Portfolio vs S&P 500 Cumulative Returns',
                xaxis_title='Date',
                yaxis_title='Cumulative Return',
                hovermode='x unified'
            )
            st.plotly_chart(fig_compare, use_container_width=True)
        else:
            st.info("S&P 500 comparison data not available")
    
    with tab4:
        if 'portfolio_metrics' in results:
            weights_df = pd.DataFrame({
                'Ticker': list(results['portfolio_metrics']['weights'].keys()),
                'Weight': list(results['portfolio_metrics']['weights'].values())
            }).sort_values('Weight', ascending=False)
            
            # Portfolio weights pie chart
            st.subheader("Portfolio Allocation by Stock")
            fig_pie = px.pie(weights_df, values='Weight', names='Ticker',
                            title='Portfolio Weights Distribution')
            st.plotly_chart(fig_pie, use_container_width=True)
            
            # Weights bar chart
            st.subheader("Stock Weights (Sorted)")
            fig_weights = px.bar(weights_df, x='Ticker', y='Weight',
                                title='Portfolio Weights by Stock',
                                labels={'Weight': 'Weight (%)'})
            fig_weights.update_xaxes(tickangle=45)
            st.plotly_chart(fig_weights, use_container_width=True)



#### Portfolio Details #######

# Show optimized portfolio stocks
if 'analysis_results' in st.session_state and 'optimization_results' in st.session_state.analysis_results:
    selected_tickers = list(st.session_state.analysis_results['optimization_results']['selected_stocks'].keys())
    if selected_tickers:
        stocks = cached_stock_names(selected_tickers)
        st.sidebar.subheader("Optimized Portfolio Stocks")
        st.sidebar.markdown(f"*{len(selected_tickers)} stocks selected from clusters*")
        for i, stock in enumerate(stocks, 1):
            st.sidebar.write(f"{i}. {stock}")
        
        # Show cluster summary if available
        if 'cluster_summary' in st.session_state.analysis_results:
            cluster_summary = st.session_state.analysis_results['cluster_summary']
            if cluster_summary is not None and len(cluster_summary) > 0:
                st.sidebar.markdown("---")
                st.sidebar.subheader("Portfolio Statistics")
                st.sidebar.write(f"**Clusters:** {len(cluster_summary)}")
                avg_sharpe = cluster_summary['sharpe_ratio'].mean()
                st.sidebar.write(f"**Avg Sharpe:** {avg_sharpe:.3f}")
else:
    st.sidebar.info("Complete questionnaire and wait for optimization to see selected stocks")

# Pre-compute and refresh buttons
st.sidebar.markdown("---")
st.sidebar.subheader("Data & Optimization")

if st.sidebar.button("Refresh Data", help="Re-download all data (may take several minutes)"):
    with st.spinner("Downloading data... This may take several minutes."):
        import subprocess
        import sys
        result = subprocess.run([sys.executable, "Gather_Data.py"], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            st.success("Data refreshed successfully!")
            # Clear optimization state
            if 'optimization_complete' in st.session_state:
                del st.session_state['optimization_complete']
            if 'analysis_results' in st.session_state:
                del st.session_state['analysis_results']
            # Reload data
            if 'allocator' in st.session_state:
                st.session_state.allocator.load_all_data()
            st.rerun()
        else:
            st.error(f"Error refreshing data: {result.stderr}")

if st.sidebar.button("Pre-compute Optimizations", help="Run all optimizations and save results (takes 5-10 minutes)"):
    with st.spinner("Pre-computing optimizations... This will take 5-10 minutes. Please wait..."):
        import subprocess
        import sys
        result = subprocess.run([sys.executable, "precompute_optimizations.py"], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            st.success("Pre-computation complete! Results saved.")
            # Clear state to reload pre-computed results
            if 'optimization_complete' in st.session_state:
                del st.session_state['optimization_complete']
            if 'analysis_results' in st.session_state:
                del st.session_state['analysis_results']
            st.rerun()
        else:
            st.error(f"Pre-computation failed: {result.stderr}")
            st.text("Output:")
            st.text(result.stdout)

# Show pre-computation status
precomputed_file = 'Data/precomputed/optimization_results.pkl'
if os.path.exists(precomputed_file):
    import datetime
    file_time = datetime.datetime.fromtimestamp(os.path.getmtime(precomputed_file))
    st.sidebar.success(f"Pre-computed results available\n*Last updated: {file_time.strftime('%Y-%m-%d %H:%M')}*")
else:
    st.sidebar.info("No pre-computed results found.\n*Click 'Pre-compute Optimizations' for faster loading*")



