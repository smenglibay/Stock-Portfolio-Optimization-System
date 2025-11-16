 Stock Portfolio Optimization System

A comprehensive portfolio optimization system that uses machine learning clustering and SARIMA time series forecasting to build optimized investment portfolios based on risk tolerance.

 Overview

This system helps investors build optimized portfolios by:
- Analyzing high-volume stocks using correlation-based clustering
- Using SARIMA models to predict future returns
- Selecting the best-performing stocks from each cluster
- Constructing balanced portfolios with stocks, bonds, and safe investments
- Comparing portfolio performance against the S&P 500 benchmark

 Features

- Risk Tolerance Assessment: Interactive questionnaire to determine investor risk profile
- ML-Based Clustering: Groups stocks by correlation to ensure diversification
- SARIMA Predictions: Forward-looking return predictions using time series analysis
- Portfolio Optimization: Selects optimal stocks based on predicted Sharpe ratios
- Full Portfolio Construction: Combines stocks, bonds, and safe investments based on risk tolerance
- Performance Analytics: Comprehensive charts and metrics including S&P 500 comparison
- Pre-computation Support: Fast loading with pre-computed optimization results

 Installation

 Prerequisites

- Python 3.8 or higher
- pip package manager

 Setup Steps

1. Clone or download the repository

2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. Get a Finnhub API key (optional, for stock symbol data):
   - Sign up at [finnhub.io](https://finnhub.io) for a free API key
   - Update the `api_key` variable in `Gather_Data.py` if needed

 Usage

 Step 1: Download Data

First, you need to download the financial data. This includes:
- High-volume stocks (target: 100 stocks)
- Bond ETFs and Treasury bonds
- Safe investment ETFs (Treasury bills)

Option A: Using the script directly
```bash
python Gather_Data.py
```

Option B: Using the Streamlit app
- Launch the app and click "Refresh Data" in the sidebar

Note: Data collection may take 10-30 minutes depending on API rate limits. The script will:
- Filter stocks by trading volume and market capitalization
- Download close prices for the past 2 years (2023 to present)
- Save all data to CSV files in the `Data/` directory

 Step 2: Pre-compute Optimizations (Recommended)

For faster app loading, pre-compute all optimizations:

```bash
python precompute_optimizations.py
```

This script will:
- Load all stock data
- Perform correlation-based clustering
- Generate SARIMA predictions for all stocks
- Optimize portfolio using predicted returns
- Calculate portfolio metrics
- Compare with S&P 500
- Construct portfolios for all risk tolerances (Conservative, Moderate, Aggressive)
- Save results to `Data/precomputed/optimization_results.pkl`

Expected runtime: 5-10 minutes

 Step 3: Launch the Streamlit App

```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

 Step 4: Complete the Risk Tolerance Questionnaire

1. Navigate to the "Risk Tolerance Questionnaire" page in the sidebar
2. Answer all 8 questions about your investment goals, timeframe, and risk preferences
3. Click "Submit" to save your risk profile
4. Your risk tolerance will be classified as: Conservative, Moderate, or Aggressive

 Step 5: View Your Optimized Portfolio

1. Return to the main page
2. The app will automatically:
   - Load pre-computed results (if available) or compute on-the-fly
   - Display your optimized portfolio based on your risk tolerance
   - Show portfolio allocation, selected stocks, and performance metrics

 Understanding the Results

 Main Dashboard

- Portfolio Allocation Pie Chart: Shows the distribution of stocks, bonds, and safe investments
- Selected Stocks: Lists the optimized stocks selected from each cluster
- Key Metrics: Sharpe ratio, annual return, and volatility

 Analysis Tabs

1. Performance Metrics
   - Cumulative returns over time
   - Returns distribution histogram
   - Key performance indicators

2. Selected Stocks
   - Detailed table of selected stocks with metrics
   - Sharpe ratio by cluster visualization
   - Return vs volatility scatter plot

3. S&P 500 Comparison
   - Side-by-side performance comparison
   - Cumulative returns comparison chart
   - Outperformance metrics

4. Portfolio Composition
   - Stock weight distribution
   - Individual stock allocation percentages

 How It Works

 Data Collection (`Gather_Data.py`)

1. Connects to Finnhub API to get US stock symbols
2. Filters stocks by minimum trading volume (1,000,000) and market cap
3. Scores stocks based on normalized volume and market cap
4. Selects top 100 stocks
5. Downloads close prices for stocks, bonds, and safe investments from 2023 to present

 Portfolio Optimization (`portfolio_optimizer.py`)

1. Clustering: Uses hierarchical clustering based on correlation matrices to group similar stocks
2. SARIMA Predictions: Fits auto-ARIMA models to predict future returns for each stock
3. Stock Selection: From each cluster, selects the stock with the best predicted Sharpe ratio
4. Metrics Calculation: Computes portfolio-level metrics including Sharpe ratio, returns, and volatility

 Portfolio Allocation (`portfolio_allocator.py`)

1. Takes optimized stock selection
2. Allocates assets based on risk tolerance:
   - Conservative: 20% stocks, 50% bonds, 30% safe investments
   - Moderate: 60% stocks, 35% bonds, 5% safe investments
   - Aggressive: 80% stocks, 15% bonds, 5% safe investments
3. Constructs the final portfolio with all asset classes

 File Structure

```
Stock-Portfolio-Optimization-System/
├── app.py                           Main Streamlit application
├── Gather_Data.py                   Data collection script
├── precompute_optimizations.py      Pre-computation script
├── portfolio_optimizer.py           Portfolio optimization logic
├── portfolio_allocator.py           Portfolio allocation logic
├── helper.py                        Utility functions
├── sarima_predictor.py              SARIMA time series forecasting
├── requirements.txt                 Python dependencies
├── README.md                        This file
├── Data/                            Data directory
│   ├── high_volume_stocks.csv       Stock price data
│   ├── bonds_data.csv               Bond price data
│   ├── safe_investments.csv         Safe investment data
│   ├── metadata/                    Asset metadata
│   └── precomputed/                 Pre-computed results
│       ├── optimization_results.pkl
│       └── cluster_summary.csv
└── pages/                           Streamlit pages
    ├── risk_tolerance_questionaire.py
    └── portfolio_analysis.py
```

 Configuration

 Adjusting Stock Selection

Edit `Gather_Data.py`:
- `target_stock_count`: Change from 100 to desired number
- `min_volume`: Adjust minimum trading volume threshold
- `start_date`: Modify date range for historical data

 Adjusting Optimization Parameters

Edit `precompute_optimizations.py` or `app.py`:
- `risk_free_rate`: Default 0.02 (2% annual)
- `n_prediction_periods`: Number of days for SARIMA predictions (default: 30)
- `use_confidence_weighting`: Enable/disable confidence-based weighting

 Troubleshooting

 Data Collection Issues

- Rate Limiting: If you see "Too Many Requests" errors, wait a few minutes and try again
- Missing Data: Some stocks may not have data available. The system automatically filters these out
- API Key: Ensure your Finnhub API key is valid (free tier is sufficient)

 Optimization Issues

- SARIMA Failures: If SARIMA predictions fail, the system falls back to historical returns
- S&P 500 Comparison: May fail due to rate limiting. This doesn't affect portfolio optimization
- Insufficient Data: Stocks with less than 50 data points are automatically filtered

 App Loading Issues

- Slow Loading: Run `precompute_optimizations.py` first for faster loading
- Missing Results: Ensure data files exist in the `Data/` directory
- Session Errors: Refresh the page or clear browser cache

 Technical Details

 Clustering Method

- Uses hierarchical clustering with Ward linkage
- Distance metric: 1 - correlation coefficient
- Optimal cluster count determined via elbow method
- Maximum clusters: 10

 SARIMA Model

- Auto-ARIMA parameter selection (pmdarima library)
- Parameters: p, d, q (max 3), seasonal=False
- Forecast horizon: 30 days
- Confidence intervals used for prediction confidence scoring

 Portfolio Metrics

- Sharpe Ratio: Risk-adjusted return measure
- Annual Return: Annualized mean return
- Volatility: Annualized standard deviation
- Max Drawdown: Maximum peak-to-trough decline

 Dependencies

See `requirements.txt` for complete list. Key packages:
- streamlit: Web application framework
- pandas, numpy: Data manipulation
- yfinance: Financial data download
- finnhub-python: Stock symbol data
- plotly: Interactive visualizations
- scipy: Clustering algorithms
- statsmodels, pmdarima: SARIMA time series models

 Notes

- Historical data is for the past 2 years (2023-present)
- Only close prices are collected (not OHLCV)
- Portfolio optimization uses equal weights for selected stocks
- Results are based on historical data and predictions - not financial advice
- Always consult with a financial advisor before making investment decisions

 License

This project is for educational purposes.

 Support

For issues or questions, please check:
1. Ensure all dependencies are installed
2. Verify data files exist in `Data/` directory
3. Check that pre-computation completed successfully
4. Review error messages in the terminal/console
