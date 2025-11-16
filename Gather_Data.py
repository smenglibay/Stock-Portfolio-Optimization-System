import finnhub
import yfinance as yf
import time
import pandas as pd
import os
from datetime import datetime

# Configuration parameters for data collection
# API key for Finnhub (free tier available at finnhub.io)
api_key = "d40ov09r01qqo3qj3lj0d40ov09r01qqo3qj3ljg"
# Date range for historical data collection (past 2 years)
start_date = "2023-01-01"
end_date = datetime.now().strftime("%Y-%m-%d")
# Batch processing parameters
batch_size = 10  # Number of stocks to download per batch
target_stock_count = 100  # Target number of high-volume stocks to select
min_volume = 1000000  # Minimum daily trading volume threshold for stock selection

# Create Data directory if it doesn't exist
os.makedirs("Data", exist_ok=True)
os.makedirs("Data/metadata", exist_ok=True)

def get_high_volume_stocks():
    """
    Filter stocks by trading volume and market capitalization.
    Returns the top target_stock_count stocks based on combined volume and market cap scores.
    
    Returns:
        List of stock tickers (str)
    """
    print("Connecting to Finnhub API to retrieve United States stock symbols...")
    finnhub_client = finnhub.Client(api_key=api_key)
    us_stock_data = finnhub_client.stock_symbols('US')
    print(f"There are a total of {len(us_stock_data)} US Stocks")
    
    # Filter stocks with volume and market cap data
    stock_info = []
    print("Filtering stocks by volume and market cap...")
    
    for i, stock in enumerate(us_stock_data):
        if i % 100 == 0:
            print(f"Processing stock {i}/{len(us_stock_data)}...")
        
        ticker = stock['displaySymbol']
        try:
            ticker_obj = yf.Ticker(ticker)
            info = ticker_obj.info
            
            # Get volume and market cap
            volume = info.get('averageVolume', 0) or info.get('volume', 0) or 0
            market_cap = info.get('marketCap', 0) or 0
            
            # Filter by minimum volume
            if volume >= min_volume and market_cap > 0:
                stock_info.append({
                    'ticker': ticker,
                    'name': info.get('shortName') or info.get('longName', ticker),
                    'volume': volume,
                    'market_cap': market_cap,
                    'sector': info.get('sector', 'Unknown'),
                    'industry': info.get('industry', 'Unknown')
                })
            
            time.sleep(0.1)  # Rate limiting
            
        except Exception as e:
            continue
    
    # Create DataFrame and calculate combined score
    df = pd.DataFrame(stock_info)
    if len(df) == 0:
        print("No stocks found with volume/market cap filters. Using all stocks...")
        return [stock['displaySymbol'] for stock in us_stock_data[:target_stock_count]]
    
    # Normalize volume and market cap for scoring
    df['volume_score'] = (df['volume'] - df['volume'].min()) / (df['volume'].max() - df['volume'].min() + 1)
    df['market_cap_score'] = (df['market_cap'] - df['market_cap'].min()) / (df['market_cap'].max() - df['market_cap'].min() + 1)
    df['combined_score'] = df['volume_score'] + df['market_cap_score']
    
    # Select top stocks
    top_stocks = df.nlargest(target_stock_count, 'combined_score')
    
    # Save metadata
    metadata = top_stocks[['ticker', 'name', 'volume', 'market_cap', 'sector', 'industry']].copy()
    metadata.to_csv('Data/metadata/stocks_metadata.csv', index=False)
    
    print(f"Selected {len(top_stocks)} high-volume stocks")
    return top_stocks['ticker'].tolist()

def download_stock_data(tickers):
    """
    Download historical close prices for a list of stock tickers.
    Data is downloaded in batches to avoid API rate limits.
    
    Parameters:
        tickers: List of stock ticker symbols
        
    Returns:
        DataFrame with close prices (columns = tickers, index = dates)
    """
    print(f"\nDownloading stock data for {len(tickers)} stocks...")
    all_data = []
    batch_count = 1
    total_batch = (len(tickers) + batch_size - 1) // batch_size
    
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i+batch_size]
        try:
            df = yf.download(batch, start=start_date, end=end_date, auto_adjust=False, progress=False)
            if 'Close' in df.columns:
                temp_df = df['Close'].copy()
                all_data.append(temp_df)
            print(f"Finished Batch: {batch_count}/{total_batch}")
            batch_count += 1
            time.sleep(1)
        except Exception as e:
            print(f"Error downloading batch {batch_count}: {e}")
            batch_count += 1
            continue
    
    if all_data:
        main_df = pd.concat(all_data, axis=1)
        main_df.to_csv("Data/high_volume_stocks.csv")
        print(f"Saved stock data to Data/high_volume_stocks.csv ({len(main_df.columns)} stocks)")
        return main_df
    return None

def download_bonds_data():
    """
    Download historical close prices for bond ETFs and Treasury bond proxies.
    Includes a mix of bond ETFs (TLT, AGG, BND, LQD, HYG) and Treasury proxies (^TNX, ^TYX).
    
    Returns:
        DataFrame with bond close prices (columns = bond tickers, index = dates)
    """
    print("\nDownloading bonds data...")
    
    # Bond ETFs
    bond_etfs = {
        'TLT': '20+ Year Treasury Bond ETF',
        'AGG': 'Total Bond Market ETF',
        'BND': 'Vanguard Total Bond Market ETF',
        'LQD': 'Investment Grade Corporate Bond ETF',
        'HYG': 'High Yield Corporate Bond ETF'
    }
    
    # Treasury bonds (using ETFs as proxies)
    treasury_bonds = {
        '^TNX': '10-Year Treasury Note',
        '^TYX': '30-Year Treasury Bond'
    }
    
    all_bonds = {**bond_etfs, **treasury_bonds}
    bond_tickers = list(all_bonds.keys())
    
    try:
        df = yf.download(bond_tickers, start=start_date, end=end_date, auto_adjust=False, progress=False)
        if 'Close' in df.columns:
            bond_df = df['Close'].copy()
            bond_df.to_csv("Data/bonds_data.csv")
            
            # Save metadata
            metadata = pd.DataFrame({
                'ticker': bond_tickers,
                'name': [all_bonds[t] for t in bond_tickers],
                'type': ['ETF' if t in bond_etfs else 'Treasury' for t in bond_tickers]
            })
            metadata.to_csv('Data/metadata/bonds_metadata.csv', index=False)
            
            print(f"Saved bonds data to Data/bonds_data.csv ({len(bond_df.columns)} bonds)")
            return bond_df
    except Exception as e:
        print(f"Error downloading bonds data: {e}")
    
    return None

def download_safe_investments_data():
    """
    Download historical close prices for Treasury bill ETFs.
    Includes SHV, BIL, and SGOV which track short-term Treasury bills.
    
    Returns:
        DataFrame with safe investment close prices (columns = ETF tickers, index = dates)
    """
    print("\nDownloading safe investments data...")
    
    safe_etfs = {
        'SHV': 'Short Treasury Bond ETF',
        'BIL': 'SPDR Bloomberg 1-3 Month T-Bill ETF',
        'SGOV': 'iShares 0-3 Month Treasury Bond ETF'
    }
    
    tickers = list(safe_etfs.keys())
    
    try:
        df = yf.download(tickers, start=start_date, end=end_date, auto_adjust=False, progress=False)
        if 'Close' in df.columns:
            safe_df = df['Close'].copy()
            safe_df.to_csv("Data/safe_investments.csv")
            
            # Save metadata
            metadata = pd.DataFrame({
                'ticker': tickers,
                'name': [safe_etfs[t] for t in tickers],
                'type': ['Treasury Bill ETF'] * len(tickers)
            })
            metadata.to_csv('Data/metadata/safe_metadata.csv', index=False)
            
            print(f"Saved safe investments data to Data/safe_investments.csv ({len(safe_df.columns)} assets)")
            return safe_df
    except Exception as e:
        print(f"Error downloading safe investments data: {e}")
    
    return None

if __name__ == "__main__":
    print("=" * 60)
    print("Portfolio Data Collection System")
    print("=" * 60)
    
    # Get high-volume stocks
    stock_tickers = get_high_volume_stocks()
    
    # Download all data
    stock_data = download_stock_data(stock_tickers)
    bond_data = download_bonds_data()
    safe_data = download_safe_investments_data()
    
    print("\n" + "=" * 60)
    print("Data collection complete!")
    print("=" * 60)

