"""
Data fetching module for S&P 500 stock data using yfinance.
"""

import yfinance as yf
import pandas as pd
from typing import List, Optional
import time


def get_sp500_tickers() -> List[str]:
    """
    Fetch list of S&P 500 ticker symbols.
    
    Returns:
        List of ticker symbols
    """
    try:
        # Fetch S&P 500 list from Wikipedia
        table = pd.read_html('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies')
        df = table[0]
        tickers = df['Symbol'].tolist()
        # Replace dots with hyphens for yfinance compatibility
        tickers = [ticker.replace('.', '-') for ticker in tickers]
        return tickers
    except Exception as e:
        print(f"Error fetching S&P 500 list: {e}")
        # Fallback to a sample of popular S&P 500 stocks
        return ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'V', 'JNJ']


def fetch_stock_data(ticker: str, period: str = "2y", interval: str = "1d") -> Optional[pd.DataFrame]:
    """
    Fetch historical stock data for a given ticker.
    
    Args:
        ticker: Stock ticker symbol
        period: Period to fetch (1y, 2y, 5y, etc.)
        interval: Data interval (1d, 1h, etc.)
    
    Returns:
        DataFrame with OHLCV data or None if fetch fails
    """
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)
        
        if df.empty:
            return None
        
        # Ensure we have required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in df.columns for col in required_cols):
            return None
        
        # Remove any rows with missing data
        df = df.dropna()
        
        if len(df) < 100:  # Need sufficient data
            return None
        
        return df
    
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None


def fetch_multiple_stocks(tickers: List[str], period: str = "2y", 
                          max_stocks: Optional[int] = None) -> pd.DataFrame:
    """
    Fetch data for multiple stocks and combine into a single DataFrame.
    
    Args:
        tickers: List of ticker symbols
        period: Period to fetch
        max_stocks: Maximum number of stocks to fetch (None for all)
    
    Returns:
        DataFrame with multi-index (ticker, date) containing all stock data
    """
    if max_stocks:
        tickers = tickers[:max_stocks]
    
    all_data = []
    
    print(f"Fetching data for {len(tickers)} stocks...")
    for i, ticker in enumerate(tickers):
        print(f"Fetching {ticker} ({i+1}/{len(tickers)})...", end='\r')
        df = fetch_stock_data(ticker, period=period)
        
        if df is not None:
            df['Ticker'] = ticker
            df = df.reset_index()
            df = df.set_index(['Ticker', 'Date'])
            all_data.append(df)
        
        # Rate limiting to avoid API issues
        time.sleep(0.1)
    
    print("\nData fetching complete!")
    
    if not all_data:
        raise ValueError("No data was successfully fetched")
    
    combined_df = pd.concat(all_data, axis=0)
    return combined_df

