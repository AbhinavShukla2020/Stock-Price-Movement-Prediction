"""
Technical indicators module (RSI, MACD, etc.).
"""

import pandas as pd
from typing import Tuple


def calculate_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """
    Calculate Relative Strength Index (RSI).
    
    Args:
        prices: Series of closing prices
        window: RSI calculation window (default 14)
    
    Returns:
        Series of RSI values
    """
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi


def calculate_macd(prices: pd.Series, fast: int = 12, slow: int = 26, 
                   signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculate MACD (Moving Average Convergence Divergence).
    
    Args:
        prices: Series of closing prices
        fast: Fast EMA period (default 12)
        slow: Slow EMA period (default 26)
        signal: Signal line EMA period (default 9)
    
    Returns:
        Tuple of (MACD line, Signal line, Histogram)
    """
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    
    return macd_line, signal_line, histogram


def _calculate_indicators_single_stock(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate indicators for a single stock DataFrame."""
    df = df.copy()
    
    # Ensure Date is in index if not already
    if 'Date' in df.columns:
        df = df.set_index('Date')
    
    # Calculate RSI
    df['RSI'] = calculate_rsi(df['Close'], window=14)
    
    # Calculate MACD
    macd_line, signal_line, histogram = calculate_macd(df['Close'])
    df['MACD'] = macd_line
    df['MACD_Signal'] = signal_line
    df['MACD_Hist'] = histogram
    
    # Additional features
    df['Price_Change'] = df['Close'].pct_change()
    df['Volume_Change'] = df['Volume'].pct_change()
    
    # Moving averages
    df['MA_5'] = df['Close'].rolling(window=5).mean()
    df['MA_10'] = df['Close'].rolling(window=10).mean()
    df['MA_20'] = df['Close'].rolling(window=20).mean()
    
    # Price relative to moving averages
    df['Price_MA5_Ratio'] = df['Close'] / df['MA_5']
    df['Price_MA10_Ratio'] = df['Close'] / df['MA_10']
    df['Price_MA20_Ratio'] = df['Close'] / df['MA_20']
    
    # High-Low spread
    df['HL_Spread'] = (df['High'] - df['Low']) / df['Close']
    
    # Remove rows with NaN values (from rolling calculations)
    df = df.dropna()
    
    return df


def calculate_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate all technical indicators for a stock DataFrame.
    
    Args:
        df: DataFrame with OHLCV data, indexed by (Ticker, Date) or Date
    
    Returns:
        DataFrame with added technical indicator columns
    """
    df = df.copy()
    
    # Determine if multi-index (multiple stocks) or single stock
    if isinstance(df.index, pd.MultiIndex):
        # Group by ticker and calculate indicators for each
        result_dfs = []
        for ticker in df.index.get_level_values(0).unique():
            ticker_df = df.loc[ticker].copy()
            ticker_df = _calculate_indicators_single_stock(ticker_df)
            ticker_df['Ticker'] = ticker
            ticker_df = ticker_df.reset_index()
            ticker_df = ticker_df.set_index(['Ticker', 'Date'])
            result_dfs.append(ticker_df)
        return pd.concat(result_dfs, axis=0)
    else:
        return _calculate_indicators_single_stock(df)

