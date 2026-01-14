"""
Data Fetcher Module
====================

This module handles downloading market data from external sources.

WHAT IS MARKET DATA?
--------------------
Market data consists of price and volume information for financial instruments.
The most common format is OHLCV (Open, High, Low, Close, Volume):

- Open:   The first price traded when the market opened that day
- High:   The highest price reached during the day
- Low:    The lowest price reached during the day  
- Close:  The last price traded when the market closed (most important!)
- Volume: How many shares/contracts were traded that day

WHY DOES THIS MATTER?
--------------------
- Close price: Most strategies use this for signals (end-of-day decision making)
- High/Low: Used for volatility measures and some indicators
- Volume: Confirms the strength of price movements (high volume = more conviction)

DATA SOURCES
------------
We use yfinance which pulls from Yahoo Finance. It's free but has limitations:
- May have occasional gaps or errors
- Delayed data (not real-time)
- Can be rate-limited

For serious trading, you'd want professional data sources (Bloomberg, Refinitiv, etc.)
"""

import os
from datetime import datetime
from typing import Optional

import pandas as pd
import yfinance as yf


class DataFetcher:
    """
    Fetches and caches market data from Yahoo Finance.
    
    Caching is important because:
    1. Reduces API calls (be a good citizen, don't hammer free APIs)
    2. Faster iteration when developing strategies
    3. Ensures reproducibility (same data for same tests)
    """
    
    def __init__(self, cache_dir: str = "data/raw"):
        """
        Initialize the data fetcher.
        
        Args:
            cache_dir: Directory to store downloaded data files
        """
        self.cache_dir = cache_dir
        # Create cache directory if it doesn't exist
        os.makedirs(cache_dir, exist_ok=True)
    
    def fetch(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV data for a symbol.
        
        Args:
            symbol: Stock ticker symbol (e.g., 'AAPL', 'SPY', 'MSFT')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            use_cache: If True, use cached data if available
            
        Returns:
            DataFrame with columns: Open, High, Low, Close, Volume
            Index is the date (DatetimeIndex)
            
        Example:
            >>> fetcher = DataFetcher()
            >>> df = fetcher.fetch('AAPL', '2023-01-01', '2023-12-31')
            >>> print(df.head())
                            Open    High     Low   Close    Volume
            Date
            2023-01-03    130.28  130.90  124.17  125.07  112117500
            ...
        """
        # Generate cache filename
        cache_file = self._get_cache_path(symbol, start_date, end_date)
        
        # Try to load from cache first
        if use_cache and os.path.exists(cache_file):
            print(f"📁 Loading {symbol} data from cache: {cache_file}")
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            return df
        
        # Download fresh data
        print(f"📡 Downloading {symbol} data from Yahoo Finance...")
        print(f"   Period: {start_date} to {end_date}")
        
        try:
            # yfinance Ticker object - represents a single stock
            ticker = yf.Ticker(symbol)
            
            # Download historical data
            # auto_adjust=True: Adjusts prices for stock splits and dividends
            # This is important! Without adjustment, a 2-for-1 stock split would
            # look like the price dropped 50% (which would mess up our signals)
            df = ticker.history(
                start=start_date,
                end=end_date,
                auto_adjust=True
            )
            
            if df.empty:
                raise ValueError(f"No data returned for {symbol}")
            
            # Keep only the columns we need
            # yfinance returns extra columns like Dividends, Stock Splits
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
            
            # Save to cache
            df.to_csv(cache_file)
            print(f"💾 Cached data to: {cache_file}")
            print(f"✅ Downloaded {len(df)} trading days of data")
            
            return df
            
        except Exception as e:
            raise RuntimeError(f"Failed to fetch data for {symbol}: {e}")
    
    def _get_cache_path(self, symbol: str, start_date: str, end_date: str) -> str:
        """
        Generate a unique cache filename for the data request.
        
        The filename includes all parameters so different requests
        get different cache files.
        """
        filename = f"{symbol}_{start_date}_{end_date}.csv"
        return os.path.join(self.cache_dir, filename)
    
    def clear_cache(self, symbol: Optional[str] = None):
        """
        Clear cached data files.
        
        Args:
            symbol: If provided, only clear cache for this symbol.
                   If None, clear all cached data.
        """
        import glob
        
        if symbol:
            pattern = os.path.join(self.cache_dir, f"{symbol}_*.csv")
        else:
            pattern = os.path.join(self.cache_dir, "*.csv")
        
        files = glob.glob(pattern)
        for f in files:
            os.remove(f)
            print(f"🗑️  Removed: {f}")
        
        print(f"Cleared {len(files)} cache file(s)")


# =============================================================================
# QUICK TEST - Run this file directly to test the fetcher
# =============================================================================
if __name__ == "__main__":
    # This code only runs when you execute this file directly:
    # python src/data/fetcher.py
    
    fetcher = DataFetcher()
    
    # Fetch some sample data
    df = fetcher.fetch("SPY", "2023-01-01", "2023-12-31")
    
    print("\n" + "="*50)
    print("DATA PREVIEW")
    print("="*50)
    print(f"\nShape: {df.shape} (rows, columns)")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nLast 5 rows:\n{df.tail()}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nBasic statistics:\n{df.describe()}")
