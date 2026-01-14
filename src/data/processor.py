"""
Data Processor Module
======================

This module handles data cleaning and preprocessing.

WHY DO WE NEED DATA PROCESSING?
-------------------------------
Raw market data often has issues:
1. Missing values (market holidays, trading halts)
2. Outliers (data errors, flash crashes)
3. Different scales (price vs volume vs indicators)

Clean data is CRITICAL because:
- Garbage in = Garbage out
- Bad data creates false signals
- Can cause backtests to be unrealistic

COMMON DATA ISSUES
------------------
1. NaN values: Missing data points
2. Forward-looking bias: Using future data (NEVER do this!)
3. Survivorship bias: Only looking at stocks that still exist
4. Adjustment errors: Incorrect split/dividend adjustments
"""

import pandas as pd
import numpy as np
from typing import Optional, List


class DataProcessor:
    """
    Cleans and prepares market data for analysis.
    
    This class provides methods to:
    - Handle missing values
    - Add derived columns (returns, log returns)
    - Validate data quality
    """
    
    def __init__(self):
        """Initialize the data processor."""
        pass
    
    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Main processing pipeline - applies all cleaning steps.
        
        Args:
            df: Raw OHLCV DataFrame from DataFetcher
            
        Returns:
            Cleaned DataFrame with additional columns:
            - Returns: Simple percentage returns
            - Log_Returns: Logarithmic returns (better for statistics)
        """
        # Make a copy to avoid modifying the original
        df = df.copy()
        
        # Step 1: Validate the data
        self._validate(df)
        
        # Step 2: Handle missing values
        df = self._handle_missing(df)
        
        # Step 3: Add calculated columns
        df = self._add_returns(df)
        
        print(f"✅ Processed {len(df)} rows of data")
        return df
    
    def _validate(self, df: pd.DataFrame):
        """
        Validate that the data has the expected format.
        
        Raises ValueError if data is invalid.
        """
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        if len(df) == 0:
            raise ValueError("DataFrame is empty")
        
        # Check for any obviously wrong data
        if (df['Close'] <= 0).any():
            raise ValueError("Found non-positive close prices")
        
        if (df['Volume'] < 0).any():
            raise ValueError("Found negative volume")
        
        print(f"✓ Data validation passed")
    
    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the data.
        
        IMPORTANT: How you handle missing data matters!
        
        Options:
        1. Drop rows with NaN (what we do here) - safest, no made-up data
        2. Forward fill - use previous value (can introduce look-ahead bias if not careful)
        3. Interpolation - estimate missing values
        
        We use forward fill for OHLC (reasonable assumption that price carries forward)
        but drop any remaining NaN to be safe.
        """
        initial_len = len(df)
        
        # Count missing values before
        missing_before = df.isnull().sum().sum()
        
        if missing_before > 0:
            print(f"⚠️  Found {missing_before} missing values")
            
            # Forward fill - use the last known value
            # This simulates "if market didn't trade, price stays the same"
            df = df.fillna(method='ffill')
            
            # Drop any remaining NaN (e.g., at the start where there's no previous value)
            df = df.dropna()
            
            dropped = initial_len - len(df)
            if dropped > 0:
                print(f"   Dropped {dropped} rows with unfillable missing values")
        else:
            print(f"✓ No missing values found")
        
        return df
    
    def _add_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add return columns to the data.
        
        RETURNS 101:
        ------------
        Returns measure how much an investment gained or lost.
        
        Simple Return: (P_today - P_yesterday) / P_yesterday
            - Intuitive: "I made 5% today"
            - Problem: Not additive (5% + 5% ≠ 10% compounded)
        
        Log Return: ln(P_today / P_yesterday)
            - Less intuitive but mathematically nicer
            - Additive: log returns can be summed
            - Better for statistical analysis (more normally distributed)
            - Used in most academic finance
        
        For small returns, simple ≈ log return (they diverge for large moves)
        """
        # Simple percentage returns
        # pct_change() calculates (current - previous) / previous
        df['Returns'] = df['Close'].pct_change()
        
        # Log returns
        # np.log(today/yesterday) = np.log(today) - np.log(yesterday)
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # The first row will have NaN returns (no previous day)
        # We keep it but strategies should handle this
        
        return df
    
    def get_summary_stats(self, df: pd.DataFrame) -> dict:
        """
        Calculate summary statistics for the data.
        
        These stats help you understand the asset you're trading:
        - Is it volatile? (high std dev)
        - Is it trending up or down? (mean return)
        - Are there extreme moves? (min/max)
        
        Returns:
            Dictionary with summary statistics
        """
        if 'Returns' not in df.columns:
            df = self._add_returns(df)
        
        returns = df['Returns'].dropna()
        
        stats = {
            'total_days': len(df),
            'date_range': f"{df.index[0].date()} to {df.index[-1].date()}",
            'start_price': df['Close'].iloc[0],
            'end_price': df['Close'].iloc[-1],
            'total_return': (df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100,
            'mean_daily_return': returns.mean() * 100,
            'std_daily_return': returns.std() * 100,
            'min_daily_return': returns.min() * 100,
            'max_daily_return': returns.max() * 100,
            'positive_days': (returns > 0).sum(),
            'negative_days': (returns < 0).sum(),
            'avg_volume': df['Volume'].mean(),
        }
        
        # Annualized metrics (assuming 252 trading days per year)
        trading_days_per_year = 252
        stats['annualized_return'] = stats['mean_daily_return'] * trading_days_per_year
        stats['annualized_volatility'] = stats['std_daily_return'] * np.sqrt(trading_days_per_year)
        
        return stats
    
    def print_summary(self, df: pd.DataFrame):
        """Pretty print summary statistics."""
        stats = self.get_summary_stats(df)
        
        print("\n" + "="*50)
        print("📊 DATA SUMMARY")
        print("="*50)
        print(f"Period: {stats['date_range']}")
        print(f"Trading Days: {stats['total_days']}")
        print(f"\n💰 Price:")
        print(f"   Start: ${stats['start_price']:.2f}")
        print(f"   End:   ${stats['end_price']:.2f}")
        print(f"   Total Return: {stats['total_return']:.2f}%")
        print(f"\n📈 Returns:")
        print(f"   Mean Daily: {stats['mean_daily_return']:.4f}%")
        print(f"   Std Daily:  {stats['std_daily_return']:.4f}%")
        print(f"   Best Day:   {stats['max_daily_return']:.2f}%")
        print(f"   Worst Day:  {stats['min_daily_return']:.2f}%")
        print(f"\n📅 Win Rate:")
        print(f"   Up Days:   {stats['positive_days']} ({stats['positive_days']/stats['total_days']*100:.1f}%)")
        print(f"   Down Days: {stats['negative_days']} ({stats['negative_days']/stats['total_days']*100:.1f}%)")
        print(f"\n📊 Annualized:")
        print(f"   Return:     {stats['annualized_return']:.2f}%")
        print(f"   Volatility: {stats['annualized_volatility']:.2f}%")
        print("="*50)


# =============================================================================
# QUICK TEST
# =============================================================================
if __name__ == "__main__":
    from fetcher import DataFetcher
    
    # Fetch data
    fetcher = DataFetcher()
    df = fetcher.fetch("SPY", "2023-01-01", "2023-12-31")
    
    # Process it
    processor = DataProcessor()
    df = processor.process(df)
    
    # Show summary
    processor.print_summary(df)
    
    print("\nProcessed DataFrame:")
    print(df.head(10))
