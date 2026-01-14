"""
Technical Indicators Module
============================

Technical indicators are mathematical calculations based on price and volume.
They help traders identify patterns, trends, and potential reversals.

TYPES OF INDICATORS:
-------------------
1. Trend Indicators (follow the trend)
   - Moving Averages (SMA, EMA)
   - MACD
   
2. Momentum Indicators (measure speed of price changes)
   - RSI (what we're using!)
   - Stochastic Oscillator
   - Rate of Change (ROC)
   
3. Volatility Indicators (measure price fluctuation)
   - Bollinger Bands
   - ATR (Average True Range)
   
4. Volume Indicators
   - OBV (On Balance Volume)
   - Volume Moving Average

WHY RSI?
--------
RSI (Relative Strength Index) is perfect for beginners because:
1. Bounded between 0-100 (easy to interpret)
2. Clear overbought/oversold levels
3. Works on any timeframe
4. Widely used and studied
"""

import pandas as pd
import numpy as np
from typing import Optional


def calculate_sma(data: pd.Series, period: int) -> pd.Series:
    """
    Calculate Simple Moving Average (SMA).
    
    SMA = Average of last N prices
    
    The SMA gives equal weight to all prices in the window.
    It's a lagging indicator (based on past data).
    
    Args:
        data: Price series (typically Close prices)
        period: Number of periods to average
        
    Returns:
        Series with SMA values
        
    Example:
        If prices are [10, 11, 12, 13, 14] and period=3:
        SMA at position 2 = (10+11+12)/3 = 11
        SMA at position 3 = (11+12+13)/3 = 12
        SMA at position 4 = (12+13+14)/3 = 13
    """
    return data.rolling(window=period).mean()


def calculate_ema(data: pd.Series, period: int) -> pd.Series:
    """
    Calculate Exponential Moving Average (EMA).
    
    EMA gives more weight to recent prices, making it more responsive
    to new information than SMA.
    
    The weight (smoothing factor) = 2 / (period + 1)
    
    Args:
        data: Price series
        period: Number of periods
        
    Returns:
        Series with EMA values
        
    Why use EMA over SMA?
    - Reacts faster to price changes
    - Better for short-term trading
    - Used in many other indicators (like MACD)
    """
    return data.ewm(span=period, adjust=False).mean()


def calculate_rsi(data: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculate the Relative Strength Index (RSI).
    
    =========================================================================
    RSI DEEP DIVE - Understanding the Math
    =========================================================================
    
    RSI was developed by J. Welles Wilder Jr. and introduced in his 1978 book
    "New Concepts in Technical Trading Systems".
    
    THE FORMULA:
    -----------
    RSI = 100 - (100 / (1 + RS))
    
    Where:
    RS (Relative Strength) = Average Gain / Average Loss
    
    STEP BY STEP:
    ------------
    1. Calculate daily price changes
       Change = Today's Close - Yesterday's Close
       
    2. Separate gains and losses
       Gain = Change if Change > 0, else 0
       Loss = |Change| if Change < 0, else 0
       
    3. Calculate average gain and loss over the period
       First average: Simple average of first N gains/losses
       Subsequent: Smoothed using Wilder's method:
           Avg = (Previous Avg × (period-1) + Current Value) / period
       
    4. Calculate RS and RSI
       RS = Avg Gain / Avg Loss
       RSI = 100 - (100 / (1 + RS))
    
    INTERPRETATION:
    --------------
    RSI ranges from 0 to 100:
    
    - RSI > 70: OVERBOUGHT
      The asset has risen "too much, too fast"
      May be due for a pullback
      Consider selling or taking profits
      
    - RSI < 30: OVERSOLD  
      The asset has fallen "too much, too fast"
      May be due for a bounce
      Consider buying
      
    - RSI = 50: Neutral
      No clear momentum either way
    
    IMPORTANT CAVEATS:
    -----------------
    1. RSI can stay overbought/oversold for extended periods in strong trends
    2. Works best in ranging (sideways) markets
    3. Not a standalone system - often combined with other indicators
    4. Different assets may need different thresholds
    
    Args:
        data: Price series (typically Close prices)
        period: RSI period (default 14, as Wilder originally designed)
        
    Returns:
        Series with RSI values (0-100)
    """
    # Step 1: Calculate price changes
    delta = data.diff()
    
    # Step 2: Separate gains and losses
    # gains: positive changes, losses: absolute value of negative changes
    gains = delta.copy()
    losses = delta.copy()
    
    gains[gains < 0] = 0  # Set negative values to 0
    losses[losses > 0] = 0  # Set positive values to 0
    losses = losses.abs()  # Make losses positive
    
    # Step 3: Calculate smoothed averages using Wilder's method
    # Wilder's smoothing is equivalent to EMA with alpha = 1/period
    # This is done using ewm with com (center of mass) = period - 1
    avg_gain = gains.ewm(com=period-1, min_periods=period).mean()
    avg_loss = losses.ewm(com=period-1, min_periods=period).mean()
    
    # Step 4: Calculate RS and RSI
    # Add small epsilon to avoid division by zero
    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    
    return rsi


def calculate_rsi_signals(
    rsi: pd.Series,
    oversold: float = 30,
    overbought: float = 70
) -> pd.Series:
    """
    Generate trading signals based on RSI levels.
    
    Signal values:
    - 1: BUY signal (RSI crossed below oversold, potential reversal up)
    - -1: SELL signal (RSI crossed above overbought, potential reversal down)
    - 0: No signal (hold current position)
    
    Note: We look for CROSSES, not just levels. This means:
    - BUY when RSI goes from below 30 to above 30 (leaving oversold)
    - SELL when RSI goes from above 70 to below 70 (leaving overbought)
    
    Why crosses instead of levels?
    - Reduces whipsaws (rapid back-and-forth signals)
    - Confirms the reversal is underway
    - More conservative approach
    
    Args:
        rsi: RSI values
        oversold: Oversold threshold (buy when crossing above)
        overbought: Overbought threshold (sell when crossing below)
        
    Returns:
        Series with signal values (-1, 0, or 1)
    """
    signals = pd.Series(0, index=rsi.index)
    
    # Find where RSI crosses above oversold (potential buy)
    # Previous RSI was below threshold, current is above
    buy_signal = (rsi.shift(1) < oversold) & (rsi >= oversold)
    
    # Find where RSI crosses below overbought (potential sell)
    # Previous RSI was above threshold, current is below
    sell_signal = (rsi.shift(1) > overbought) & (rsi <= overbought)
    
    signals[buy_signal] = 1
    signals[sell_signal] = -1
    
    return signals


def calculate_bollinger_bands(
    data: pd.Series,
    period: int = 20,
    num_std: float = 2.0
) -> tuple:
    """
    Calculate Bollinger Bands (bonus indicator for reference).
    
    Bollinger Bands consist of:
    - Middle Band: SMA of the price
    - Upper Band: SMA + (num_std × standard deviation)
    - Lower Band: SMA - (num_std × standard deviation)
    
    Used to identify:
    - Volatility (bands widen in volatile markets)
    - Overbought/oversold (price touching bands)
    - Potential breakouts
    
    Args:
        data: Price series
        period: Period for SMA and std calculation
        num_std: Number of standard deviations for bands
        
    Returns:
        Tuple of (middle_band, upper_band, lower_band)
    """
    middle = calculate_sma(data, period)
    std = data.rolling(window=period).std()
    
    upper = middle + (std * num_std)
    lower = middle - (std * num_std)
    
    return middle, upper, lower


# =============================================================================
# QUICK TEST
# =============================================================================
if __name__ == "__main__":
    # Create some sample price data
    np.random.seed(42)
    
    # Simulate a price series with some trend
    dates = pd.date_range('2023-01-01', periods=100, freq='D')
    prices = 100 + np.cumsum(np.random.randn(100) * 2)
    prices = pd.Series(prices, index=dates)
    
    # Calculate indicators
    sma_20 = calculate_sma(prices, 20)
    ema_20 = calculate_ema(prices, 20)
    rsi_14 = calculate_rsi(prices, 14)
    
    print("Sample Price Data:")
    print(prices.tail())
    print("\nSMA(20):")
    print(sma_20.tail())
    print("\nEMA(20):")
    print(ema_20.tail())
    print("\nRSI(14):")
    print(rsi_14.tail())
    
    # Show signal generation
    signals = calculate_rsi_signals(rsi_14)
    buy_signals = signals[signals == 1]
    sell_signals = signals[signals == -1]
    print(f"\nBuy signals: {len(buy_signals)}")
    print(f"Sell signals: {len(sell_signals)}")
