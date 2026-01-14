"""
Tests for Technical Indicators
==============================

These tests verify that our indicators work correctly.

Testing is CRITICAL for trading systems because:
1. A bug in your indicator = wrong signals = lost money
2. Financial calculations must be precise
3. Edge cases (NaN, zeros) can cause unexpected behavior
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.strategy.indicators import calculate_rsi, calculate_sma, calculate_ema


class TestSMA:
    """Tests for Simple Moving Average."""
    
    def test_sma_basic(self):
        """Test basic SMA calculation."""
        data = pd.Series([1, 2, 3, 4, 5])
        sma = calculate_sma(data, period=3)
        
        # SMA of [1,2,3] = 2, [2,3,4] = 3, [3,4,5] = 4
        assert sma.iloc[2] == 2.0
        assert sma.iloc[3] == 3.0
        assert sma.iloc[4] == 4.0
    
    def test_sma_nan_at_start(self):
        """SMA should have NaN for first (period-1) values."""
        data = pd.Series([1, 2, 3, 4, 5])
        sma = calculate_sma(data, period=3)
        
        assert pd.isna(sma.iloc[0])
        assert pd.isna(sma.iloc[1])
        assert not pd.isna(sma.iloc[2])


class TestEMA:
    """Tests for Exponential Moving Average."""
    
    def test_ema_more_recent_weight(self):
        """EMA should react more to recent prices than SMA."""
        # Price jumps from 100 to 150
        data = pd.Series([100, 100, 100, 100, 150])
        
        sma = calculate_sma(data, period=5)
        ema = calculate_ema(data, period=5)
        
        # EMA should be higher because it weights recent prices more
        assert ema.iloc[-1] > sma.iloc[-1]


class TestRSI:
    """Tests for Relative Strength Index."""
    
    def test_rsi_bounds(self):
        """RSI should always be between 0 and 100."""
        # Create random price data
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(100))
        data = pd.Series(prices)
        
        rsi = calculate_rsi(data, period=14)
        valid_rsi = rsi.dropna()
        
        assert (valid_rsi >= 0).all()
        assert (valid_rsi <= 100).all()
    
    def test_rsi_uptrend(self):
        """RSI should be high in a strong uptrend."""
        # Constant upward movement
        data = pd.Series(range(1, 101))  # 1 to 100
        
        rsi = calculate_rsi(data, period=14)
        
        # RSI should be very high (near 100) in pure uptrend
        assert rsi.iloc[-1] > 90
    
    def test_rsi_downtrend(self):
        """RSI should be low in a strong downtrend."""
        # Constant downward movement
        data = pd.Series(range(100, 0, -1))  # 100 to 1
        
        rsi = calculate_rsi(data, period=14)
        
        # RSI should be very low (near 0) in pure downtrend
        assert rsi.iloc[-1] < 10
    
    def test_rsi_period_14(self):
        """Default period should be 14."""
        data = pd.Series(range(1, 101))
        
        rsi_default = calculate_rsi(data)
        rsi_14 = calculate_rsi(data, period=14)
        
        # Should be identical
        pd.testing.assert_series_equal(rsi_default, rsi_14)


class TestRSIIntegration:
    """Integration tests using realistic data."""
    
    def test_rsi_with_nan(self):
        """RSI should handle NaN values gracefully."""
        data = pd.Series([100, 101, np.nan, 103, 104, 105, 106, 107, 108, 109,
                         110, 111, 112, 113, 114, 115, 116, 117, 118, 119])
        
        # Should not raise an error
        rsi = calculate_rsi(data, period=14)
        
        # Some NaN is expected due to the input NaN and warmup period
        assert not rsi.iloc[-1:].isna().all()  # Should have some valid values


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
