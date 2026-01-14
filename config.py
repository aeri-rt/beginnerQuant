"""
Configuration Settings for Quant Trading System
================================================

This file centralizes all the configurable parameters for our trading system.
Keeping config separate from code is a best practice because:
1. Easy to tweak parameters without touching logic
2. Can have different configs for different environments (testing vs production)
3. Makes it clear what the "knobs" of your system are
"""

from datetime import datetime

# =============================================================================
# DATA SETTINGS
# =============================================================================

# Which stock/asset to trade
# We'll start with a single stock, but the system can be extended to multiple
SYMBOL = "SPY"  # S&P 500 ETF - highly liquid, good for testing

# Date range for historical data
# Tip: Start with a few years of data. Too little = not enough trades to be meaningful
#      Too much = markets change over time, old patterns may not apply
START_DATE = "2020-01-01"
END_DATE = "2024-12-31"

# Data storage paths
DATA_DIR = "data"
RAW_DATA_DIR = f"{DATA_DIR}/raw"
PROCESSED_DATA_DIR = f"{DATA_DIR}/processed"

# =============================================================================
# RSI STRATEGY PARAMETERS
# =============================================================================

# RSI Period - How many days to look back for the RSI calculation
# Standard is 14 days (invented by J. Welles Wilder in 1978)
# Shorter period = more sensitive, more signals (possibly more false signals)
# Longer period = smoother, fewer signals
RSI_PERIOD = 14

# RSI Thresholds - When to consider the market overbought or oversold
# Traditional values: 70 (overbought) and 30 (oversold)
# More aggressive: 80/20 (fewer but stronger signals)
# More conservative: 60/40 (more signals)
RSI_OVERSOLD = 30    # Buy signal when RSI drops below this
RSI_OVERBOUGHT = 70  # Sell signal when RSI rises above this

# =============================================================================
# BACKTEST SETTINGS
# =============================================================================

# Starting capital for the backtest
INITIAL_CAPITAL = 100_000  # $100,000

# Position sizing - what fraction of capital to use per trade
# 1.0 = use 100% of available capital (aggressive)
# 0.5 = use 50% of available capital (moderate)
POSITION_SIZE = 1.0

# Transaction costs (per trade)
# This makes backtests more realistic
COMMISSION_PCT = 0.001  # 0.1% per trade (typical for retail brokers)

# =============================================================================
# RISK MANAGEMENT
# =============================================================================

# Stop loss - maximum loss before automatically exiting
# Set to None to disable
STOP_LOSS_PCT = 0.05  # 5% stop loss

# Take profit - automatically exit when this profit is reached
# Set to None to disable
TAKE_PROFIT_PCT = None  # We'll let the RSI signal our exits

# =============================================================================
# OUTPUT SETTINGS
# =============================================================================

# Where to save backtest results
RESULTS_DIR = "results"

# Plotting style
PLOT_STYLE = "seaborn-v0_8-darkgrid"  # matplotlib style
