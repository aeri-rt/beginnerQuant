"""
RSI Trading Strategy
=====================

This module implements a complete RSI-based trading strategy.

STRATEGY OVERVIEW:
-----------------
Our RSI strategy follows a classic mean-reversion approach:

1. When RSI drops below 30 (oversold) and starts to rise → BUY
   "The market has sold off too much, expect a bounce"
   
2. When RSI rises above 70 (overbought) and starts to fall → SELL
   "The market has rallied too much, expect a pullback"

This strategy assumes prices tend to revert to their mean over time.
It works best in ranging/sideways markets.

POSITION MANAGEMENT:
-------------------
- We enter a position when we get a BUY signal
- We exit when we get a SELL signal
- We can also exit via stop-loss
- We only hold ONE position at a time (no pyramiding)

SIGNAL VS POSITION:
------------------
Important distinction:
- SIGNAL: The raw output from our indicator (buy/sell/hold)
- POSITION: Whether we actually hold the asset (1) or not (0)

We can't just use signals directly because:
- Multiple buy signals in a row don't mean "buy more"
- We need to track our current state
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict
from dataclasses import dataclass

from .indicators import calculate_rsi, calculate_rsi_signals


@dataclass
class StrategyConfig:
    """
    Configuration for the RSI strategy.
    
    Using a dataclass makes it easy to:
    - See all parameters at a glance
    - Pass around configuration
    - Modify for optimization
    """
    rsi_period: int = 14
    oversold_threshold: float = 30
    overbought_threshold: float = 70
    stop_loss_pct: Optional[float] = 0.05  # 5% stop loss
    take_profit_pct: Optional[float] = None  # No take profit by default


class RSIStrategy:
    """
    RSI Mean Reversion Trading Strategy.
    
    This class encapsulates the entire strategy logic:
    1. Calculate indicators
    2. Generate signals
    3. Convert signals to positions
    4. Apply risk management (stop-loss, take-profit)
    """
    
    def __init__(self, config: Optional[StrategyConfig] = None):
        """
        Initialize the strategy with configuration.
        
        Args:
            config: Strategy parameters. Uses defaults if not provided.
        """
        self.config = config or StrategyConfig()
        self.name = "RSI_Strategy"
    
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trading signals based on price data.
        
        This is the main entry point for the strategy.
        
        Args:
            df: DataFrame with at least a 'Close' column
            
        Returns:
            DataFrame with additional columns:
            - RSI: The RSI indicator values
            - Signal: Raw signals (-1, 0, 1)
            - Position: Target position (0 or 1)
        """
        # Make a copy to avoid modifying original
        df = df.copy()
        
        # Step 1: Calculate RSI
        df['RSI'] = calculate_rsi(df['Close'], self.config.rsi_period)
        
        # Step 2: Generate raw signals
        df['Signal'] = calculate_rsi_signals(
            df['RSI'],
            oversold=self.config.oversold_threshold,
            overbought=self.config.overbought_threshold
        )
        
        # Step 3: Convert signals to positions
        df['Position'] = self._signals_to_positions(df['Signal'])
        
        # Step 4: Record entry prices for stop-loss calculation
        df['Entry_Price'] = self._track_entry_prices(df)
        
        # Step 5: Apply stop-loss if configured
        if self.config.stop_loss_pct:
            df = self._apply_stop_loss(df)
        
        return df
    
    def _signals_to_positions(self, signals: pd.Series) -> pd.Series:
        """
        Convert trading signals to position states.
        
        Logic:
        - Start with no position (0)
        - BUY signal (1): Enter position → position becomes 1
        - SELL signal (-1): Exit position → position becomes 0
        - HOLD signal (0): Keep current position
        
        This is implemented using forward-fill:
        1. Replace 0s with NaN (so they don't affect fill)
        2. Forward fill the signals
        3. Convert: 1 → 1 (in position), -1 → 0 (out of position)
        
        Args:
            signals: Series of signals (-1, 0, 1)
            
        Returns:
            Series of positions (0 or 1)
        """
        # Replace 0 with NaN so forward fill skips them
        position_signals = signals.replace(0, np.nan)
        
        # Forward fill - carry the last signal forward
        position_signals = position_signals.ffill()
        
        # Fill any leading NaN with 0 (start with no position)
        position_signals = position_signals.fillna(0)
        
        # Convert signals to positions
        # Signal 1 (buy) → Position 1 (holding)
        # Signal -1 (sell) → Position 0 (not holding)
        positions = (position_signals == 1).astype(int)
        
        return positions
    
    def _track_entry_prices(self, df: pd.DataFrame) -> pd.Series:
        """
        Track the entry price for each position.
        
        This is needed for stop-loss calculation:
        we exit if price drops X% below our ENTRY price.
        
        Args:
            df: DataFrame with Position column
            
        Returns:
            Series with entry prices (NaN when not in position)
        """
        entry_prices = pd.Series(index=df.index, dtype=float)
        
        # Find where we enter positions (position goes from 0 to 1)
        entries = (df['Position'] == 1) & (df['Position'].shift(1) == 0)
        
        # Set entry price at entry points
        entry_prices[entries] = df.loc[entries, 'Close']
        
        # Forward fill entry prices while in position
        entry_prices = entry_prices.ffill()
        
        # Clear entry price when not in position
        entry_prices[df['Position'] == 0] = np.nan
        
        return entry_prices
    
    def _apply_stop_loss(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply stop-loss logic to exit losing positions.
        
        STOP-LOSS EXPLAINED:
        -------------------
        A stop-loss automatically exits a position when the loss
        reaches a certain threshold. This limits downside risk.
        
        Example with 5% stop-loss:
        - Buy at $100
        - Stop-loss triggers at $95
        - If price drops to $95, we sell immediately
        
        Args:
            df: DataFrame with Position and Entry_Price columns
            
        Returns:
            DataFrame with positions updated for stop-losses
        """
        df = df.copy()
        
        # Calculate current loss percentage relative to entry
        df['Current_Loss_Pct'] = (df['Entry_Price'] - df['Close']) / df['Entry_Price']
        
        # Find where stop-loss should trigger
        # (in position AND loss exceeds threshold)
        stop_loss_trigger = (
            (df['Position'] == 1) & 
            (df['Current_Loss_Pct'] > self.config.stop_loss_pct)
        )
        
        # Count stop-losses
        num_stops = stop_loss_trigger.sum()
        if num_stops > 0:
            print(f"⚠️  Stop-loss triggered {num_stops} time(s)")
        
        # Apply stop-loss: exit position and stay out until next entry signal
        # We need to re-process positions after stop-loss
        if stop_loss_trigger.any():
            # Create modified signals
            modified_signals = df['Signal'].copy()
            modified_signals[stop_loss_trigger] = -1  # Force sell signal
            
            # Recalculate positions
            df['Position'] = self._signals_to_positions(modified_signals)
            
            # Track that this was a stop-loss exit
            df['Stop_Loss_Exit'] = stop_loss_trigger
        else:
            df['Stop_Loss_Exit'] = False
        
        # Clean up temporary column
        df.drop('Current_Loss_Pct', axis=1, inplace=True)
        
        return df
    
    def get_strategy_stats(self, df: pd.DataFrame) -> Dict:
        """
        Calculate strategy-specific statistics.
        
        Args:
            df: DataFrame with strategy signals
            
        Returns:
            Dictionary with strategy statistics
        """
        # Count signals
        buy_signals = (df['Signal'] == 1).sum()
        sell_signals = (df['Signal'] == -1).sum()
        
        # RSI statistics
        rsi = df['RSI'].dropna()
        
        # Time in market
        days_in_market = df['Position'].sum()
        total_days = len(df)
        
        return {
            'buy_signals': buy_signals,
            'sell_signals': sell_signals,
            'total_signals': buy_signals + sell_signals,
            'rsi_mean': rsi.mean(),
            'rsi_std': rsi.std(),
            'rsi_min': rsi.min(),
            'rsi_max': rsi.max(),
            'days_in_market': days_in_market,
            'days_out_market': total_days - days_in_market,
            'time_in_market_pct': (days_in_market / total_days) * 100,
        }
    
    def print_summary(self, df: pd.DataFrame):
        """Print a summary of the strategy signals."""
        stats = self.get_strategy_stats(df)
        
        print("\n" + "="*50)
        print(f"📊 {self.name} SUMMARY")
        print("="*50)
        print(f"\n⚙️  Parameters:")
        print(f"   RSI Period: {self.config.rsi_period}")
        print(f"   Oversold: < {self.config.oversold_threshold}")
        print(f"   Overbought: > {self.config.overbought_threshold}")
        print(f"   Stop-Loss: {self.config.stop_loss_pct*100 if self.config.stop_loss_pct else 'None'}%")
        print(f"\n📈 Signals Generated:")
        print(f"   Buy Signals:  {stats['buy_signals']}")
        print(f"   Sell Signals: {stats['sell_signals']}")
        print(f"   Total:        {stats['total_signals']}")
        print(f"\n⏱️  Time in Market:")
        print(f"   In Position:  {stats['days_in_market']} days ({stats['time_in_market_pct']:.1f}%)")
        print(f"   Out of Market: {stats['days_out_market']} days")
        print(f"\n📉 RSI Statistics:")
        print(f"   Mean: {stats['rsi_mean']:.2f}")
        print(f"   Std:  {stats['rsi_std']:.2f}")
        print(f"   Range: {stats['rsi_min']:.2f} - {stats['rsi_max']:.2f}")
        print("="*50)


# =============================================================================
# QUICK TEST
# =============================================================================
if __name__ == "__main__":
    import sys
    sys.path.append('../..')
    
    from src.data.fetcher import DataFetcher
    from src.data.processor import DataProcessor
    
    # Fetch and process data
    fetcher = DataFetcher()
    processor = DataProcessor()
    
    df = fetcher.fetch("SPY", "2023-01-01", "2023-12-31")
    df = processor.process(df)
    
    # Create strategy and generate signals
    config = StrategyConfig(
        rsi_period=14,
        oversold_threshold=30,
        overbought_threshold=70,
        stop_loss_pct=0.05
    )
    
    strategy = RSIStrategy(config)
    df = strategy.generate_signals(df)
    
    # Print summary
    strategy.print_summary(df)
    
    # Show some signals
    signals_df = df[df['Signal'] != 0][['Close', 'RSI', 'Signal', 'Position']]
    print("\nSignal Points:")
    print(signals_df)
