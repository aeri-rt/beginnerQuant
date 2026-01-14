"""
Backtesting Engine
===================

The backtesting engine simulates trading a strategy on historical data.

WHAT IS BACKTESTING?
--------------------
Backtesting answers the question: "If I had traded this strategy in the past,
how would I have done?"

It's a form of simulation that:
1. Steps through historical data day by day
2. Applies your strategy's signals
3. Tracks hypothetical trades and P&L
4. Calculates performance metrics

WHY BACKTEST?
-------------
1. Test ideas without risking real money
2. Understand how a strategy behaves
3. Identify weaknesses and edge cases
4. Compare different strategies objectively

CRITICAL WARNINGS:
-----------------
Backtests can be VERY misleading if done wrong:

1. OVERFITTING: Tuning parameters to fit historical data perfectly
   → Strategy works in backtest but fails in live trading
   
2. LOOK-AHEAD BIAS: Accidentally using future information
   → Always use only data available at decision time
   
3. SURVIVORSHIP BIAS: Only testing on stocks that still exist
   → Excludes companies that went bankrupt
   
4. TRANSACTION COSTS: Ignoring commissions, slippage, spreads
   → Overstates returns, especially for frequent trading
   
5. MARKET IMPACT: Assuming infinite liquidity
   → Large orders move the market against you

Our backtest tries to be realistic by:
- Including transaction costs
- Only using past data for decisions
- Being honest about assumptions
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from dataclasses import dataclass


@dataclass
class BacktestConfig:
    """Configuration for the backtest."""
    initial_capital: float = 100_000
    commission_pct: float = 0.001  # 0.1% per trade
    position_size: float = 1.0  # Fraction of capital to use
    slippage_pct: float = 0.0005  # 0.05% slippage


class BacktestEngine:
    """
    Engine for backtesting trading strategies.
    
    This class handles:
    1. Portfolio tracking (cash, positions, value)
    2. Trade execution simulation
    3. P&L calculation
    4. Performance tracking over time
    """
    
    def __init__(self, config: Optional[BacktestConfig] = None):
        """
        Initialize the backtest engine.
        
        Args:
            config: Backtest parameters. Uses defaults if not provided.
        """
        self.config = config or BacktestConfig()
        self.trades: List[Dict] = []  # Record of all trades
        
    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the backtest on strategy signals.
        
        This is the main entry point. It takes a DataFrame with strategy
        positions and simulates trading through the entire period.
        
        Args:
            df: DataFrame with 'Close' and 'Position' columns
            
        Returns:
            DataFrame with additional columns:
            - Holdings: Value of stock holdings
            - Cash: Cash balance
            - Portfolio_Value: Total portfolio value
            - Returns: Daily portfolio returns
            - Strategy_Returns: Returns from strategy (for comparison)
            - Benchmark_Returns: Buy-and-hold returns (for comparison)
        """
        # Make a copy to avoid modifying original
        df = df.copy()
        
        # Validate input
        if 'Position' not in df.columns:
            raise ValueError("DataFrame must have 'Position' column from strategy")
        if 'Close' not in df.columns:
            raise ValueError("DataFrame must have 'Close' column")
        
        # Initialize tracking columns
        df = self._initialize_portfolio(df)
        
        # Run simulation day by day
        df = self._simulate_trading(df)
        
        # Calculate returns and benchmark
        df = self._calculate_returns(df)
        
        return df
    
    def _initialize_portfolio(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Set up portfolio tracking columns.
        
        The portfolio has three components:
        1. Cash: Money not invested
        2. Holdings: Current value of stock position
        3. Portfolio Value: Cash + Holdings
        """
        # Initialize with starting capital
        df['Cash'] = float(self.config.initial_capital)
        df['Holdings'] = 0.0
        df['Shares'] = 0.0
        df['Portfolio_Value'] = float(self.config.initial_capital)
        
        return df
    
    def _simulate_trading(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Simulate trading through the data day by day.
        
        This is the core simulation loop. For each day:
        1. Check if we need to change position
        2. Execute trades if needed (with costs)
        3. Update portfolio value
        
        We process each row sequentially because:
        - Today's state depends on yesterday's state
        - Can't vectorize without look-ahead bias
        """
        # Convert to arrays for faster processing
        positions = df['Position'].values
        prices = df['Close'].values
        
        # State variables
        cash = self.config.initial_capital
        shares = 0.0
        current_position = 0
        
        # Track portfolio over time
        cash_series = []
        holdings_series = []
        shares_series = []
        
        self.trades = []  # Reset trade log
        
        for i in range(len(df)):
            price = prices[i]
            target_position = positions[i]
            date = df.index[i]
            
            # Check if position changed
            if target_position != current_position:
                if target_position == 1 and current_position == 0:
                    # BUY: Enter position
                    trade_result = self._execute_buy(
                        cash=cash,
                        price=price,
                        date=date
                    )
                    cash = trade_result['remaining_cash']
                    shares = trade_result['shares_bought']
                    self.trades.append(trade_result)
                    
                elif target_position == 0 and current_position == 1:
                    # SELL: Exit position
                    trade_result = self._execute_sell(
                        shares=shares,
                        price=price,
                        date=date
                    )
                    cash = trade_result['proceeds']
                    shares = 0.0
                    self.trades.append(trade_result)
                
                current_position = target_position
            
            # Calculate current portfolio value
            holdings = shares * price
            
            # Record state
            cash_series.append(cash)
            holdings_series.append(holdings)
            shares_series.append(shares)
        
        # Update DataFrame
        df['Cash'] = cash_series
        df['Holdings'] = holdings_series
        df['Shares'] = shares_series
        df['Portfolio_Value'] = df['Cash'] + df['Holdings']
        
        return df
    
    def _execute_buy(self, cash: float, price: float, date) -> Dict:
        """
        Execute a buy order.
        
        Steps:
        1. Calculate how much capital to use
        2. Apply slippage (price moves against us slightly)
        3. Calculate shares we can buy
        4. Deduct commission
        
        Args:
            cash: Available cash
            price: Current market price
            date: Trade date
            
        Returns:
            Dictionary with trade details
        """
        # How much capital to deploy
        capital_to_use = cash * self.config.position_size
        
        # Apply slippage (we buy at slightly higher price)
        execution_price = price * (1 + self.config.slippage_pct)
        
        # Calculate commission on the trade value
        commission = capital_to_use * self.config.commission_pct
        
        # Capital available after commission
        capital_after_commission = capital_to_use - commission
        
        # How many shares can we buy?
        shares_bought = capital_after_commission / execution_price
        
        # Remaining cash
        remaining_cash = cash - capital_to_use
        
        trade = {
            'date': date,
            'type': 'BUY',
            'price': price,
            'execution_price': execution_price,
            'shares_bought': shares_bought,
            'capital_used': capital_to_use,
            'commission': commission,
            'remaining_cash': remaining_cash,
        }
        
        return trade
    
    def _execute_sell(self, shares: float, price: float, date) -> Dict:
        """
        Execute a sell order.
        
        Steps:
        1. Apply slippage (price moves against us slightly)
        2. Calculate gross proceeds
        3. Deduct commission
        
        Args:
            shares: Number of shares to sell
            price: Current market price
            date: Trade date
            
        Returns:
            Dictionary with trade details
        """
        # Apply slippage (we sell at slightly lower price)
        execution_price = price * (1 - self.config.slippage_pct)
        
        # Gross proceeds
        gross_proceeds = shares * execution_price
        
        # Commission
        commission = gross_proceeds * self.config.commission_pct
        
        # Net proceeds
        proceeds = gross_proceeds - commission
        
        trade = {
            'date': date,
            'type': 'SELL',
            'price': price,
            'execution_price': execution_price,
            'shares_sold': shares,
            'gross_proceeds': gross_proceeds,
            'commission': commission,
            'proceeds': proceeds,
        }
        
        return trade
    
    def _calculate_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate various return series for analysis.
        
        We calculate:
        1. Portfolio Returns: How our strategy did
        2. Benchmark Returns: How buy-and-hold did
        
        This allows us to compare: Did our strategy beat just holding?
        """
        # Daily portfolio returns
        df['Portfolio_Returns'] = df['Portfolio_Value'].pct_change()
        
        # Benchmark: Buy and hold returns
        # This is what we'd get if we just bought on day 1 and held
        df['Benchmark_Returns'] = df['Close'].pct_change()
        
        # Cumulative returns (for plotting)
        df['Cumulative_Strategy_Return'] = (1 + df['Portfolio_Returns']).cumprod() - 1
        df['Cumulative_Benchmark_Return'] = (1 + df['Benchmark_Returns']).cumprod() - 1
        
        return df
    
    def get_trade_log(self) -> pd.DataFrame:
        """
        Get a DataFrame of all trades executed.
        
        Returns:
            DataFrame with one row per trade
        """
        if not self.trades:
            return pd.DataFrame()
        
        return pd.DataFrame(self.trades)
    
    def print_trade_log(self):
        """Print a summary of all trades."""
        trades_df = self.get_trade_log()
        
        if trades_df.empty:
            print("No trades executed")
            return
        
        print("\n" + "="*70)
        print("📝 TRADE LOG")
        print("="*70)
        
        buys = trades_df[trades_df['type'] == 'BUY']
        sells = trades_df[trades_df['type'] == 'SELL']
        
        print(f"\nTotal Trades: {len(trades_df)}")
        print(f"  Buy Orders:  {len(buys)}")
        print(f"  Sell Orders: {len(sells)}")
        
        total_commission = trades_df['commission'].sum()
        print(f"\nTotal Commission Paid: ${total_commission:,.2f}")
        
        print("\n📋 Trade Details:")
        print("-"*70)
        
        for _, trade in trades_df.iterrows():
            date_str = trade['date'].strftime('%Y-%m-%d')
            if trade['type'] == 'BUY':
                print(f"  {date_str} | BUY  | Price: ${trade['price']:.2f} | "
                      f"Shares: {trade['shares_bought']:.2f} | "
                      f"Value: ${trade['capital_used']:,.2f}")
            else:
                print(f"  {date_str} | SELL | Price: ${trade['price']:.2f} | "
                      f"Shares: {trade['shares_sold']:.2f} | "
                      f"Proceeds: ${trade['proceeds']:,.2f}")
        
        print("="*70)


# =============================================================================
# QUICK TEST
# =============================================================================
if __name__ == "__main__":
    import sys
    sys.path.append('../..')
    
    from src.data.fetcher import DataFetcher
    from src.data.processor import DataProcessor
    from src.strategy.rsi_strategy import RSIStrategy
    
    # Fetch and process data
    fetcher = DataFetcher()
    processor = DataProcessor()
    
    df = fetcher.fetch("SPY", "2023-01-01", "2023-12-31")
    df = processor.process(df)
    
    # Generate signals
    strategy = RSIStrategy()
    df = strategy.generate_signals(df)
    
    # Run backtest
    config = BacktestConfig(
        initial_capital=100_000,
        commission_pct=0.001,
        position_size=1.0
    )
    
    engine = BacktestEngine(config)
    df = engine.run(df)
    
    # Print trade log
    engine.print_trade_log()
    
    # Show final results
    print(f"\nStarting Capital: ${config.initial_capital:,.2f}")
    print(f"Final Value: ${df['Portfolio_Value'].iloc[-1]:,.2f}")
    print(f"Total Return: {(df['Portfolio_Value'].iloc[-1] / config.initial_capital - 1) * 100:.2f}%")
