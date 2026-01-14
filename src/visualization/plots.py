"""
Visualization Module
=====================

This module creates charts to visualize backtest results.

WHY VISUALIZE?
--------------
Numbers alone don't tell the full story. Charts help you:
1. See when the strategy performed well/poorly
2. Identify patterns in winning/losing trades
3. Understand drawdowns visually
4. Compare strategy vs benchmark
5. Spot potential issues (like not trading at all!)

WHAT WE'LL PLOT:
---------------
1. Price chart with buy/sell signals
2. RSI indicator with threshold lines
3. Portfolio equity curve vs benchmark
4. Drawdown chart
5. Monthly returns heatmap
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import Optional, List, Dict
import os


def setup_style():
    """Set up a clean, professional chart style."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (14, 10)
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 9
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['grid.alpha'] = 0.3


def plot_backtest_results(
    df: pd.DataFrame,
    title: str = "RSI Strategy Backtest Results",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create a comprehensive backtest results visualization.
    
    This creates a 4-panel chart showing:
    1. Price with buy/sell markers
    2. RSI indicator
    3. Portfolio value vs benchmark
    4. Drawdown
    
    Args:
        df: DataFrame from backtest with all columns
        title: Chart title
        save_path: If provided, save the figure to this path
        
    Returns:
        matplotlib Figure object
    """
    setup_style()
    
    # Create figure with 4 subplots
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), height_ratios=[2, 1, 2, 1])
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    
    # =========================================================================
    # Panel 1: Price Chart with Signals
    # =========================================================================
    ax1 = axes[0]
    
    # Plot price
    ax1.plot(df.index, df['Close'], label='Price', color='#2E86AB', linewidth=1)
    
    # Find and mark buy signals
    if 'Signal' in df.columns:
        buy_signals = df[df['Signal'] == 1]
        sell_signals = df[df['Signal'] == -1]
        
        ax1.scatter(buy_signals.index, buy_signals['Close'], 
                   marker='^', color='#28A745', s=100, label='Buy Signal', zorder=5)
        ax1.scatter(sell_signals.index, sell_signals['Close'],
                   marker='v', color='#DC3545', s=100, label='Sell Signal', zorder=5)
    
    # Shade regions where we're in a position
    if 'Position' in df.columns:
        in_position = df['Position'] == 1
        ax1.fill_between(df.index, df['Close'].min(), df['Close'].max(),
                        where=in_position, alpha=0.1, color='green',
                        label='In Position')
    
    ax1.set_ylabel('Price ($)')
    ax1.legend(loc='upper left')
    ax1.set_title('Price & Trading Signals')
    ax1.grid(True, alpha=0.3)
    
    # =========================================================================
    # Panel 2: RSI Indicator
    # =========================================================================
    ax2 = axes[1]
    
    if 'RSI' in df.columns:
        ax2.plot(df.index, df['RSI'], label='RSI', color='#6C5CE7', linewidth=1)
        
        # Overbought/Oversold lines
        ax2.axhline(y=70, color='#DC3545', linestyle='--', linewidth=1, 
                   label='Overbought (70)')
        ax2.axhline(y=30, color='#28A745', linestyle='--', linewidth=1,
                   label='Oversold (30)')
        ax2.axhline(y=50, color='gray', linestyle=':', linewidth=1, alpha=0.5)
        
        # Shade overbought/oversold regions
        ax2.fill_between(df.index, 70, 100, alpha=0.1, color='red')
        ax2.fill_between(df.index, 0, 30, alpha=0.1, color='green')
        
        ax2.set_ylim(0, 100)
        ax2.set_ylabel('RSI')
        ax2.legend(loc='upper right', ncol=3)
        ax2.set_title('RSI Indicator')
    
    ax2.grid(True, alpha=0.3)
    
    # =========================================================================
    # Panel 3: Portfolio Value vs Benchmark
    # =========================================================================
    ax3 = axes[2]
    
    # Normalize both to start at 100 for easy comparison
    if 'Portfolio_Value' in df.columns:
        initial_value = df['Portfolio_Value'].iloc[0]
        normalized_portfolio = (df['Portfolio_Value'] / initial_value) * 100
        
        ax3.plot(df.index, normalized_portfolio, 
                label='Strategy', color='#2E86AB', linewidth=1.5)
    
    # Benchmark (buy and hold)
    initial_price = df['Close'].iloc[0]
    normalized_benchmark = (df['Close'] / initial_price) * 100
    ax3.plot(df.index, normalized_benchmark,
            label='Benchmark (Buy & Hold)', color='#FFA500', linewidth=1.5, 
            linestyle='--')
    
    ax3.set_ylabel('Value (Starting = 100)')
    ax3.legend(loc='upper left')
    ax3.set_title('Strategy vs Benchmark Performance')
    ax3.grid(True, alpha=0.3)
    
    # =========================================================================
    # Panel 4: Drawdown
    # =========================================================================
    ax4 = axes[3]
    
    if 'Drawdown' in df.columns:
        ax4.fill_between(df.index, 0, -df['Drawdown'] * 100, 
                        color='#DC3545', alpha=0.5)
        ax4.plot(df.index, -df['Drawdown'] * 100, color='#DC3545', linewidth=0.5)
    elif 'Portfolio_Value' in df.columns:
        # Calculate drawdown if not present
        running_max = df['Portfolio_Value'].expanding().max()
        drawdown = (df['Portfolio_Value'] - running_max) / running_max
        ax4.fill_between(df.index, 0, drawdown * 100, color='#DC3545', alpha=0.5)
        ax4.plot(df.index, drawdown * 100, color='#DC3545', linewidth=0.5)
    
    ax4.set_ylabel('Drawdown (%)')
    ax4.set_xlabel('Date')
    ax4.set_title('Drawdown')
    ax4.grid(True, alpha=0.3)
    
    # Format x-axis dates
    for ax in axes:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Chart saved to: {save_path}")
    
    return fig


def plot_rsi_signals(
    df: pd.DataFrame,
    lookback_days: int = 60,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create a detailed view of RSI signals for the last N days.
    
    This zoomed-in view helps you understand exactly when and why
    signals are generated.
    
    Args:
        df: DataFrame with RSI and signals
        lookback_days: How many recent days to show
        save_path: If provided, save the figure
        
    Returns:
        matplotlib Figure object
    """
    setup_style()
    
    # Get recent data
    recent_df = df.tail(lookback_days).copy()
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[2, 1])
    fig.suptitle(f'RSI Signals - Last {lookback_days} Days', fontsize=14, fontweight='bold')
    
    # Panel 1: Price with signals
    ax1.plot(recent_df.index, recent_df['Close'], color='#2E86AB', linewidth=1.5)
    
    if 'Signal' in recent_df.columns:
        buys = recent_df[recent_df['Signal'] == 1]
        sells = recent_df[recent_df['Signal'] == -1]
        
        ax1.scatter(buys.index, buys['Close'], marker='^', color='green', 
                   s=150, label='Buy', zorder=5)
        ax1.scatter(sells.index, sells['Close'], marker='v', color='red',
                   s=150, label='Sell', zorder=5)
        
        # Annotate signals with RSI values
        for idx in buys.index:
            rsi_val = recent_df.loc[idx, 'RSI']
            ax1.annotate(f'RSI: {rsi_val:.1f}', (idx, recent_df.loc[idx, 'Close']),
                        textcoords='offset points', xytext=(0, 15),
                        ha='center', fontsize=8, color='green')
        
        for idx in sells.index:
            rsi_val = recent_df.loc[idx, 'RSI']
            ax1.annotate(f'RSI: {rsi_val:.1f}', (idx, recent_df.loc[idx, 'Close']),
                        textcoords='offset points', xytext=(0, -20),
                        ha='center', fontsize=8, color='red')
    
    ax1.set_ylabel('Price ($)')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Panel 2: RSI
    if 'RSI' in recent_df.columns:
        ax2.plot(recent_df.index, recent_df['RSI'], color='#6C5CE7', linewidth=1.5)
        ax2.axhline(y=70, color='red', linestyle='--', linewidth=1)
        ax2.axhline(y=30, color='green', linestyle='--', linewidth=1)
        ax2.fill_between(recent_df.index, 70, 100, alpha=0.2, color='red')
        ax2.fill_between(recent_df.index, 0, 30, alpha=0.2, color='green')
        ax2.set_ylim(0, 100)
    
    ax2.set_ylabel('RSI')
    ax2.set_xlabel('Date')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Chart saved to: {save_path}")
    
    return fig


def plot_monthly_returns(
    df: pd.DataFrame,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create a heatmap of monthly returns.
    
    This shows performance patterns across different months and years.
    Useful for identifying seasonality.
    
    Args:
        df: DataFrame with Portfolio_Returns column
        save_path: If provided, save the figure
        
    Returns:
        matplotlib Figure object
    """
    setup_style()
    
    if 'Portfolio_Returns' not in df.columns:
        print("Warning: No Portfolio_Returns column found")
        return None
    
    # Calculate monthly returns
    monthly = df['Portfolio_Returns'].resample('M').apply(
        lambda x: (1 + x).prod() - 1
    ) * 100  # Convert to percentage
    
    # Create pivot table (years as rows, months as columns)
    monthly_df = pd.DataFrame(monthly)
    monthly_df['Year'] = monthly_df.index.year
    monthly_df['Month'] = monthly_df.index.month
    
    pivot = monthly_df.pivot(index='Year', columns='Month', values='Portfolio_Returns')
    
    # Map month numbers to names
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    pivot.columns = [month_names[m-1] for m in pivot.columns]
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Custom colormap (red for negative, green for positive)
    cmap = plt.cm.RdYlGn
    
    # Plot heatmap
    im = ax.imshow(pivot.values, cmap=cmap, aspect='auto', vmin=-10, vmax=10)
    
    # Set ticks
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    
    # Add text annotations
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.iloc[i, j]
            if pd.notna(val):
                color = 'white' if abs(val) > 5 else 'black'
                ax.text(j, i, f'{val:.1f}%', ha='center', va='center',
                       color=color, fontsize=9)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Monthly Return (%)')
    
    ax.set_title('Monthly Returns Heatmap', fontsize=14, fontweight='bold')
    ax.set_xlabel('Month')
    ax.set_ylabel('Year')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Chart saved to: {save_path}")
    
    return fig


def plot_trade_analysis(
    trades: List[Dict],
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Analyze and visualize individual trades.
    
    Shows distribution of trade P&L, win/loss breakdown, etc.
    
    Args:
        trades: List of trade dictionaries from BacktestEngine
        save_path: If provided, save the figure
        
    Returns:
        matplotlib Figure object
    """
    setup_style()
    
    if not trades:
        print("No trades to analyze")
        return None
    
    # Pair up buy/sell trades
    trade_pnls = []
    buys = [t for t in trades if t['type'] == 'BUY']
    sells = [t for t in trades if t['type'] == 'SELL']
    
    for buy, sell in zip(buys, sells):
        pnl = sell['proceeds'] - buy['capital_used']
        pnl_pct = (sell['proceeds'] / buy['capital_used'] - 1) * 100
        trade_pnls.append(pnl_pct)
    
    if not trade_pnls:
        print("No completed trades to analyze")
        return None
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Trade Analysis', fontsize=14, fontweight='bold')
    
    # Panel 1: P&L Distribution
    ax1 = axes[0]
    colors = ['green' if p > 0 else 'red' for p in trade_pnls]
    ax1.bar(range(len(trade_pnls)), trade_pnls, color=colors, alpha=0.7)
    ax1.axhline(y=0, color='black', linewidth=1)
    ax1.set_xlabel('Trade #')
    ax1.set_ylabel('Return (%)')
    ax1.set_title('Individual Trade Returns')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Panel 2: Win/Loss Pie Chart
    ax2 = axes[1]
    wins = sum(1 for p in trade_pnls if p > 0)
    losses = sum(1 for p in trade_pnls if p <= 0)
    
    if wins + losses > 0:
        ax2.pie([wins, losses], labels=['Wins', 'Losses'],
               autopct='%1.1f%%', colors=['#28A745', '#DC3545'],
               startangle=90, explode=(0.02, 0.02))
        ax2.set_title(f'Win Rate: {wins}/{wins+losses} trades')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Chart saved to: {save_path}")
    
    return fig


# =============================================================================
# QUICK TEST
# =============================================================================
if __name__ == "__main__":
    import sys
    sys.path.append('../..')
    
    from src.data.fetcher import DataFetcher
    from src.data.processor import DataProcessor
    from src.strategy.rsi_strategy import RSIStrategy
    from src.backtest.engine import BacktestEngine
    from src.backtest.metrics import PerformanceMetrics
    
    # Run pipeline
    fetcher = DataFetcher()
    processor = DataProcessor()
    
    df = fetcher.fetch("SPY", "2022-01-01", "2023-12-31")
    df = processor.process(df)
    
    strategy = RSIStrategy()
    df = strategy.generate_signals(df)
    
    engine = BacktestEngine()
    df = engine.run(df)
    
    # Calculate drawdown for plotting
    running_max = df['Portfolio_Value'].expanding().max()
    df['Drawdown'] = (running_max - df['Portfolio_Value']) / running_max
    
    # Create plots
    plot_backtest_results(df, save_path='results/backtest_results.png')
    plot_rsi_signals(df, lookback_days=90, save_path='results/rsi_signals.png')
    plot_trade_analysis(engine.trades, save_path='results/trade_analysis.png')
    
    plt.show()
