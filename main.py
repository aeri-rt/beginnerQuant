"""
Quant Trading System - Main Entry Point
========================================

This is the main script that runs the complete backtesting pipeline:
1. Fetch historical data
2. Process and clean the data
3. Generate trading signals using RSI strategy
4. Run the backtest simulation
5. Calculate performance metrics
6. Generate visualizations

HOW TO RUN:
-----------
From the project root directory:
    python main.py

Or run with custom parameters:
    python main.py --symbol AAPL --start 2022-01-01 --end 2023-12-31

WHAT TO EXPECT:
--------------
The script will:
1. Download/load market data
2. Run the RSI strategy backtest
3. Print a detailed performance report
4. Save charts to the results/ folder
5. Show the charts (if running interactively)
"""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.fetcher import DataFetcher
from src.data.processor import DataProcessor
from src.strategy.rsi_strategy import RSIStrategy, StrategyConfig
from src.backtest.engine import BacktestEngine, BacktestConfig
from src.backtest.metrics import PerformanceMetrics
from src.visualization.plots import (
    plot_backtest_results,
    plot_rsi_signals,
    plot_monthly_returns,
    plot_trade_analysis
)
import config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Run RSI trading strategy backtest',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data parameters
    parser.add_argument('--symbol', type=str, default=config.SYMBOL,
                       help='Stock ticker symbol to trade')
    parser.add_argument('--start', type=str, default=config.START_DATE,
                       help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default=config.END_DATE,
                       help='End date (YYYY-MM-DD)')
    
    # Strategy parameters
    parser.add_argument('--rsi-period', type=int, default=config.RSI_PERIOD,
                       help='RSI calculation period')
    parser.add_argument('--oversold', type=float, default=config.RSI_OVERSOLD,
                       help='RSI oversold threshold (buy signal)')
    parser.add_argument('--overbought', type=float, default=config.RSI_OVERBOUGHT,
                       help='RSI overbought threshold (sell signal)')
    
    # Backtest parameters
    parser.add_argument('--capital', type=float, default=config.INITIAL_CAPITAL,
                       help='Initial trading capital')
    parser.add_argument('--commission', type=float, default=config.COMMISSION_PCT,
                       help='Commission percentage per trade')
    parser.add_argument('--stop-loss', type=float, default=config.STOP_LOSS_PCT,
                       help='Stop-loss percentage (set to 0 to disable)')
    
    # Output options
    parser.add_argument('--no-plots', action='store_true',
                       help='Skip generating plots')
    parser.add_argument('--save-plots', action='store_true', default=True,
                       help='Save plots to results/ folder')
    
    return parser.parse_args()


def main():
    """
    Main entry point - runs the complete backtesting pipeline.
    """
    # Parse command line arguments
    args = parse_args()
    
    # Print header
    print("\n" + "="*70)
    print("🚀 QUANT TRADING SYSTEM - RSI Strategy Backtest")
    print("="*70)
    print(f"\n📋 Configuration:")
    print(f"   Symbol:     {args.symbol}")
    print(f"   Period:     {args.start} to {args.end}")
    print(f"   RSI:        Period={args.rsi_period}, Oversold={args.oversold}, Overbought={args.overbought}")
    print(f"   Capital:    ${args.capital:,.2f}")
    print(f"   Commission: {args.commission*100:.2f}%")
    print(f"   Stop-Loss:  {args.stop_loss*100 if args.stop_loss else 'Disabled'}%")
    
    # =========================================================================
    # STEP 1: Fetch Data
    # =========================================================================
    print("\n" + "-"*70)
    print("📊 STEP 1: Fetching Market Data")
    print("-"*70)
    
    fetcher = DataFetcher()
    df = fetcher.fetch(
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end
    )
    
    # =========================================================================
    # STEP 2: Process Data
    # =========================================================================
    print("\n" + "-"*70)
    print("🔧 STEP 2: Processing Data")
    print("-"*70)
    
    processor = DataProcessor()
    df = processor.process(df)
    processor.print_summary(df)
    
    # =========================================================================
    # STEP 3: Generate Signals
    # =========================================================================
    print("\n" + "-"*70)
    print("📈 STEP 3: Generating Trading Signals")
    print("-"*70)
    
    strategy_config = StrategyConfig(
        rsi_period=args.rsi_period,
        oversold_threshold=args.oversold,
        overbought_threshold=args.overbought,
        stop_loss_pct=args.stop_loss if args.stop_loss > 0 else None
    )
    
    strategy = RSIStrategy(strategy_config)
    df = strategy.generate_signals(df)
    strategy.print_summary(df)
    
    # =========================================================================
    # STEP 4: Run Backtest
    # =========================================================================
    print("\n" + "-"*70)
    print("⚡ STEP 4: Running Backtest Simulation")
    print("-"*70)
    
    backtest_config = BacktestConfig(
        initial_capital=args.capital,
        commission_pct=args.commission,
        position_size=1.0
    )
    
    engine = BacktestEngine(backtest_config)
    df = engine.run(df)
    engine.print_trade_log()
    
    # =========================================================================
    # STEP 5: Calculate Metrics
    # =========================================================================
    print("\n" + "-"*70)
    print("📊 STEP 5: Calculating Performance Metrics")
    print("-"*70)
    
    # Calculate drawdown for metrics and plotting
    running_max = df['Portfolio_Value'].expanding().max()
    df['Drawdown'] = (running_max - df['Portfolio_Value']) / running_max
    
    metrics = PerformanceMetrics(df, engine.trades)
    results = metrics.print_report()
    
    # =========================================================================
    # STEP 6: Generate Visualizations
    # =========================================================================
    if not args.no_plots:
        print("\n" + "-"*70)
        print("📈 STEP 6: Generating Visualizations")
        print("-"*70)
        
        # Create results directory
        os.makedirs('results', exist_ok=True)
        
        # Generate plots
        save_prefix = f"results/{args.symbol}_{args.start}_{args.end}"
        
        plot_backtest_results(
            df, 
            title=f"{args.symbol} - RSI Strategy Backtest ({args.start} to {args.end})",
            save_path=f"{save_prefix}_backtest.png" if args.save_plots else None
        )
        
        plot_rsi_signals(
            df,
            lookback_days=90,
            save_path=f"{save_prefix}_rsi_signals.png" if args.save_plots else None
        )
        
        plot_monthly_returns(
            df,
            save_path=f"{save_prefix}_monthly_returns.png" if args.save_plots else None
        )
        
        if engine.trades:
            plot_trade_analysis(
                engine.trades,
                save_path=f"{save_prefix}_trades.png" if args.save_plots else None
            )
        
        print("\n✅ All plots saved to results/ folder")
        
        # Show plots interactively
        try:
            import matplotlib.pyplot as plt
            print("\n📊 Displaying plots (close windows to continue)...")
            plt.show()
        except Exception:
            print("(Unable to display plots interactively)")
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "="*70)
    print("✅ BACKTEST COMPLETE")
    print("="*70)
    
    # Quick summary
    final_value = df['Portfolio_Value'].iloc[-1]
    total_return = (final_value / args.capital - 1) * 100
    benchmark_return = (df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100
    
    print(f"\n💰 Final Portfolio Value: ${final_value:,.2f}")
    print(f"📈 Strategy Return:       {total_return:+.2f}%")
    print(f"📊 Benchmark Return:      {benchmark_return:+.2f}%")
    print(f"⚖️  Sharpe Ratio:         {results['sharpe_ratio']:.2f}")
    print(f"📉 Max Drawdown:          {results['max_drawdown_pct']:.2f}%")
    
    if total_return > benchmark_return:
        print(f"\n🎉 Strategy BEAT the benchmark by {total_return - benchmark_return:.2f}%!")
    else:
        print(f"\n📉 Strategy UNDERPERFORMED the benchmark by {benchmark_return - total_return:.2f}%")
    
    print("\n" + "="*70)
    
    return df, results


if __name__ == "__main__":
    df, results = main()
