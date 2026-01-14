"""
Performance Metrics Module
===========================

This module calculates key performance metrics for evaluating trading strategies.

WHY METRICS MATTER:
------------------
Raw returns aren't enough to evaluate a strategy. You need to consider:
- How much risk did you take to earn those returns?
- What was the worst drawdown?
- How consistent were the returns?
- Did you beat a simple benchmark?

KEY METRICS EXPLAINED:
----------------------

1. TOTAL RETURN
   Simple: (End Value - Start Value) / Start Value
   "How much money did I make overall?"

2. ANNUALIZED RETURN (CAGR)
   Compound Annual Growth Rate
   Normalizes returns to a yearly basis for comparison
   "What was my average yearly return?"

3. SHARPE RATIO ⭐ (Most Important!)
   Measures risk-adjusted return
   Sharpe = (Return - Risk-Free Rate) / Volatility
   
   Interpretation:
   - < 1.0: Poor (not enough return for the risk)
   - 1.0-2.0: Good
   - 2.0-3.0: Very good
   - > 3.0: Excellent (or possibly overfitted!)
   
   "How much return am I getting per unit of risk?"

4. SORTINO RATIO
   Like Sharpe, but only penalizes downside volatility
   More relevant since upside volatility is good!
   
5. MAX DRAWDOWN ⭐
   The largest peak-to-trough decline
   "What's the worst I could have lost at any point?"
   
   Critical for psychology: Can you handle a 30% drawdown?

6. WIN RATE
   Percentage of profitable trades
   Surprisingly, many good strategies have < 50% win rate!
   What matters is: wins are bigger than losses

7. PROFIT FACTOR
   Gross Profit / Gross Loss
   "For every dollar lost, how many did I make?"
   > 1.0 = profitable, > 2.0 = good

8. CALMAR RATIO
   Annualized Return / Max Drawdown
   Risk-adjusted return considering worst-case
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, List
from dataclasses import dataclass


@dataclass
class TradeStats:
    """Statistics about individual trades."""
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    profit_factor: float = 0.0


class PerformanceMetrics:
    """
    Calculate and report performance metrics for backtested strategies.
    
    This class provides:
    - Portfolio-level metrics (Sharpe, drawdown, etc.)
    - Trade-level metrics (win rate, profit factor, etc.)
    - Comparison with benchmark
    """
    
    # Risk-free rate (annualized)
    # Using ~5% as approximate current treasury rate
    # In practice, you'd want this to be dynamic
    RISK_FREE_RATE = 0.05
    
    # Trading days per year
    TRADING_DAYS = 252
    
    def __init__(self, df: pd.DataFrame, trades: Optional[List[Dict]] = None):
        """
        Initialize with backtest results.
        
        Args:
            df: DataFrame from BacktestEngine.run()
            trades: List of trade dictionaries from BacktestEngine
        """
        self.df = df
        self.trades = trades or []
        
    def calculate_all(self) -> Dict:
        """
        Calculate all performance metrics.
        
        Returns:
            Dictionary with all metrics
        """
        metrics = {}
        
        # Portfolio metrics
        metrics.update(self._calculate_return_metrics())
        metrics.update(self._calculate_risk_metrics())
        metrics.update(self._calculate_drawdown_metrics())
        
        # Trade metrics
        if self.trades:
            trade_stats = self._calculate_trade_metrics()
            metrics['trade_stats'] = trade_stats
        
        # Comparison metrics
        metrics.update(self._calculate_comparison_metrics())
        
        return metrics
    
    def _calculate_return_metrics(self) -> Dict:
        """
        Calculate return-based metrics.
        """
        portfolio_value = self.df['Portfolio_Value']
        returns = self.df['Portfolio_Returns'].dropna()
        
        # Total return
        total_return = (portfolio_value.iloc[-1] / portfolio_value.iloc[0]) - 1
        
        # Annualized return (CAGR)
        # CAGR = (End/Start)^(1/years) - 1
        days = len(self.df)
        years = days / self.TRADING_DAYS
        cagr = (portfolio_value.iloc[-1] / portfolio_value.iloc[0]) ** (1/years) - 1
        
        # Average daily return
        avg_daily_return = returns.mean()
        
        # Annualized return (from daily)
        annualized_return = avg_daily_return * self.TRADING_DAYS
        
        return {
            'total_return': total_return,
            'total_return_pct': total_return * 100,
            'cagr': cagr,
            'cagr_pct': cagr * 100,
            'avg_daily_return': avg_daily_return,
            'annualized_return': annualized_return,
            'annualized_return_pct': annualized_return * 100,
        }
    
    def _calculate_risk_metrics(self) -> Dict:
        """
        Calculate risk metrics including Sharpe and Sortino ratios.
        """
        returns = self.df['Portfolio_Returns'].dropna()
        
        # Volatility (standard deviation)
        daily_volatility = returns.std()
        annualized_volatility = daily_volatility * np.sqrt(self.TRADING_DAYS)
        
        # Daily risk-free rate
        daily_rf = self.RISK_FREE_RATE / self.TRADING_DAYS
        
        # Sharpe Ratio
        # = (Mean Return - Risk-Free Rate) / Volatility
        excess_returns = returns - daily_rf
        sharpe_ratio = (excess_returns.mean() / daily_volatility) * np.sqrt(self.TRADING_DAYS)
        
        # Sortino Ratio (only penalizes downside)
        downside_returns = returns[returns < 0]
        downside_std = downside_returns.std() if len(downside_returns) > 0 else 0.001
        sortino_ratio = (excess_returns.mean() / downside_std) * np.sqrt(self.TRADING_DAYS)
        
        # Skewness and Kurtosis
        skewness = returns.skew()
        kurtosis = returns.kurtosis()
        
        return {
            'daily_volatility': daily_volatility,
            'annualized_volatility': annualized_volatility,
            'annualized_volatility_pct': annualized_volatility * 100,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'skewness': skewness,
            'kurtosis': kurtosis,
        }
    
    def _calculate_drawdown_metrics(self) -> Dict:
        """
        Calculate drawdown metrics.
        
        DRAWDOWN EXPLAINED:
        ------------------
        Drawdown = (Peak Value - Current Value) / Peak Value
        
        It measures how much you've lost from the highest point.
        
        Example:
        - Portfolio reaches $120,000 (peak)
        - Falls to $100,000
        - Drawdown = ($120k - $100k) / $120k = 16.7%
        """
        portfolio_value = self.df['Portfolio_Value']
        
        # Calculate running maximum (peak)
        running_max = portfolio_value.expanding().max()
        
        # Calculate drawdown at each point
        drawdown = (running_max - portfolio_value) / running_max
        
        # Store drawdown series for plotting
        self.df['Drawdown'] = drawdown
        
        # Maximum drawdown
        max_drawdown = drawdown.max()
        
        # Find when max drawdown occurred
        max_dd_end_idx = drawdown.idxmax()
        
        # Find the peak before max drawdown
        peak_value_before = running_max[max_dd_end_idx]
        max_dd_start_idx = portfolio_value[portfolio_value == peak_value_before].index[0]
        
        # Calculate recovery (if any)
        if max_dd_end_idx < self.df.index[-1]:
            post_dd = portfolio_value[max_dd_end_idx:]
            recovery_idx = post_dd[post_dd >= peak_value_before].index
            if len(recovery_idx) > 0:
                recovery_date = recovery_idx[0]
                recovery_days = (recovery_date - max_dd_end_idx).days
            else:
                recovery_days = None  # Still in drawdown
        else:
            recovery_days = None
        
        # Average drawdown
        avg_drawdown = drawdown.mean()
        
        # Calmar Ratio (CAGR / Max Drawdown)
        cagr = self._calculate_return_metrics()['cagr']
        calmar_ratio = cagr / max_drawdown if max_drawdown > 0 else 0
        
        return {
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown * 100,
            'max_dd_start': max_dd_start_idx,
            'max_dd_end': max_dd_end_idx,
            'recovery_days': recovery_days,
            'avg_drawdown': avg_drawdown,
            'avg_drawdown_pct': avg_drawdown * 100,
            'calmar_ratio': calmar_ratio,
        }
    
    def _calculate_trade_metrics(self) -> TradeStats:
        """
        Calculate metrics based on individual trades.
        
        We pair buy/sell trades to calculate P&L per round-trip.
        """
        if not self.trades:
            return TradeStats()
        
        # Pair up trades (buy followed by sell)
        trade_pnls = []
        
        buys = [t for t in self.trades if t['type'] == 'BUY']
        sells = [t for t in self.trades if t['type'] == 'SELL']
        
        # Match buys to sells (simple sequential matching)
        for buy, sell in zip(buys, sells):
            # P&L = Sell proceeds - Buy capital used
            pnl = sell['proceeds'] - buy['capital_used']
            pnl_pct = (sell['proceeds'] / buy['capital_used'] - 1) * 100
            trade_pnls.append({
                'entry_date': buy['date'],
                'exit_date': sell['date'],
                'entry_price': buy['price'],
                'exit_price': sell['price'],
                'pnl': pnl,
                'pnl_pct': pnl_pct
            })
        
        if not trade_pnls:
            return TradeStats()
        
        # Calculate statistics
        pnls = [t['pnl'] for t in trade_pnls]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        
        total_trades = len(pnls)
        winning_trades = len(wins)
        losing_trades = len(losses)
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        avg_win = np.mean(wins) if wins else 0
        avg_loss = np.mean(losses) if losses else 0
        largest_win = max(wins) if wins else 0
        largest_loss = min(losses) if losses else 0
        
        gross_profit = sum(wins) if wins else 0
        gross_loss = abs(sum(losses)) if losses else 0.001  # Avoid division by zero
        profit_factor = gross_profit / gross_loss
        
        return TradeStats(
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            largest_win=largest_win,
            largest_loss=largest_loss,
            profit_factor=profit_factor
        )
    
    def _calculate_comparison_metrics(self) -> Dict:
        """
        Calculate metrics comparing strategy to benchmark.
        """
        strategy_returns = self.df['Portfolio_Returns'].dropna()
        benchmark_returns = self.df['Benchmark_Returns'].dropna()
        
        # Align the series
        aligned = pd.concat([strategy_returns, benchmark_returns], axis=1).dropna()
        if aligned.empty:
            return {}
        
        strategy_returns = aligned.iloc[:, 0]
        benchmark_returns = aligned.iloc[:, 1]
        
        # Total benchmark return
        benchmark_total = (self.df['Close'].iloc[-1] / self.df['Close'].iloc[0]) - 1
        strategy_total = self._calculate_return_metrics()['total_return']
        
        # Alpha (excess return over benchmark)
        alpha = strategy_total - benchmark_total
        
        # Beta (sensitivity to benchmark)
        covariance = strategy_returns.cov(benchmark_returns)
        benchmark_variance = benchmark_returns.var()
        beta = covariance / benchmark_variance if benchmark_variance > 0 else 0
        
        # Correlation
        correlation = strategy_returns.corr(benchmark_returns)
        
        # Information Ratio (risk-adjusted excess return)
        excess_returns = strategy_returns - benchmark_returns
        tracking_error = excess_returns.std() * np.sqrt(self.TRADING_DAYS)
        info_ratio = (excess_returns.mean() * self.TRADING_DAYS) / tracking_error if tracking_error > 0 else 0
        
        return {
            'benchmark_return': benchmark_total,
            'benchmark_return_pct': benchmark_total * 100,
            'alpha': alpha,
            'alpha_pct': alpha * 100,
            'beta': beta,
            'correlation': correlation,
            'information_ratio': info_ratio,
        }
    
    def print_report(self):
        """
        Print a comprehensive performance report.
        """
        metrics = self.calculate_all()
        
        print("\n" + "="*70)
        print("📊 PERFORMANCE REPORT")
        print("="*70)
        
        # Returns
        print("\n📈 RETURNS")
        print("-"*40)
        print(f"  Total Return:        {metrics['total_return_pct']:>10.2f}%")
        print(f"  CAGR:                {metrics['cagr_pct']:>10.2f}%")
        print(f"  Benchmark Return:    {metrics.get('benchmark_return_pct', 0):>10.2f}%")
        print(f"  Alpha (vs Benchmark):{metrics.get('alpha_pct', 0):>10.2f}%")
        
        # Risk
        print("\n⚠️  RISK METRICS")
        print("-"*40)
        print(f"  Annual Volatility:   {metrics['annualized_volatility_pct']:>10.2f}%")
        print(f"  Max Drawdown:        {metrics['max_drawdown_pct']:>10.2f}%")
        print(f"  Avg Drawdown:        {metrics['avg_drawdown_pct']:>10.2f}%")
        
        # Risk-Adjusted Returns
        print("\n⚖️  RISK-ADJUSTED METRICS")
        print("-"*40)
        print(f"  Sharpe Ratio:        {metrics['sharpe_ratio']:>10.2f}")
        print(f"  Sortino Ratio:       {metrics['sortino_ratio']:>10.2f}")
        print(f"  Calmar Ratio:        {metrics['calmar_ratio']:>10.2f}")
        print(f"  Information Ratio:   {metrics.get('information_ratio', 0):>10.2f}")
        
        # Benchmark Comparison
        print("\n📊 BENCHMARK COMPARISON")
        print("-"*40)
        print(f"  Beta:                {metrics.get('beta', 0):>10.2f}")
        print(f"  Correlation:         {metrics.get('correlation', 0):>10.2f}")
        
        # Trade Statistics
        if 'trade_stats' in metrics:
            ts = metrics['trade_stats']
            print("\n💹 TRADE STATISTICS")
            print("-"*40)
            print(f"  Total Trades:        {ts.total_trades:>10}")
            print(f"  Winning Trades:      {ts.winning_trades:>10}")
            print(f"  Losing Trades:       {ts.losing_trades:>10}")
            print(f"  Win Rate:            {ts.win_rate*100:>10.1f}%")
            print(f"  Avg Win:             ${ts.avg_win:>9,.2f}")
            print(f"  Avg Loss:            ${ts.avg_loss:>9,.2f}")
            print(f"  Largest Win:         ${ts.largest_win:>9,.2f}")
            print(f"  Largest Loss:        ${ts.largest_loss:>9,.2f}")
            print(f"  Profit Factor:       {ts.profit_factor:>10.2f}")
        
        # Additional Info
        print("\n📅 PERIOD")
        print("-"*40)
        print(f"  Start Date:          {self.df.index[0].date()}")
        print(f"  End Date:            {self.df.index[-1].date()}")
        print(f"  Trading Days:        {len(self.df)}")
        
        print("\n" + "="*70)
        
        return metrics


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
    
    # Run full pipeline
    fetcher = DataFetcher()
    processor = DataProcessor()
    
    df = fetcher.fetch("SPY", "2022-01-01", "2023-12-31")
    df = processor.process(df)
    
    strategy = RSIStrategy()
    df = strategy.generate_signals(df)
    
    engine = BacktestEngine()
    df = engine.run(df)
    
    # Calculate and print metrics
    metrics = PerformanceMetrics(df, engine.trades)
    metrics.print_report()
