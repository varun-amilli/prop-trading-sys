# ~/Documents/PycharmProjects/QTS/backtesting/engine.py

"""
QTS Backtesting Engine.

Evaluates historical performance of trading setups:
- Episodic Pivots
- High Tight Flags
- Pullback setups

Tracks:
- Win rate
- Average gain/loss
- Risk-adjusted returns
- Maximum drawdown
- Holding period statistics

Usage:
    from backtesting.engine import BacktestEngine

    engine = BacktestEngine()

    # Backtest episodic pivots
    results = engine.backtest_episodic_pivots(
        start_date=date(2025, 4, 1),
        end_date=date(2026, 2, 1)
    )

    # Print report
    engine.print_report(results)
"""

# =============================================================================
# PATH SETUP
# =============================================================================
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# =============================================================================
# IMPORTS
# =============================================================================
import logging
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

import pandas as pd
import numpy as np

from config.settings import EPISODIC_PIVOT_CONFIG, HTF_CONFIG
from database.connection import DatabaseConnection

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradeStatus(Enum):
    """Trade outcome status."""

    WIN = "win"
    LOSS = "loss"
    BREAKEVEN = "breakeven"
    OPEN = "open"


@dataclass
class Trade:
    """Represents a single trade."""

    symbol: str
    stock_id: int
    setup_type: str  # 'episodic_pivot', 'htf', 'pullback'
    entry_date: date
    entry_price: float
    entry_reason: str

    # Exit info (filled when trade closes)
    exit_date: Optional[date] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None

    # Risk management
    stop_price: Optional[float] = None
    target_price: Optional[float] = None

    # Calculated fields
    pnl_percent: Optional[float] = None
    pnl_dollars: Optional[float] = None
    holding_days: Optional[int] = None
    status: TradeStatus = TradeStatus.OPEN

    # Additional context
    rs_rank_at_entry: Optional[int] = None
    gap_percent: Optional[float] = None
    volume_ratio: Optional[float] = None

    def close(self, exit_date: date, exit_price: float, exit_reason: str):
        """Close the trade and calculate P&L."""
        self.exit_date = exit_date
        self.exit_price = exit_price
        self.exit_reason = exit_reason
        self.holding_days = (exit_date - self.entry_date).days

        self.pnl_percent = ((exit_price - self.entry_price) / self.entry_price) * 100

        if self.pnl_percent > 0.5:
            self.status = TradeStatus.WIN
        elif self.pnl_percent < -0.5:
            self.status = TradeStatus.LOSS
        else:
            self.status = TradeStatus.BREAKEVEN


@dataclass
class BacktestResults:
    """Contains results from a backtest run."""

    setup_type: str
    start_date: date
    end_date: date

    # Trade list
    trades: List[Trade] = field(default_factory=list)

    # Summary statistics (calculated after backtest)
    total_trades: int = 0
    winners: int = 0
    losers: int = 0
    breakeven: int = 0
    open_trades: int = 0

    win_rate: float = 0.0
    avg_gain: float = 0.0
    avg_loss: float = 0.0
    avg_pnl: float = 0.0
    total_pnl: float = 0.0

    profit_factor: float = 0.0
    avg_holding_days: float = 0.0
    max_gain: float = 0.0
    max_loss: float = 0.0

    # By exit reason
    exits_by_reason: Dict[str, int] = field(default_factory=dict)

    def calculate_statistics(self):
        """Calculate summary statistics from trades."""
        if not self.trades:
            return

        closed_trades = [t for t in self.trades if t.status != TradeStatus.OPEN]

        self.total_trades = len(self.trades)
        self.winners = len([t for t in closed_trades if t.status == TradeStatus.WIN])
        self.losers = len([t for t in closed_trades if t.status == TradeStatus.LOSS])
        self.breakeven = len(
            [t for t in closed_trades if t.status == TradeStatus.BREAKEVEN]
        )
        self.open_trades = len([t for t in self.trades if t.status == TradeStatus.OPEN])

        if closed_trades:
            self.win_rate = (self.winners / len(closed_trades)) * 100

            gains = [t.pnl_percent for t in closed_trades if t.pnl_percent > 0]
            losses = [t.pnl_percent for t in closed_trades if t.pnl_percent < 0]

            self.avg_gain = np.mean(gains) if gains else 0
            self.avg_loss = np.mean(losses) if losses else 0
            self.avg_pnl = np.mean([t.pnl_percent for t in closed_trades])
            self.total_pnl = sum([t.pnl_percent for t in closed_trades])

            total_gains = sum(gains) if gains else 0
            total_losses = abs(sum(losses)) if losses else 0
            self.profit_factor = (
                total_gains / total_losses if total_losses > 0 else float("inf")
            )

            self.avg_holding_days = np.mean(
                [t.holding_days for t in closed_trades if t.holding_days]
            )

            all_pnl = [t.pnl_percent for t in closed_trades]
            self.max_gain = max(all_pnl) if all_pnl else 0
            self.max_loss = min(all_pnl) if all_pnl else 0

            # Count by exit reason
            for trade in closed_trades:
                reason = trade.exit_reason or "unknown"
                self.exits_by_reason[reason] = self.exits_by_reason.get(reason, 0) + 1


class BacktestEngine:
    """
    Engine for backtesting trading strategies.

    Simulates trades based on historical setups and tracks performance.
    """

    def __init__(self):
        """Initialize the backtest engine."""
        logger.info("BacktestEngine initialized")

    def get_price_on_date(self, stock_id: int, target_date: date) -> Optional[Dict]:
        """
        Get OHLCV data for a stock on a specific date.

        Returns the next available trading day if target_date is not a trading day.
        """
        result = DatabaseConnection.execute_one(
            """
            SELECT date, open, high, low, close, volume
            FROM daily_prices
            WHERE stock_id = %s AND date >= %s
            ORDER BY date ASC
            LIMIT 1
            """,
            (stock_id, target_date),
        )
        return result

    def get_prices_after_date(
        self, stock_id: int, start_date: date, days: int = 60
    ) -> pd.DataFrame:
        """Get price data for N days after a date."""
        result = DatabaseConnection.execute_query(
            """
            SELECT date, open, high, low, close, volume
            FROM daily_prices
            WHERE stock_id = %s AND date >= %s
            ORDER BY date ASC
            LIMIT %s
            """,
            (stock_id, start_date, days),
        )

        if not result:
            return pd.DataFrame()

        df = pd.DataFrame(result)
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col].astype(float)
        return df

    # =========================================================================
    # EPISODIC PIVOT BACKTESTING
    # =========================================================================

    def backtest_episodic_pivots(
        self,
        start_date: date,
        end_date: date,
        entry_method: str = "breakout",  # 'breakout' or 'next_day'
        stop_method: str = "percent",  # 'percent' or 'atr'
        stop_percent: float = 8.0,  # Stop loss percentage
        target_percent: float = 20.0,  # Profit target percentage
        max_holding_days: int = 25,  # Max days to hold
    ) -> BacktestResults:
        """
        Backtest episodic pivot strategy.

        Entry Methods:
        - 'breakout': Enter when price breaks above pivot high
        - 'next_day': Enter at next day's open after pivot detected

        Exit Rules:
        - Stop loss hit
        - Profit target hit
        - Max holding days exceeded

        Args:
            start_date: Start of backtest period
            end_date: End of backtest period
            entry_method: How to enter trades
            stop_method: How to calculate stop loss
            stop_percent: Stop loss percentage from entry
            target_percent: Profit target percentage
            max_holding_days: Maximum holding period

        Returns:
            BacktestResults with all trades and statistics
        """
        logger.info(f"Backtesting Episodic Pivots: {start_date} to {end_date}")
        logger.info(
            f"  Entry: {entry_method}, Stop: {stop_percent}%, Target: {target_percent}%"
        )

        results = BacktestResults(
            setup_type="episodic_pivot", start_date=start_date, end_date=end_date
        )

        # Get all pivots in the date range
        pivots = DatabaseConnection.execute_query(
            """
            SELECT 
                ep.stock_id, s.symbol, ep.date, ep.gap_percent,
                ep.volume_ratio, ep.pivot_high, ep.rs_rank_at_gap,
                ep.dollar_volume, ep.close_in_range
            FROM episodic_pivots ep
            JOIN stocks s ON ep.stock_id = s.id
            WHERE ep.date BETWEEN %s AND %s
            ORDER BY ep.date
            """,
            (start_date, end_date),
        )

        logger.info(f"  Found {len(pivots)} pivots to test")

        for pivot in pivots:
            trade = self._simulate_pivot_trade(
                pivot=pivot,
                entry_method=entry_method,
                stop_percent=stop_percent,
                target_percent=target_percent,
                max_holding_days=max_holding_days,
                backtest_end=end_date,
            )

            if trade:
                results.trades.append(trade)

        results.calculate_statistics()

        logger.info(
            f"  Completed: {results.total_trades} trades, "
            f"{results.win_rate:.1f}% win rate"
        )

        return results

    def _simulate_pivot_trade(
        self,
        pivot: Dict,
        entry_method: str,
        stop_percent: float,
        target_percent: float,
        max_holding_days: int,
        backtest_end: date,
    ) -> Optional[Trade]:
        """Simulate a single pivot trade."""

        stock_id = pivot["stock_id"]
        symbol = pivot["symbol"]
        pivot_date = pivot["date"]
        pivot_high = float(pivot["pivot_high"])

        # Get prices after pivot
        prices = self.get_prices_after_date(
            stock_id, pivot_date, days=max_holding_days + 10
        )

        if len(prices) < 2:
            return None

        # Skip the pivot day itself
        prices = prices[prices["date"] > pivot_date].reset_index(drop=True)

        if prices.empty:
            return None

        # Determine entry
        if entry_method == "next_day":
            # Enter at next day's open
            entry_date = prices["date"].iloc[0]
            entry_price = prices["open"].iloc[0]
            entry_reason = "next_day_open"
        else:
            # Wait for breakout above pivot high
            entry_date = None
            entry_price = None

            for idx, row in prices.iterrows():
                if row["high"] > pivot_high:
                    entry_date = row["date"]
                    # Enter at the breakout level or open if gapped above
                    entry_price = max(pivot_high, row["open"])
                    entry_reason = "breakout"
                    break

            if entry_date is None:
                return None  # Never broke out

            # Filter prices to only those after entry
            prices = prices[prices["date"] >= entry_date].reset_index(drop=True)

        # Create trade
        trade = Trade(
            symbol=symbol,
            stock_id=stock_id,
            setup_type="episodic_pivot",
            entry_date=entry_date,
            entry_price=entry_price,
            entry_reason=entry_reason,
            stop_price=entry_price * (1 - stop_percent / 100),
            target_price=entry_price * (1 + target_percent / 100),
            rs_rank_at_entry=pivot["rs_rank_at_gap"],
            gap_percent=float(pivot["gap_percent"]),
            volume_ratio=float(pivot["volume_ratio"]),
        )

        # Simulate day by day
        for idx, row in prices.iterrows():
            current_date = row["date"]

            # Check if we've exceeded backtest end
            if current_date > backtest_end:
                break

            # Check stop loss (use low of day)
            if row["low"] <= trade.stop_price:
                trade.close(current_date, trade.stop_price, "stop_loss")
                return trade

            # Check profit target (use high of day)
            if row["high"] >= trade.target_price:
                trade.close(current_date, trade.target_price, "target_hit")
                return trade

            # Check max holding days
            days_held = (current_date - entry_date).days
            if days_held >= max_holding_days:
                trade.close(current_date, row["close"], "time_exit")
                return trade

        # If we get here, trade is still open or ran out of data
        if prices.empty or prices["date"].iloc[-1] >= backtest_end:
            # Close at last available price
            last_row = prices.iloc[-1] if not prices.empty else None
            if last_row is not None:
                trade.close(last_row["date"], last_row["close"], "end_of_backtest")

        return trade

    # =========================================================================
    # HIGH TIGHT FLAG BACKTESTING
    # =========================================================================

    def backtest_htf(
        self,
        start_date: date,
        end_date: date,
        min_pole_gain: float = 30.0,  # Minimum pole gain to trade
        stop_percent: float = 10.0,  # Stop loss percentage
        target_percent: float = 25.0,  # Profit target percentage
        max_holding_days: int = 30,  # Max days to hold
        ideal_only: bool = False,  # Only trade 100%+ pole setups
    ) -> BacktestResults:
        """
        Backtest High Tight Flag strategy.

        Entry: Buy when price breaks above the flag high (breakout level).

        Exit Rules:
        - Stop loss hit
        - Profit target hit
        - Max holding days exceeded

        Args:
            start_date: Start of backtest period
            end_date: End of backtest period
            min_pole_gain: Minimum pole gain percentage to consider
            stop_percent: Stop loss percentage from entry
            target_percent: Profit target percentage
            max_holding_days: Maximum holding period
            ideal_only: If True, only trade setups with 100%+ pole gains

        Returns:
            BacktestResults with all trades and statistics
        """
        min_gain = 100.0 if ideal_only else min_pole_gain

        logger.info(f"Backtesting HTF: {start_date} to {end_date}")
        logger.info(
            f"  Min Pole Gain: {min_gain}%, Stop: {stop_percent}%, Target: {target_percent}%"
        )

        results = BacktestResults(
            setup_type="htf" + ("_ideal" if ideal_only else ""),
            start_date=start_date,
            end_date=end_date,
        )

        # Get all HTF setups in the date range
        htfs = DatabaseConnection.execute_query(
            """
            SELECT 
                htf.stock_id, s.symbol, htf.flag_start_date,
                htf.pole_gain_percent, htf.pole_days,
                htf.flag_depth_percent, htf.flag_days,
                htf.breakout_level, htf.volume_contraction
            FROM high_tight_flags htf
            JOIN stocks s ON htf.stock_id = s.id
            WHERE htf.flag_start_date BETWEEN %s AND %s
              AND htf.pole_gain_percent >= %s
            ORDER BY htf.flag_start_date
            """,
            (start_date, end_date, min_gain),
        )

        logger.info(f"  Found {len(htfs)} HTF setups to test")

        for htf in htfs:
            trade = self._simulate_htf_trade(
                htf=htf,
                stop_percent=stop_percent,
                target_percent=target_percent,
                max_holding_days=max_holding_days,
                backtest_end=end_date,
            )

            if trade:
                results.trades.append(trade)

        results.calculate_statistics()

        logger.info(
            f"  Completed: {results.total_trades} trades, "
            f"{results.win_rate:.1f}% win rate"
        )

        return results

    def _simulate_htf_trade(
        self,
        htf: Dict,
        stop_percent: float,
        target_percent: float,
        max_holding_days: int,
        backtest_end: date,
    ) -> Optional[Trade]:
        """Simulate a single HTF trade."""

        stock_id = htf["stock_id"]
        symbol = htf["symbol"]
        flag_start = htf["flag_start_date"]
        breakout_level = float(htf["breakout_level"])

        # Get prices after flag start
        prices = self.get_prices_after_date(
            stock_id, flag_start, days=max_holding_days + 30
        )

        if len(prices) < 2:
            return None

        # Look for breakout
        entry_date = None
        entry_price = None

        for idx, row in prices.iterrows():
            if row["high"] > breakout_level:
                entry_date = row["date"]
                entry_price = max(breakout_level, row["open"])
                break

        if entry_date is None:
            return None  # Never broke out

        # Filter prices to after entry
        entry_idx = prices[prices["date"] == entry_date].index[0]
        prices = prices.iloc[entry_idx:].reset_index(drop=True)

        # Create trade
        trade = Trade(
            symbol=symbol,
            stock_id=stock_id,
            setup_type="htf",
            entry_date=entry_date,
            entry_price=entry_price,
            entry_reason="breakout",
            stop_price=entry_price * (1 - stop_percent / 100),
            target_price=entry_price * (1 + target_percent / 100),
            gap_percent=float(htf["pole_gain_percent"]),  # Store pole gain here
        )

        # Simulate day by day
        for idx, row in prices.iterrows():
            if idx == 0:
                continue  # Skip entry day

            current_date = row["date"]

            if current_date > backtest_end:
                break

            # Check stop loss
            if row["low"] <= trade.stop_price:
                trade.close(current_date, trade.stop_price, "stop_loss")
                return trade

            # Check profit target
            if row["high"] >= trade.target_price:
                trade.close(current_date, trade.target_price, "target_hit")
                return trade

            # Check max holding days
            days_held = (current_date - entry_date).days
            if days_held >= max_holding_days:
                trade.close(current_date, row["close"], "time_exit")
                return trade

        # Close at end of data
        if not prices.empty:
            last_row = prices.iloc[-1]
            trade.close(last_row["date"], last_row["close"], "end_of_backtest")

        return trade

    # =========================================================================
    # REPORTING
    # =========================================================================

    def print_report(self, results: BacktestResults):
        """Print a formatted backtest report."""

        print("\n" + "=" * 70)
        print(f"BACKTEST REPORT: {results.setup_type.upper()}")
        print("=" * 70)
        print(f"Period: {results.start_date} to {results.end_date}")
        print("-" * 70)

        print("\nTRADE SUMMARY")
        print("-" * 40)
        print(f"  Total Trades:     {results.total_trades}")
        print(f"  Winners:          {results.winners}")
        print(f"  Losers:           {results.losers}")
        print(f"  Breakeven:        {results.breakeven}")
        print(f"  Open:             {results.open_trades}")

        print("\nPERFORMANCE METRICS")
        print("-" * 40)
        print(f"  Win Rate:         {results.win_rate:.1f}%")
        print(f"  Avg Gain:         +{results.avg_gain:.2f}%")
        print(f"  Avg Loss:         {results.avg_loss:.2f}%")
        print(f"  Avg P&L:          {results.avg_pnl:+.2f}%")
        print(f"  Total P&L:        {results.total_pnl:+.2f}%")
        print(f"  Profit Factor:    {results.profit_factor:.2f}")
        print(f"  Max Gain:         +{results.max_gain:.2f}%")
        print(f"  Max Loss:         {results.max_loss:.2f}%")
        print(f"  Avg Holding Days: {results.avg_holding_days:.1f}")

        if results.exits_by_reason:
            print("\nEXITS BY REASON")
            print("-" * 40)
            for reason, count in sorted(
                results.exits_by_reason.items(), key=lambda x: x[1], reverse=True
            ):
                pct = count / (results.total_trades - results.open_trades) * 100
                print(f"  {reason:20} {count:4} ({pct:.1f}%)")

        # Show best and worst trades
        closed_trades = [t for t in results.trades if t.status != TradeStatus.OPEN]

        if closed_trades:
            sorted_by_pnl = sorted(
                closed_trades, key=lambda t: t.pnl_percent or 0, reverse=True
            )

            print("\nTOP 5 WINNERS")
            print("-" * 40)
            for trade in sorted_by_pnl[:5]:
                print(
                    f"  {trade.symbol:6} +{trade.pnl_percent:.1f}%  "
                    f"({trade.entry_date} to {trade.exit_date}, {trade.holding_days}d)"
                )

            print("\nTOP 5 LOSERS")
            print("-" * 40)
            for trade in sorted_by_pnl[-5:]:
                print(
                    f"  {trade.symbol:6} {trade.pnl_percent:.1f}%  "
                    f"({trade.entry_date} to {trade.exit_date}, {trade.holding_days}d)"
                )

        print("\n" + "=" * 70)

    def generate_trade_log(self, results: BacktestResults) -> pd.DataFrame:
        """Generate a DataFrame with all trade details."""

        trades_data = []

        for t in results.trades:
            trades_data.append(
                {
                    "symbol": t.symbol,
                    "setup_type": t.setup_type,
                    "entry_date": t.entry_date,
                    "entry_price": t.entry_price,
                    "entry_reason": t.entry_reason,
                    "exit_date": t.exit_date,
                    "exit_price": t.exit_price,
                    "exit_reason": t.exit_reason,
                    "pnl_percent": t.pnl_percent,
                    "holding_days": t.holding_days,
                    "status": t.status.value,
                    "rs_rank": t.rs_rank_at_entry,
                    "gap_percent": t.gap_percent,
                    "volume_ratio": t.volume_ratio,
                }
            )

        return pd.DataFrame(trades_data)

    def compare_strategies(self, results_list: List[BacktestResults]):
        """Compare multiple backtest results side by side."""

        print("\n" + "=" * 90)
        print("STRATEGY COMPARISON")
        print("=" * 90)

        headers = ["Metric"] + [r.setup_type for r in results_list]

        rows = [
            ["Total Trades"] + [str(r.total_trades) for r in results_list],
            ["Win Rate"] + [f"{r.win_rate:.1f}%" for r in results_list],
            ["Avg Gain"] + [f"+{r.avg_gain:.1f}%" for r in results_list],
            ["Avg Loss"] + [f"{r.avg_loss:.1f}%" for r in results_list],
            ["Avg P&L"] + [f"{r.avg_pnl:+.1f}%" for r in results_list],
            ["Total P&L"] + [f"{r.total_pnl:+.1f}%" for r in results_list],
            ["Profit Factor"] + [f"{r.profit_factor:.2f}" for r in results_list],
            ["Avg Hold Days"] + [f"{r.avg_holding_days:.1f}" for r in results_list],
        ]

        # Calculate column widths
        col_widths = [
            max(len(str(row[i])) for row in [headers] + rows) + 2
            for i in range(len(headers))
        ]

        # Print header
        header_line = "".join(h.ljust(w) for h, w in zip(headers, col_widths))
        print(header_line)
        print("-" * len(header_line))

        # Print rows
        for row in rows:
            print("".join(str(v).ljust(w) for v, w in zip(row, col_widths)))

        print("=" * 90)

    # Add this method to BacktestEngine class
    def _simulate_pivot_trade_qullamaggie(
        self,
        pivot: Dict,
        stop_buffer_percent: float,  # Buffer below gap day low (e.g., 1%)
        ema_period: int,  # EMA to trail (10 or 21)
        max_holding_days: int,
        backtest_end: date,
        max_gain_cap: float = 100.0,  # Cap gains to filter outliers
    ) -> Optional[Trade]:
        """
        Simulate a pivot trade using authentic Qullamaggie rules.

        Entry: Next day's open after gap day.
        Initial Stop: Below the gap day's low (with small buffer).
        Trail: Close below the EMA.

        Args:
            pivot: Pivot data dict
            stop_buffer_percent: Buffer below gap day low (e.g., 1% = stop at low * 0.99)
            ema_period: EMA period to trail (10 or 21)
            max_holding_days: Maximum holding period
            backtest_end: End date of backtest
            max_gain_cap: Cap gains at this % to filter outliers (None = no cap)
        """
        stock_id = pivot["stock_id"]
        symbol = pivot["symbol"]
        pivot_date = pivot["date"]

        # Get extended price history for EMA calculation
        lookback_start = pivot_date - timedelta(days=50)

        prices = DatabaseConnection.execute_query(
            """
            SELECT date, open, high, low, close, volume
            FROM daily_prices
            WHERE stock_id = %s AND date >= %s
            ORDER BY date ASC
            """,
            (stock_id, lookback_start),
        )

        if len(prices) < ema_period + 5:
            return None

        df = pd.DataFrame(prices)
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col].astype(float)

        # Calculate EMA
        df["ema"] = df["close"].ewm(span=ema_period, adjust=False).mean()

        # Find gap day
        gap_day_mask = df["date"] == pivot_date
        if not gap_day_mask.any():
            return None

        gap_day_idx = df[gap_day_mask].index[0]
        gap_day_low = df.loc[gap_day_idx, "low"]
        gap_day_close = df.loc[gap_day_idx, "close"]

        # Entry is next day after gap
        if gap_day_idx + 1 >= len(df):
            return None

        entry_idx = gap_day_idx + 1
        entry_date = df.loc[entry_idx, "date"]
        entry_price = df.loc[entry_idx, "open"]

        # Initial stop: below gap day low with buffer
        initial_stop = gap_day_low * (1 - stop_buffer_percent / 100)

        # Calculate initial risk for position sizing reference
        initial_risk_percent = ((entry_price - initial_stop) / entry_price) * 100

        trade = Trade(
            symbol=symbol,
            stock_id=stock_id,
            setup_type=f"ep_qm_ema{ema_period}",
            entry_date=entry_date,
            entry_price=entry_price,
            entry_reason="next_day_open",
            stop_price=initial_stop,
            rs_rank_at_entry=pivot["rs_rank_at_gap"],
            gap_percent=float(pivot["gap_percent"]),
            volume_ratio=float(pivot["volume_ratio"]),
        )

        # Track for trailing
        highest_close = entry_price
        stop_is_trailing = False

        # Simulate day by day
        for idx in range(entry_idx + 1, len(df)):
            row = df.loc[idx]
            current_date = row["date"]

            if current_date > backtest_end:
                break

            current_open = row["open"]
            current_low = row["low"]
            current_close = row["close"]
            current_ema = row["ema"]

            # Update highest close
            if current_close > highest_close:
                highest_close = current_close

            # Check initial stop (intraday low)
            if current_low <= initial_stop:
                # Gap down scenario - exit at open if it gaps below stop
                exit_price = min(current_open, initial_stop)
                trade.close(current_date, exit_price, "initial_stop")
                return trade

            # Once in profit, switch to EMA trail
            # Qullamaggie waits for the stock to "prove itself" before trailing
            current_gain = ((current_close / entry_price) - 1) * 100

            if current_gain >= 10:  # Start trailing after 10% gain
                stop_is_trailing = True

            # Check EMA trail stop (close below EMA)
            if stop_is_trailing and current_close < current_ema:
                # Apply gain cap if specified
                raw_pnl = ((current_close - entry_price) / entry_price) * 100
                if max_gain_cap and raw_pnl > max_gain_cap:
                    capped_exit_price = entry_price * (1 + max_gain_cap / 100)
                    trade.close(
                        current_date, capped_exit_price, "ema_trail_stop_capped"
                    )
                else:
                    trade.close(current_date, current_close, "ema_trail_stop")
                return trade

            # Check max holding days
            days_held = (current_date - entry_date).days
            if days_held >= max_holding_days:
                raw_pnl = ((current_close - entry_price) / entry_price) * 100
                if max_gain_cap and raw_pnl > max_gain_cap:
                    capped_exit_price = entry_price * (1 + max_gain_cap / 100)
                    trade.close(current_date, capped_exit_price, "time_exit_capped")
                else:
                    trade.close(current_date, current_close, "time_exit")
                return trade

        # Close at end of data
        if len(df) > entry_idx:
            last_row = df.iloc[-1]
            raw_pnl = ((last_row["close"] - entry_price) / entry_price) * 100
            if max_gain_cap and raw_pnl > max_gain_cap:
                capped_exit_price = entry_price * (1 + max_gain_cap / 100)
                trade.close(
                    last_row["date"], capped_exit_price, "end_of_backtest_capped"
                )
            else:
                trade.close(last_row["date"], last_row["close"], "end_of_backtest")

        return trade

    def backtest_episodic_pivots_qullamaggie(
        self,
        start_date: date,
        end_date: date,
        stop_buffer_percent: float = 1.0,
        ema_period: int = 10,
        max_holding_days: int = 30,
        max_gain_cap: float = 100.0,
        excluded_symbols: List[str] = None,
        min_prior_dollar_volume: float = 5_000_000,  # Add this parameter
        first_gap_only_days: int = 20,  # Add this parameter
    ) -> BacktestResults:
        """
        Backtest episodic pivots using authentic Qullamaggie rules.

        Rules:
        - Entry: Next day open after gap
        - Initial Stop: Below gap day low (with buffer)
        - Trail: Close below EMA (starts after 10% gain)
        - Exit: EMA close or max holding days

        Filters:
        - min_prior_dollar_volume: Minimum avg daily $ volume in 20 days before pivot
        - first_gap_only_days: Skip if another gap occurred within N days before

        Args:
            start_date: Start of backtest period
            end_date: End of backtest period
            stop_buffer_percent: Buffer below gap day low
            ema_period: EMA period for trailing (10 or 21)
            max_holding_days: Maximum holding period
            max_gain_cap: Cap individual gains (filters outliers)
            excluded_symbols: List of symbols to exclude
            min_prior_dollar_volume: Minimum avg daily dollar volume before pivot
            first_gap_only_days: Skip pivots if another gap within N days before

        Returns:
            BacktestResults with all trades and statistics
        """
        excluded_symbols = excluded_symbols or []

        logger.info(
            f"Backtesting Episodic Pivots (Qullamaggie Style): {start_date} to {end_date}"
        )
        logger.info(
            f"  Stop: Gap day low - {stop_buffer_percent}%, Trail: {ema_period} EMA"
        )
        logger.info(f"  Max Gain Cap: {max_gain_cap}%, Excluded: {excluded_symbols}")
        logger.info(
            f"  Min Prior $ Volume: ${min_prior_dollar_volume:,.0f}, First Gap Only: {first_gap_only_days}d"
        )

        results = BacktestResults(
            setup_type=f"ep_qm_ema{ema_period}",
            start_date=start_date,
            end_date=end_date,
        )

        # Get all pivots with filters applied

        # Build interval string in Python to avoid parameter issues
        interval_str = f"{first_gap_only_days} days"

        pivots = DatabaseConnection.execute_query(
            f"""
            WITH pivot_with_prior AS (
                SELECT 
                    ep.stock_id, 
                    s.symbol, 
                    ep.date, 
                    ep.gap_percent,
                    ep.volume_ratio, 
                    ep.pivot_high, 
                    ep.rs_rank_at_gap,
                    ep.dollar_volume, 
                    ep.close_in_range,
                    -- Calculate avg dollar volume in 20 days before pivot
                    (
                        SELECT AVG(dp.volume * dp.close) 
                        FROM daily_prices dp 
                        WHERE dp.stock_id = ep.stock_id 
                        AND dp.date < ep.date 
                        AND dp.date >= ep.date - INTERVAL '20 days'
                    ) as prior_dollar_volume,
                    -- Check if there's ANY gap >= 8%% within N days before this one
                    (
                        SELECT COUNT(*) 
                        FROM daily_metrics dm
                        WHERE dm.stock_id = ep.stock_id 
                        AND dm.date < ep.date 
                        AND dm.date >= ep.date - INTERVAL '{interval_str}'
                        AND dm.gap_percent >= 8.0
                    ) as prior_gap_count
                FROM episodic_pivots ep
                JOIN stocks s ON ep.stock_id = s.id
                WHERE ep.date BETWEEN %s AND %s
            )
            SELECT * FROM pivot_with_prior
            WHERE prior_dollar_volume >= %s
              AND prior_gap_count = 0
            ORDER BY date
            """,
            (start_date, end_date, min_prior_dollar_volume),
        )

        # Filter excluded symbols
        pivots = [p for p in pivots if p["symbol"] not in excluded_symbols]

        logger.info(f"  Found {len(pivots)} pivots to test (after filters)")

        for pivot in pivots:
            trade = self._simulate_pivot_trade_qullamaggie(
                pivot=pivot,
                stop_buffer_percent=stop_buffer_percent,
                ema_period=ema_period,
                max_holding_days=max_holding_days,
                backtest_end=end_date,
                max_gain_cap=max_gain_cap,
            )

            if trade:
                results.trades.append(trade)

        results.calculate_statistics()

        logger.info(
            f"  Completed: {results.total_trades} trades, "
            f"{results.win_rate:.1f}% win rate"
        )

        return results


# =============================================================================
# BACKTEST SCRIPT
# =============================================================================


def main():
    """Run backtests and generate reports."""

    print("\n" + "=" * 70)
    print("QTS BACKTESTING - QULLAMAGGIE STYLE")
    print("=" * 70)

    engine = BacktestEngine()

    # Get date range from our data
    date_range = DatabaseConnection.execute_one("""
        SELECT MIN(date) as start_date, MAX(date) as end_date
        FROM daily_metrics
        """)

    start_date = date_range["start_date"]
    end_date = date_range["end_date"]

    print(f"Data available: {start_date} to {end_date}")

    # Outliers to exclude
    outliers = ["ABVX"]  # BULL should now be filtered by min_prior_dollar_volume

    results_list = []

    # =================================================================
    # QULLAMAGGIE STYLE BACKTESTS (with new filters)
    # =================================================================

    # Backtest 1: QM Style - 10 EMA Trail
    print("\n" + "-" * 70)
    print("Running Qullamaggie Style (10 EMA Trail)...")
    print("-" * 70)

    qm_ema10 = engine.backtest_episodic_pivots_qullamaggie(
        start_date=start_date,
        end_date=end_date,
        stop_buffer_percent=1.0,
        ema_period=10,
        max_holding_days=30,
        max_gain_cap=100.0,
        excluded_symbols=outliers,
        min_prior_dollar_volume=5_000_000,  # $5M min daily volume
        first_gap_only_days=20,  # Skip if gap within 20 days
    )
    engine.print_report(qm_ema10)
    results_list.append(qm_ema10)

    # Backtest 2: QM Style - 21 EMA Trail
    print("\n" + "-" * 70)
    print("Running Qullamaggie Style (21 EMA Trail)...")
    print("-" * 70)

    qm_ema21 = engine.backtest_episodic_pivots_qullamaggie(
        start_date=start_date,
        end_date=end_date,
        stop_buffer_percent=1.0,
        ema_period=21,
        max_holding_days=30,
        max_gain_cap=100.0,
        excluded_symbols=outliers,
        min_prior_dollar_volume=5_000_000,
        first_gap_only_days=20,
    )
    engine.print_report(qm_ema21)
    results_list.append(qm_ema21)

    # Backtest 3: QM Style - No Filters (for comparison)
    print("\n" + "-" * 70)
    print("Running Qullamaggie Style (No Filters - Comparison)...")
    print("-" * 70)

    qm_no_filter = engine.backtest_episodic_pivots_qullamaggie(
        start_date=start_date,
        end_date=end_date,
        stop_buffer_percent=1.0,
        ema_period=10,
        max_holding_days=30,
        max_gain_cap=100.0,
        excluded_symbols=outliers,
        min_prior_dollar_volume=0,  # No volume filter
        first_gap_only_days=0,  # No first-gap filter
    )
    qm_no_filter.setup_type = "ep_qm_no_filter"
    engine.print_report(qm_no_filter)
    results_list.append(qm_no_filter)

    # Compare all strategies
    engine.compare_strategies(results_list)

    # =================================================================
    # DIAGNOSTIC: Show what got filtered
    # =================================================================
    print("\n" + "-" * 70)
    print("FILTER ANALYSIS")
    print("-" * 70)

    # Count pivots filtered by each criterion
    total_pivots = DatabaseConnection.execute_one(
        "SELECT COUNT(*) as count FROM episodic_pivots WHERE date BETWEEN %s AND %s",
        (start_date, end_date),
    )["count"]

    low_volume = DatabaseConnection.execute_one(
        """
        SELECT COUNT(*) as count FROM episodic_pivots ep
        WHERE ep.date BETWEEN %s AND %s
        AND (
            SELECT AVG(dp.volume * dp.close) 
            FROM daily_prices dp 
            WHERE dp.stock_id = ep.stock_id 
            AND dp.date < ep.date 
            AND dp.date >= ep.date - INTERVAL '20 days'
        ) < 5000000
        """,
        (start_date, end_date),
    )["count"]

    follow_on_gaps = DatabaseConnection.execute_one(
        """
        SELECT COUNT(*) as count FROM episodic_pivots ep
        WHERE ep.date BETWEEN %s AND %s
        AND (
            SELECT COUNT(*) 
            FROM episodic_pivots ep2 
            WHERE ep2.stock_id = ep.stock_id 
            AND ep2.date < ep.date 
            AND ep2.date >= ep.date - INTERVAL '20 days'
        ) > 0
        """,
        (start_date, end_date),
    )["count"]

    print(f"  Total pivots in period: {total_pivots}")
    print(f"  Filtered by low prior volume (<$5M): {low_volume}")
    print(f"  Filtered by follow-on gap (within 20d): {follow_on_gaps}")
    print(
        f"  Remaining after filters: ~{total_pivots - low_volume - follow_on_gaps} (approximate)"
    )

    # Save trade logs
    print("\n" + "-" * 70)
    print("Saving trade logs...")

    logs_dir = PROJECT_ROOT / "reports"
    logs_dir.mkdir(exist_ok=True)

    for results in results_list:
        df = engine.generate_trade_log(results)
        filename = f"backtest_{results.setup_type}_{date.today()}.csv"
        df.to_csv(logs_dir / filename, index=False)
        print(f"  Saved: {filename}")

    print("\n" + "=" * 70)
    print("Backtesting complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
