# ~/Documents/PycharmProjects/QTS/indicators/calculator.py

"""
Technical Indicators and Metrics Calculator for QTS.

This module computes all daily metrics for stocks in our universe:
- Moving averages (SMA, EMA)
- Distance from key levels (MAs, 52-week high/low)
- Volume analysis (relative volume, dollar volume)
- Momentum (percent changes over various periods)
- Relative strength vs SPY (raw and percentile rank)
- Volatility (ADR%, ATR)
- Price action (gap%, position in range)

Design Philosophy:
    Metrics are computed in bulk using pandas/numpy for efficiency.
    Results are stored in the daily_metrics table for fast querying.
    Calculations use adjusted close prices to handle splits/dividends.

Usage:
    from indicators.calculator import MetricsCalculator

    calc = MetricsCalculator()

    # Calculate metrics for all stocks for a specific date
    calc.calculate_all_metrics(date(2025, 1, 31))

    # Backfill metrics for date range
    calc.backfill_metrics(start_date, end_date)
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
from typing import Dict, List, Optional, Tuple, Any
import time

import pandas as pd
import numpy as np

from config.settings import RS_CONFIG, PHASE_1_METRICS
from database.connection import DatabaseConnection
from data.universe import UniverseManager

# Module logger
logger = logging.getLogger(__name__)


class MetricsCalculator:
    """
    Calculates technical indicators and metrics for all stocks.

    Computes metrics in bulk for efficiency, then stores results in
    the daily_metrics table for fast screening queries.

    Attributes:
        universe_manager: For symbol/ID lookups
        spy_data: Cached SPY price data for RS calculations

    Example:
        calc = MetricsCalculator()

        # Calculate for a specific date
        stats = calc.calculate_all_metrics(date(2025, 1, 31))

        # Backfill historical metrics
        calc.backfill_metrics(date(2024, 1, 1), date(2025, 1, 31))
    """

    def __init__(self):
        """Initialize the MetricsCalculator."""
        self.universe_manager = UniverseManager()
        self._spy_data = None
        self._qqq_data = None
        logger.info("MetricsCalculator initialized")

    # =========================================================================
    # DATA LOADING
    # =========================================================================

    def get_stock_prices(
        self, stock_id: int, end_date: date, lookback_days: int = 300
    ) -> Optional[pd.DataFrame]:
        """
        Load price history for a single stock.

        Args:
            stock_id: Database ID of the stock
            end_date: End date for the data (inclusive)
            lookback_days: Number of calendar days to load

        Returns:
            DataFrame with columns: date, open, high, low, close, volume, adjusted_close
            Sorted by date ascending (oldest first)
        """
        start_date = end_date - timedelta(days=lookback_days)

        result = DatabaseConnection.execute_query(
            """
            SELECT date, open, high, low, close, volume, adjusted_close
            FROM daily_prices
            WHERE stock_id = %s AND date BETWEEN %s AND %s
            ORDER BY date ASC
            """,
            (stock_id, start_date, end_date),
        )

        if not result:
            return None

        df = pd.DataFrame(result)
        df["date"] = pd.to_datetime(df["date"]).dt.date

        # Convert to float for calculations
        for col in ["open", "high", "low", "close", "adjusted_close"]:
            df[col] = df[col].astype(float)
        df["volume"] = df["volume"].astype(np.int64)

        return df

    def get_spy_prices(self, end_date: date, lookback_days: int = 300) -> pd.DataFrame:
        """
        Load SPY price history (cached for efficiency).

        Args:
            end_date: End date for the data
            lookback_days: Number of calendar days to load

        Returns:
            DataFrame with SPY price data
        """
        start_date = end_date - timedelta(days=lookback_days)

        result = DatabaseConnection.execute_query(
            """
            SELECT date, open, high, low, close, volume, adjusted_close
            FROM index_prices
            WHERE symbol = 'SPY' AND date BETWEEN %s AND %s
            ORDER BY date ASC
            """,
            (start_date, end_date),
        )

        df = pd.DataFrame(result)
        df["date"] = pd.to_datetime(df["date"]).dt.date

        for col in ["open", "high", "low", "close", "adjusted_close"]:
            df[col] = df[col].astype(float)

        return df

    def get_all_stock_prices_for_date(
        self, calc_date: date, lookback_days: int = 300
    ) -> Dict[int, pd.DataFrame]:
        """
        Load price history for all active stocks.

        Efficiently loads all data in one query, then groups by stock.

        Args:
            calc_date: The date we're calculating metrics for
            lookback_days: Calendar days of history to load

        Returns:
            Dict mapping stock_id -> DataFrame of price history
        """
        start_date = calc_date - timedelta(days=lookback_days)

        logger.info(f"Loading price data from {start_date} to {calc_date}...")

        result = DatabaseConnection.execute_query(
            """
            SELECT dp.stock_id, dp.date, dp.open, dp.high, dp.low, 
                   dp.close, dp.volume, dp.adjusted_close
            FROM daily_prices dp
            JOIN stocks s ON dp.stock_id = s.id
            WHERE s.is_active = TRUE 
              AND dp.date BETWEEN %s AND %s
            ORDER BY dp.stock_id, dp.date ASC
            """,
            (start_date, calc_date),
        )

        if not result:
            logger.warning("No price data found")
            return {}

        # Convert to DataFrame
        df = pd.DataFrame(result)
        df["date"] = pd.to_datetime(df["date"]).dt.date

        for col in ["open", "high", "low", "close", "adjusted_close"]:
            df[col] = df[col].astype(float)
        df["volume"] = df["volume"].astype(np.int64)

        # Group by stock_id
        stock_data = {}
        for stock_id, group in df.groupby("stock_id"):
            stock_data[stock_id] = group.reset_index(drop=True)

        logger.info(f"Loaded data for {len(stock_data)} stocks")
        return stock_data

    # =========================================================================
    # MOVING AVERAGE CALCULATIONS
    # =========================================================================

    @staticmethod
    def calc_sma(prices: pd.Series, period: int) -> Optional[float]:
        """
        Calculate Simple Moving Average.

        Args:
            prices: Series of prices (typically adjusted_close)
            period: Number of periods for the average

        Returns:
            SMA value or None if insufficient data
        """
        if len(prices) < period:
            return None
        return prices.iloc[-period:].mean()

    @staticmethod
    def calc_ema(prices: pd.Series, period: int) -> Optional[float]:
        """
        Calculate Exponential Moving Average.

        Uses pandas ewm with span parameter for standard EMA calculation.

        Args:
            prices: Series of prices
            period: EMA period (span)

        Returns:
            EMA value or None if insufficient data
        """
        if len(prices) < period:
            return None
        # EMA needs the full series for accurate calculation
        ema = prices.ewm(span=period, adjust=False).mean()
        return ema.iloc[-1]

    def calc_all_moving_averages(self, df: pd.DataFrame) -> Dict[str, Optional[float]]:
        """
        Calculate all moving averages for a stock.

        Args:
            df: DataFrame with price data (must have 'adjusted_close' column)

        Returns:
            Dict with all MA values (sma_10, sma_20, etc.)
        """
        prices = df["adjusted_close"]

        return {
            # Simple Moving Averages
            "sma_10": self.calc_sma(prices, 10),
            "sma_20": self.calc_sma(prices, 20),
            "sma_50": self.calc_sma(prices, 50),
            "sma_150": self.calc_sma(prices, 150),
            "sma_200": self.calc_sma(prices, 200),
            # Exponential Moving Averages
            "ema_10": self.calc_ema(prices, 10),
            "ema_20": self.calc_ema(prices, 20),
            "ema_21": self.calc_ema(prices, 21),
            "ema_50": self.calc_ema(prices, 50),
            "ema_150": self.calc_ema(prices, 150),
            "ema_200": self.calc_ema(prices, 200),
        }

    # =========================================================================
    # DISTANCE FROM LEVELS
    # =========================================================================

    @staticmethod
    def calc_pct_from(current_price: float, level: Optional[float]) -> Optional[float]:
        """
        Calculate percentage distance from a level.

        Positive = price above level, Negative = price below level.

        Args:
            current_price: Current stock price
            level: Reference level (MA, high, low, etc.)

        Returns:
            Percentage distance or None if level is None/zero
        """
        if level is None or level == 0:
            return None
        return ((current_price / level) - 1) * 100

    def calc_distance_metrics(
        self, df: pd.DataFrame, mas: Dict[str, Optional[float]]
    ) -> Dict[str, Optional[float]]:
        """
        Calculate percentage distance from key levels.

        Args:
            df: DataFrame with price data
            mas: Dict of moving average values

        Returns:
            Dict with distance metrics (pct_from_52w_high, pct_from_20sma, etc.)
        """
        current_price = df["adjusted_close"].iloc[-1]

        # 52-week high/low (252 trading days)
        if len(df) >= 252:
            high_52w = df["high"].iloc[-252:].max()
            low_52w = df["low"].iloc[-252:].min()
        else:
            high_52w = df["high"].max()
            low_52w = df["low"].min()

        return {
            # 52-week levels
            "pct_from_52w_high": self.calc_pct_from(current_price, high_52w),
            "pct_from_52w_low": self.calc_pct_from(current_price, low_52w),
            # Distance from SMAs
            "pct_from_10sma": self.calc_pct_from(current_price, mas.get("sma_10")),
            "pct_from_20sma": self.calc_pct_from(current_price, mas.get("sma_20")),
            "pct_from_50sma": self.calc_pct_from(current_price, mas.get("sma_50")),
            "pct_from_150sma": self.calc_pct_from(current_price, mas.get("sma_150")),
            "pct_from_200sma": self.calc_pct_from(current_price, mas.get("sma_200")),
            # Distance from EMAs
            "pct_from_10ema": self.calc_pct_from(current_price, mas.get("ema_10")),
            "pct_from_20ema": self.calc_pct_from(current_price, mas.get("ema_20")),
            "pct_from_21ema": self.calc_pct_from(current_price, mas.get("ema_21")),
            "pct_from_50ema": self.calc_pct_from(current_price, mas.get("ema_50")),
            "pct_from_150ema": self.calc_pct_from(current_price, mas.get("ema_150")),
            "pct_from_200ema": self.calc_pct_from(current_price, mas.get("ema_200")),
        }

    # =========================================================================
    # VOLUME METRICS
    # =========================================================================

    def calc_volume_metrics(self, df: pd.DataFrame) -> Dict[str, Optional[float]]:
        """
        Calculate volume-based metrics.

        Args:
            df: DataFrame with price and volume data

        Returns:
            Dict with volume metrics
        """
        volume = df["volume"]
        close = df["adjusted_close"]
        current_volume = volume.iloc[-1]
        current_close = close.iloc[-1]

        # Volume SMAs
        vol_sma_10 = volume.iloc[-10:].mean() if len(volume) >= 10 else None
        vol_sma_20 = volume.iloc[-20:].mean() if len(volume) >= 20 else None
        vol_sma_50 = volume.iloc[-50:].mean() if len(volume) >= 50 else None

        # Relative volume
        rel_vol_10 = (
            (current_volume / vol_sma_10) if vol_sma_10 and vol_sma_10 > 0 else None
        )
        rel_vol_20 = (
            (current_volume / vol_sma_20) if vol_sma_20 and vol_sma_20 > 0 else None
        )

        # Dollar volume
        dollar_volume = current_close * current_volume

        return {
            "volume_sma_10": int(vol_sma_10) if vol_sma_10 else None,
            "volume_sma_20": int(vol_sma_20) if vol_sma_20 else None,
            "volume_sma_50": int(vol_sma_50) if vol_sma_50 else None,
            "dollar_volume": int(dollar_volume),
            "relative_volume_10d": round(rel_vol_10, 4) if rel_vol_10 else None,
            "relative_volume_20d": round(rel_vol_20, 4) if rel_vol_20 else None,
        }

    # =========================================================================
    # MOMENTUM METRICS
    # =========================================================================

    @staticmethod
    def calc_pct_change(prices: pd.Series, periods: int) -> Optional[float]:
        """
        Calculate percentage change over N periods.

        Args:
            prices: Series of prices
            periods: Number of periods to look back

        Returns:
            Percentage change or None if insufficient data
        """
        if len(prices) <= periods:
            return None

        old_price = prices.iloc[-(periods + 1)]
        new_price = prices.iloc[-1]

        if old_price == 0:
            return None

        return ((new_price / old_price) - 1) * 100

    def calc_momentum_metrics(self, df: pd.DataFrame) -> Dict[str, Optional[float]]:
        """
        Calculate momentum/percent change metrics.

        Args:
            df: DataFrame with price data

        Returns:
            Dict with momentum metrics
        """
        prices = df["adjusted_close"]

        return {
            "pct_change_1d": self.calc_pct_change(prices, 1),
            "pct_change_3d": self.calc_pct_change(prices, 3),
            "pct_change_5d": self.calc_pct_change(prices, 5),
            "pct_change_10d": self.calc_pct_change(prices, 10),
            "pct_change_20d": self.calc_pct_change(prices, 20),
            "pct_change_50d": self.calc_pct_change(prices, 50),
            "pct_change_65d": self.calc_pct_change(prices, 65),
        }

    # =========================================================================
    # VOLATILITY METRICS
    # =========================================================================

    @staticmethod
    def calc_adr_percent(df: pd.DataFrame, period: int) -> Optional[float]:
        """
        Calculate Average Daily Range as a percentage.

        ADR% = Average of (High - Low) / Close over the period.
        This measures typical daily volatility as a percentage of price.

        Args:
            df: DataFrame with high, low, close columns
            period: Number of days to average

        Returns:
            ADR percentage or None if insufficient data
        """
        if len(df) < period:
            return None

        recent = df.iloc[-period:]
        daily_range_pct = (recent["high"] - recent["low"]) / recent["close"] * 100
        return daily_range_pct.mean()

    @staticmethod
    def calc_atr(df: pd.DataFrame, period: int) -> Optional[float]:
        """
        Calculate Average True Range.

        True Range = max(H-L, |H-PC|, |L-PC|) where PC = prior close.
        ATR is the exponential moving average of True Range.

        Args:
            df: DataFrame with OHLC data
            period: ATR period

        Returns:
            ATR value or None if insufficient data
        """
        if len(df) < period + 1:
            return None

        high = df["high"]
        low = df["low"]
        close = df["close"]

        # Calculate True Range
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()

        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # ATR is EMA of True Range
        atr = true_range.ewm(span=period, adjust=False).mean()

        return atr.iloc[-1]

    @staticmethod
    def calc_gap_percent(df: pd.DataFrame) -> Optional[float]:
        """
        Calculate today's gap percentage.

        Gap% = (Today's Open - Yesterday's Close) / Yesterday's Close * 100

        Args:
            df: DataFrame with open and close columns

        Returns:
            Gap percentage (positive = gap up, negative = gap down)
        """
        if len(df) < 2:
            return None

        today_open = df["open"].iloc[-1]
        yesterday_close = df["close"].iloc[-2]

        if yesterday_close == 0:
            return None

        return ((today_open / yesterday_close) - 1) * 100

    def calc_volatility_metrics(self, df: pd.DataFrame) -> Dict[str, Optional[float]]:
        """
        Calculate volatility metrics.

        Args:
            df: DataFrame with OHLC data

        Returns:
            Dict with volatility metrics
        """
        return {
            "adr_percent_5d": self.calc_adr_percent(df, 5),
            "adr_percent_20d": self.calc_adr_percent(df, 20),
            "atr_10": self.calc_atr(df, 10),
            "atr_20": self.calc_atr(df, 20),
            "gap_percent": self.calc_gap_percent(df),
        }

    # =========================================================================
    # RELATIVE STRENGTH
    # =========================================================================

    def calc_relative_strength(
        self, stock_df: pd.DataFrame, spy_df: pd.DataFrame
    ) -> Dict[str, Optional[float]]:
        """
        Calculate relative strength vs SPY.

        RS = Stock % Change - SPY % Change over the period.
        Positive RS means outperforming SPY.

        Args:
            stock_df: DataFrame with stock price data
            spy_df: DataFrame with SPY price data

        Returns:
            Dict with RS values for different periods
        """
        stock_prices = stock_df["adjusted_close"]

        # Align SPY data with stock dates
        spy_prices = spy_df.set_index("date")["adjusted_close"]

        results = {}

        periods = {
            "rs_1w": 5,
            "rs_1m": 21,
            "rs_3m": 63,
            "rs_6m": 126,
        }

        for key, days in periods.items():
            if len(stock_prices) <= days:
                results[key] = None
                continue

            # Stock return
            stock_old = stock_prices.iloc[-(days + 1)]
            stock_new = stock_prices.iloc[-1]
            stock_return = ((stock_new / stock_old) - 1) * 100

            # Get SPY return for same dates
            stock_old_date = stock_df["date"].iloc[-(days + 1)]
            stock_new_date = stock_df["date"].iloc[-1]

            try:
                # Find closest SPY dates
                spy_old = spy_prices.loc[:stock_old_date].iloc[-1]
                spy_new = spy_prices.loc[:stock_new_date].iloc[-1]
                spy_return = ((spy_new / spy_old) - 1) * 100

                results[key] = round(stock_return - spy_return, 4)
            except (KeyError, IndexError):
                results[key] = None

        return results

    # =========================================================================
    # BREAKOUT TRACKING
    # =========================================================================

    def calc_breakout_metrics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculate breakout-related metrics.

        Args:
            df: DataFrame with price data

        Returns:
            Dict with breakout metrics
        """
        current_high = df["high"].iloc[-1]
        current_close = df["adjusted_close"].iloc[-1]

        # 52-week high (using 252 trading days)
        if len(df) >= 252:
            high_52w = df["high"].iloc[-252:].max()
            high_52w_series = df["high"].iloc[-252:]
        else:
            high_52w = df["high"].max()
            high_52w_series = df["high"]

        # Is today a 52-week high?
        is_52w_high = current_high >= high_52w

        # 20-day high
        if len(df) >= 20:
            high_20d = df["high"].iloc[-20:].max()
            is_20d_high = current_high >= high_20d
        else:
            is_20d_high = None

        # Days since 52-week high
        if len(df) >= 2:
            # Find the index of the 52-week high
            high_idx = high_52w_series.idxmax()
            days_since = len(df) - 1 - high_idx
        else:
            days_since = None

        return {
            "is_52w_high": is_52w_high,
            "is_20d_high": is_20d_high,
            "days_since_52w_high": days_since,
        }

    # =========================================================================
    # MAIN CALCULATION METHODS
    # =========================================================================

    def calc_metrics_for_stock(
        self, stock_df: pd.DataFrame, spy_df: pd.DataFrame, calc_date: date
    ) -> Optional[Dict]:
        """
        Calculate all metrics for a single stock on a given date.

        Args:
            stock_df: DataFrame with stock price history
            spy_df: DataFrame with SPY price history
            calc_date: The date to calculate metrics for

        Returns:
            Dict with all metric values, or None if insufficient data
        """
        # Filter to data up to calc_date
        stock_df = stock_df[stock_df["date"] <= calc_date].copy()

        if len(stock_df) < 20:  # Need at least 20 days of data
            return None

        # Make sure we have data for the calc_date
        if stock_df["date"].iloc[-1] != calc_date:
            return None

        # Calculate all metric groups
        mas = self.calc_all_moving_averages(stock_df)
        distances = self.calc_distance_metrics(stock_df, mas)
        volume = self.calc_volume_metrics(stock_df)
        momentum = self.calc_momentum_metrics(stock_df)
        volatility = self.calc_volatility_metrics(stock_df)
        rs = self.calc_relative_strength(stock_df, spy_df)
        breakout = self.calc_breakout_metrics(stock_df)

        # Combine all metrics
        metrics = {
            "date": calc_date,
            **mas,
            **distances,
            **volume,
            **momentum,
            **volatility,
            **rs,
            **breakout,
        }

        return metrics

    def calculate_all_metrics(self, calc_date: date) -> Dict[str, int]:
        """
        Calculate metrics for all active stocks for a given date.

        Args:
            calc_date: Date to calculate metrics for

        Returns:
            Dict with statistics (total, successful, failed)
        """
        logger.info(f"Calculating metrics for {calc_date}...")

        start_time = time.time()

        # Load SPY data
        spy_df = self.get_spy_prices(calc_date, lookback_days=300)
        if spy_df.empty:
            logger.error("No SPY data available")
            return {"total": 0, "successful": 0, "failed": 0}

        # Load all stock prices
        all_stock_data = self.get_all_stock_prices_for_date(
            calc_date, lookback_days=300
        )

        stats = {"total": len(all_stock_data), "successful": 0, "failed": 0}
        metrics_to_insert = []

        for stock_id, stock_df in all_stock_data.items():
            try:
                metrics = self.calc_metrics_for_stock(stock_df, spy_df, calc_date)

                if metrics:
                    metrics["stock_id"] = stock_id
                    metrics_to_insert.append(metrics)
                    stats["successful"] += 1
                else:
                    stats["failed"] += 1

            except Exception as e:
                logger.debug(f"Error calculating metrics for stock_id {stock_id}: {e}")
                stats["failed"] += 1

        # Bulk insert metrics
        if metrics_to_insert:
            self._save_metrics_batch(metrics_to_insert)

        elapsed = time.time() - start_time
        logger.info(
            f"Calculated metrics for {stats['successful']}/{stats['total']} stocks in {elapsed:.1f}s"
        )

        return stats

    def calculate_rs_ranks(self, calc_date: date) -> int:
        """
        Calculate RS percentile ranks across all stocks.

        This is done as a separate step after raw RS values are calculated,
        because ranking requires comparing all stocks.

        Args:
            calc_date: Date to calculate ranks for

        Returns:
            Number of stocks updated
        """
        logger.info(f"Calculating RS ranks for {calc_date}...")

        # Get all RS values for the date
        result = DatabaseConnection.execute_query(
            """
            SELECT stock_id, rs_1m, rs_3m, rs_6m
            FROM daily_metrics
            WHERE date = %s AND rs_3m IS NOT NULL
            """,
            (calc_date,),
        )

        if not result:
            logger.warning("No RS data to rank")
            return 0

        df = pd.DataFrame(result)

        # Calculate percentile ranks (0-100)
        df["rs_rank_1m"] = df["rs_1m"].rank(pct=True) * 100
        df["rs_rank_3m"] = df["rs_3m"].rank(pct=True) * 100
        df["rs_rank_6m"] = df["rs_6m"].rank(pct=True) * 100

        # Composite rank (weighted average)
        weights = RS_CONFIG["composite_weights"]
        df["rs_rank_composite"] = (
            df["rs_rank_1m"].fillna(50) * weights["1m"]
            + df["rs_rank_3m"].fillna(50) * weights["3m"]
            + df["rs_rank_6m"].fillna(50) * weights["6m"]
        )

        # Round to integers, handling NaN values
        for col in ["rs_rank_1m", "rs_rank_3m", "rs_rank_6m", "rs_rank_composite"]:
            # Use pandas nullable integer type to handle NaN
            df[col] = df[col].round().astype("Int64")  # Capital I = nullable integer

        # Update the database
        with DatabaseConnection.get_cursor() as cursor:
            for _, row in df.iterrows():
                # Convert pandas NA to None for psycopg2
                cursor.execute(
                    """
                    UPDATE daily_metrics
                    SET rs_rank_1m = %s, rs_rank_3m = %s, rs_rank_6m = %s, rs_rank_composite = %s
                    WHERE stock_id = %s AND date = %s
                    """,
                    (
                        (
                            None
                            if pd.isna(row["rs_rank_1m"])
                            else int(row["rs_rank_1m"])
                        ),
                        (
                            None
                            if pd.isna(row["rs_rank_3m"])
                            else int(row["rs_rank_3m"])
                        ),
                        (
                            None
                            if pd.isna(row["rs_rank_6m"])
                            else int(row["rs_rank_6m"])
                        ),
                        (
                            None
                            if pd.isna(row["rs_rank_composite"])
                            else int(row["rs_rank_composite"])
                        ),
                        int(row["stock_id"]),
                        calc_date,
                    ),
                )

        logger.info(f"Updated RS ranks for {len(df)} stocks")
        return len(df)

    @staticmethod
    def _convert_numpy_types(val):
        """
        Convert numpy types to native Python types for database insertion.

        psycopg2 cannot handle numpy.bool_, numpy.int64, etc. directly.
        This converts them to their Python equivalents.

        Args:
            val: Value to convert

        Returns:
            Python native type
        """
        if val is None:
            return None
        elif isinstance(val, (np.bool_,)):
            return bool(val)
        elif isinstance(val, (np.integer,)):
            return int(val)
        elif isinstance(val, (np.floating,)):
            # Handle NaN values
            if np.isnan(val):
                return None
            return float(val)
        elif isinstance(val, np.ndarray):
            return val.tolist()
        else:
            return val

    def _save_metrics_batch(self, metrics_list: List[Dict]) -> int:
        """
        Bulk save metrics to the database.

        Args:
            metrics_list: List of metric dictionaries

        Returns:
            Number of rows inserted
        """
        if not metrics_list:
            return 0

        # Define columns in order
        columns = [
            "stock_id",
            "date",
            # Moving Averages
            "sma_10",
            "sma_20",
            "sma_50",
            "sma_150",
            "sma_200",
            "ema_10",
            "ema_20",
            "ema_21",
            "ema_50",
            "ema_150",
            "ema_200",
            # Distance metrics
            "pct_from_52w_high",
            "pct_from_52w_low",
            "pct_from_10sma",
            "pct_from_20sma",
            "pct_from_50sma",
            "pct_from_150sma",
            "pct_from_200sma",
            "pct_from_10ema",
            "pct_from_20ema",
            "pct_from_21ema",
            "pct_from_50ema",
            "pct_from_150ema",
            "pct_from_200ema",
            # Volume
            "volume_sma_10",
            "volume_sma_20",
            "volume_sma_50",
            "dollar_volume",
            "relative_volume_10d",
            "relative_volume_20d",
            # Momentum
            "pct_change_1d",
            "pct_change_3d",
            "pct_change_5d",
            "pct_change_10d",
            "pct_change_20d",
            "pct_change_50d",
            "pct_change_65d",
            # Volatility
            "adr_percent_5d",
            "adr_percent_20d",
            "atr_10",
            "atr_20",
            "gap_percent",
            # Relative Strength
            "rs_1w",
            "rs_1m",
            "rs_3m",
            "rs_6m",
            # Breakout
            "is_52w_high",
            "is_20d_high",
            "days_since_52w_high",
        ]

        # Convert metrics dicts to tuples, handling numpy types
        data = []
        for m in metrics_list:
            row = tuple(self._convert_numpy_types(m.get(col)) for col in columns)
            data.append(row)

        # Build upsert query
        conflict_updates = ", ".join(
            f"{col} = EXCLUDED.{col}"
            for col in columns
            if col not in ("stock_id", "date")
        )

        rows = DatabaseConnection.execute_values_insert(
            table="daily_metrics",
            columns=columns,
            data=data,
            on_conflict=f"(stock_id, date) DO UPDATE SET {conflict_updates}",
        )

        return len(data)

    def backfill_metrics(self, start_date: date, end_date: date) -> Dict[str, int]:
        """
        Backfill metrics for a date range.

        Args:
            start_date: First date to calculate
            end_date: Last date to calculate

        Returns:
            Dict with overall statistics
        """
        logger.info("=" * 60)
        logger.info(f"Backfilling metrics from {start_date} to {end_date}")
        logger.info("=" * 60)

        start_time = time.time()

        # Get all trading days in range
        trading_days = DatabaseConnection.execute_query(
            """
            SELECT DISTINCT date FROM daily_prices
            WHERE date BETWEEN %s AND %s
            ORDER BY date
            """,
            (start_date, end_date),
        )

        dates = [row["date"] for row in trading_days]
        logger.info(f"Processing {len(dates)} trading days...")

        total_stats = {
            "total_days": len(dates),
            "total_stocks": 0,
            "successful": 0,
            "failed": 0,
        }

        for i, calc_date in enumerate(dates):
            # Calculate metrics
            stats = self.calculate_all_metrics(calc_date)

            # Calculate RS ranks (needs all metrics calculated first)
            self.calculate_rs_ranks(calc_date)

            total_stats["total_stocks"] += stats["total"]
            total_stats["successful"] += stats["successful"]
            total_stats["failed"] += stats["failed"]

            # Progress update every 10 days
            if (i + 1) % 10 == 0:
                pct = (i + 1) / len(dates) * 100
                logger.info(f"Progress: {i + 1}/{len(dates)} days ({pct:.1f}%)")

        elapsed = time.time() - start_time

        logger.info("=" * 60)
        logger.info(f"Backfill complete in {elapsed:.1f} seconds")
        logger.info(f"  Days processed: {total_stats['total_days']}")
        logger.info(f"  Successful calculations: {total_stats['successful']}")
        logger.info(f"  Failed calculations: {total_stats['failed']}")
        logger.info("=" * 60)

        return total_stats


# =============================================================================
# MODULE SELF-TEST
# =============================================================================

if __name__ == "__main__":
    """
    Test metrics calculation functionality.

    Usage:
        python indicators/calculator.py
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    print("=" * 60)
    print("QTS Metrics Calculator Test")
    print("=" * 60)

    calc = MetricsCalculator()

    # Test 1: Get most recent date with price data
    print("\n[TEST 1] Finding most recent trading day...")
    result = DatabaseConnection.execute_one(
        "SELECT MAX(date) as last_date FROM daily_prices"
    )
    last_date = result["last_date"]
    print(f"  Most recent date: {last_date}")

    # Test 2: Calculate metrics for one stock
    print("\n[TEST 2] Testing single stock calculation (AAPL)...")
    aapl_id = DatabaseConnection.execute_one(
        "SELECT id FROM stocks WHERE symbol = 'AAPL'"
    )

    if aapl_id:
        stock_df = calc.get_stock_prices(aapl_id["id"], last_date)
        spy_df = calc.get_spy_prices(last_date)

        if stock_df is not None and not spy_df.empty:
            metrics = calc.calc_metrics_for_stock(stock_df, spy_df, last_date)
            if metrics:
                print(f"  ✓ Calculated {len(metrics)} metrics for AAPL")
                print(f"    SMA 50: ${metrics['sma_50']:.2f}")
                print(f"    RS 3m: {metrics['rs_3m']:.2f}%")
                print(f"    % from 52w high: {metrics['pct_from_52w_high']:.2f}%")
            else:
                print("  ✗ Failed to calculate metrics")
        else:
            print("  ✗ Failed to load price data")
    else:
        print("  ✗ AAPL not found in database")

    # Test 3: Check current metrics in database
    print("\n[TEST 3] Current metrics in database...")
    count = DatabaseConnection.get_row_count("daily_metrics")
    print(f"  daily_metrics rows: {count:,}")

    print("\n" + "=" * 60)
    print("To backfill all metrics, run:")
    print("  python scripts/backfill_metrics.py")
    print("=" * 60)
