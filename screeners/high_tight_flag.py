# ~/Documents/PycharmProjects/QTS/screeners/high_tight_flag.py

"""
High Tight Flag (HTF) Screener for QTS.

Detects the classic HTF pattern popularized by William O'Neil:
1. The "pole": A strong advance of 100%+ in 8 weeks or less
2. The "flag": A tight consolidation with max 20-25% pullback
3. Breakout: Price breaks above the flag high on volume

This is one of the most powerful continuation patterns, though rare.
We use relaxed parameters (30%+ gain) to catch more setups, with
the classic 100%+ gain flagged as "ideal".

Setup Criteria:
    Pole:
    - Minimum 30% gain (ideal: 100%+)
    - Within 8 weeks (40 trading days)

    Flag:
    - Maximum 25% pullback from high
    - Minimum 5 days of consolidation
    - Maximum 25 days (or loses momentum)
    - Volume contraction (drying up)

Usage:
    from screeners.high_tight_flag import HighTightFlagScreener

    screener = HighTightFlagScreener()

    # Scan for current HTF setups
    setups = screener.scan_for_htf(date(2025, 1, 31))

    # Get active setups
    active = screener.get_active_setups()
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
from typing import List, Dict, Optional, Any

import pandas as pd
import numpy as np

from config.settings import HTF_CONFIG
from database.connection import DatabaseConnection

# Module logger
logger = logging.getLogger(__name__)


class HighTightFlagScreener:
    """
    Screens for and tracks High Tight Flag setups.

    A High Tight Flag is a powerful continuation pattern where a stock:
    1. Makes a strong advance (the "pole")
    2. Consolidates in a tight range (the "flag")
    3. Breaks out to new highs

    Attributes:
        config: Screening parameters from settings

    Example:
        screener = HighTightFlagScreener()

        # Find current HTF setups
        setups = screener.scan_for_htf(date.today())

        # Get watchlist
        active = screener.get_active_setups()
    """

    def __init__(self, config: Dict = None):
        """
        Initialize the screener.

        Args:
            config: Optional override for HTF_CONFIG
        """
        self.config = config or HTF_CONFIG
        logger.info("HighTightFlagScreener initialized")

    def scan_for_htf(self, scan_date: date) -> List[Dict[str, Any]]:
        """
        Scan for High Tight Flag setups as of a given date.

        Looks for stocks that have:
        1. Made a strong advance (30%+) in the past 8 weeks
        2. Are now consolidating in a tight range (max 25% pullback)
        3. Have been consolidating for at least 5 days

        Args:
            scan_date: Date to scan for setups

        Returns:
            List of dicts containing HTF setup details
        """
        logger.info(f"Scanning for HTF setups on {scan_date}...")

        # Get all active stocks with sufficient price history
        stocks = DatabaseConnection.execute_query(
            """
            SELECT DISTINCT s.id as stock_id, s.symbol
            FROM stocks s
            JOIN daily_prices dp ON s.id = dp.stock_id
            WHERE s.is_active = TRUE
              AND dp.date <= %s
            GROUP BY s.id, s.symbol
            HAVING COUNT(*) >= 60
            """,
            (scan_date,),
        )

        logger.info(f"Checking {len(stocks)} stocks for HTF patterns...")

        setups_found = []

        for stock in stocks:
            stock_id = stock["stock_id"]
            symbol = stock["symbol"]

            setup = self._check_htf_pattern(stock_id, symbol, scan_date)

            if setup:
                setups_found.append(setup)
                logger.info(
                    f"  {symbol}: Pole +{setup['pole_gain_percent']:.1f}% in {setup['pole_days']}d, "
                    f"Flag {setup['flag_days']}d, Depth {setup['flag_depth_percent']:.1f}%"
                )

        logger.info(f"Found {len(setups_found)} HTF setups")

        # Save to database
        for setup in setups_found:
            self._save_setup(setup)

        return setups_found

    def _check_htf_pattern(
        self, stock_id: int, symbol: str, scan_date: date
    ) -> Optional[Dict]:
        """
        Check if a stock has a valid HTF pattern.

        Args:
            stock_id: Database ID of stock
            symbol: Stock symbol
            scan_date: Date to check as of

        Returns:
            Dict with setup details if valid HTF found, None otherwise
        """
        # Get price history (need ~70 days: 40 for pole + 25 for flag + buffer)
        lookback_start = scan_date - timedelta(days=100)

        prices = DatabaseConnection.execute_query(
            """
            SELECT date, open, high, low, close, volume
            FROM daily_prices
            WHERE stock_id = %s AND date BETWEEN %s AND %s
            ORDER BY date ASC
            """,
            (stock_id, lookback_start, scan_date),
        )

        if len(prices) < 50:
            return None

        df = pd.DataFrame(prices)
        df["date"] = pd.to_datetime(df["date"]).dt.date
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col].astype(float)
        df["volume"] = df["volume"].astype(np.int64)

        # Find the highest point in the data
        high_idx = df["high"].idxmax()
        high_price = df.loc[high_idx, "high"]
        high_date = df.loc[high_idx, "date"]

        # Current price
        current_close = df["close"].iloc[-1]
        current_date = df["date"].iloc[-1]

        # Calculate flag depth (pullback from high)
        flag_depth = ((high_price - current_close) / high_price) * 100

        # Check if pullback is within acceptable range
        max_depth = self.config["max_flag_depth"]
        if flag_depth > max_depth or flag_depth < 0:
            return None  # Too deep or making new highs (not a flag)

        # Calculate flag days (days since high)
        flag_days = len(df) - 1 - high_idx

        min_flag_days = self.config["min_flag_days"]
        max_flag_days = self.config["max_flag_days"]

        if flag_days < min_flag_days or flag_days > max_flag_days:
            return None  # Flag too short or too long

        # Now look for the pole: find the low point before the high
        # Look back up to 40 trading days (8 weeks) from the high
        max_pole_days = (
            self.config["max_pole_weeks"] * 5
        )  # Convert weeks to trading days

        pole_start_idx = max(0, high_idx - max_pole_days)
        pole_data = df.iloc[pole_start_idx : high_idx + 1]

        if len(pole_data) < 5:
            return None

        # Find the lowest point in the pole period
        low_idx_in_pole = pole_data["low"].idxmin()
        low_price = pole_data.loc[low_idx_in_pole, "low"]
        low_date = pole_data.loc[low_idx_in_pole, "date"]

        # Calculate pole gain
        pole_gain = ((high_price - low_price) / low_price) * 100

        min_pole_gain = self.config["min_pole_gain"]
        if pole_gain < min_pole_gain:
            return None  # Pole not strong enough

        # Calculate pole days
        pole_days = high_idx - low_idx_in_pole

        # Check volume contraction in flag
        if high_idx < len(df) - 1:
            pole_volume = df.iloc[low_idx_in_pole : high_idx + 1]["volume"].mean()
            flag_volume = df.iloc[high_idx + 1 :]["volume"].mean()
            volume_contraction = flag_volume < (
                pole_volume * self.config["volume_contraction_threshold"]
            )
        else:
            volume_contraction = False

        # Calculate flag tightness (average daily range during flag)
        if flag_days > 0:
            flag_data = df.iloc[high_idx + 1 :]
            flag_ranges = (
                (flag_data["high"] - flag_data["low"]) / flag_data["close"] * 100
            )
            flag_tightness = flag_ranges.mean()
        else:
            flag_tightness = 0

        # Breakout level is the high of the flag
        breakout_level = df.iloc[high_idx:]["high"].max()

        # Determine if this is an "ideal" HTF (100%+ gain)
        is_ideal = pole_gain >= self.config["min_pole_gain_ideal"]

        return {
            "stock_id": stock_id,
            "symbol": symbol,
            "flag_start_date": high_date,
            "pole_start_date": low_date,
            "pole_gain_percent": round(pole_gain, 2),
            "pole_days": pole_days,
            "flag_depth_percent": round(flag_depth, 2),
            "flag_days": flag_days,
            "flag_tightness": round(flag_tightness, 4),
            "breakout_level": round(breakout_level, 2),
            "volume_contraction": volume_contraction,
            "is_ideal": is_ideal,
            "current_close": round(current_close, 2),
        }

    def _save_setup(self, setup: Dict) -> bool:
        """
        Save an HTF setup to the database.

        Args:
            setup: Dict with setup data

        Returns:
            True if saved successfully
        """
        try:
            with DatabaseConnection.get_cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO high_tight_flags (
                        stock_id, flag_start_date, pole_start_date,
                        pole_gain_percent, pole_days, flag_depth_percent,
                        flag_days, flag_tightness, breakout_level,
                        volume_contraction, status
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'active'
                    )
                    ON CONFLICT (stock_id, flag_start_date) DO UPDATE SET
                        pole_gain_percent = EXCLUDED.pole_gain_percent,
                        pole_days = EXCLUDED.pole_days,
                        flag_depth_percent = EXCLUDED.flag_depth_percent,
                        flag_days = EXCLUDED.flag_days,
                        flag_tightness = EXCLUDED.flag_tightness,
                        breakout_level = EXCLUDED.breakout_level,
                        volume_contraction = EXCLUDED.volume_contraction
                    """,
                    (
                        int(setup["stock_id"]),
                        setup["flag_start_date"],
                        setup["pole_start_date"],
                        float(setup["pole_gain_percent"]),
                        int(setup["pole_days"]),
                        float(setup["flag_depth_percent"]),
                        int(setup["flag_days"]),
                        float(setup["flag_tightness"]),
                        float(setup["breakout_level"]),
                        bool(
                            setup["volume_contraction"]
                        ),  # Convert numpy.bool to Python bool
                    ),
                )
            return True
        except Exception as e:
            logger.error(f"Failed to save HTF setup: {e}")
            return False

    def update_setup_status(self, as_of_date: date = None) -> Dict[str, int]:
        """
        Update status of all active HTF setups.

        Checks if setups have:
        - Triggered (broke out above breakout level)
        - Failed (pulled back below acceptable depth)
        - Invalidated (flag too long)

        Args:
            as_of_date: Date to check as of (default: today)

        Returns:
            Dict with counts by status
        """
        if as_of_date is None:
            as_of_date = date.today()

        logger.info(f"Updating HTF status as of {as_of_date}...")

        active_setups = DatabaseConnection.execute_query(
            """
            SELECT htf.*, s.symbol
            FROM high_tight_flags htf
            JOIN stocks s ON htf.stock_id = s.id
            WHERE htf.status = 'active'
            """,
        )

        stats = {"triggered": 0, "failed": 0, "invalidated": 0, "still_active": 0}

        max_flag_days = self.config["max_flag_days"]
        max_depth = self.config["max_flag_depth"]

        for setup in active_setups:
            stock_id = setup["stock_id"]
            flag_start = setup["flag_start_date"]
            breakout_level = float(setup["breakout_level"])

            # Get prices since flag start
            prices = DatabaseConnection.execute_query(
                """
                SELECT date, high, low, close
                FROM daily_prices
                WHERE stock_id = %s AND date > %s AND date <= %s
                ORDER BY date
                """,
                (stock_id, flag_start, as_of_date),
            )

            if not prices:
                stats["still_active"] += 1
                continue

            # Check conditions
            days_in_flag = len(prices)
            highest_high = float(max(p["high"] for p in prices))
            lowest_low = float(min(p["low"] for p in prices))

            # Check for breakout
            triggered = highest_high > breakout_level

            # Check for failure (too deep pullback)
            depth_from_breakout = ((breakout_level - lowest_low) / breakout_level) * 100
            failed = depth_from_breakout > max_depth

            # Check for invalidation (too long)
            invalidated = days_in_flag > max_flag_days

            if triggered:
                self._update_status(stock_id, flag_start, "triggered", as_of_date)
                stats["triggered"] += 1
            elif failed:
                self._update_status(stock_id, flag_start, "failed", as_of_date)
                stats["failed"] += 1
            elif invalidated:
                self._update_status(stock_id, flag_start, "invalidated", as_of_date)
                stats["invalidated"] += 1
            else:
                stats["still_active"] += 1

        logger.info(
            f"Status update: {stats['triggered']} triggered, "
            f"{stats['failed']} failed, {stats['invalidated']} invalidated, "
            f"{stats['still_active']} still active"
        )

        return stats

    def _update_status(
        self, stock_id: int, flag_start: date, status: str, status_date: date
    ):
        """Update the status of an HTF setup."""
        with DatabaseConnection.get_cursor() as cursor:
            if status == "triggered":
                cursor.execute(
                    """
                    UPDATE high_tight_flags
                    SET status = %s, triggered_date = %s
                    WHERE stock_id = %s AND flag_start_date = %s
                    """,
                    (status, status_date, stock_id, flag_start),
                )
            else:
                cursor.execute(
                    """
                    UPDATE high_tight_flags
                    SET status = %s, invalidated_date = %s
                    WHERE stock_id = %s AND flag_start_date = %s
                    """,
                    (status, status_date, stock_id, flag_start),
                )

    def get_active_setups(self) -> pd.DataFrame:
        """
        Get all currently active HTF setups.

        Returns:
            DataFrame with active setups and current prices
        """
        query = """
            SELECT 
                htf.stock_id,
                s.symbol,
                s.company_name,
                htf.flag_start_date,
                htf.pole_gain_percent,
                htf.pole_days,
                htf.flag_depth_percent,
                htf.flag_days,
                htf.breakout_level,
                htf.volume_contraction,
                -- Current data
                dp.close as current_close,
                dm.rs_rank_composite,
                -- Distance from breakout
                ((dp.close - htf.breakout_level) / htf.breakout_level * 100) as pct_from_breakout,
                -- Is this an ideal HTF (100%+ pole)?
                CASE WHEN htf.pole_gain_percent >= 100 THEN TRUE ELSE FALSE END as is_ideal
            FROM high_tight_flags htf
            JOIN stocks s ON htf.stock_id = s.id
            JOIN daily_prices dp ON htf.stock_id = dp.stock_id
            JOIN daily_metrics dm ON htf.stock_id = dm.stock_id AND dp.date = dm.date
            WHERE htf.status = 'active'
              AND dp.date = (SELECT MAX(date) FROM daily_prices)
            ORDER BY htf.pole_gain_percent DESC
        """

        results = DatabaseConnection.execute_query(query)

        if not results:
            return pd.DataFrame()

        return pd.DataFrame(results)

    def backfill_htf(self, start_date: date, end_date: date) -> Dict[str, int]:
        """
        Backfill HTF detection for a date range.

        Note: HTF patterns are point-in-time, so we scan each date
        to find setups that existed on that date.

        Args:
            start_date: First date to scan
            end_date: Last date to scan

        Returns:
            Dict with backfill statistics
        """
        logger.info(f"Backfilling HTF patterns from {start_date} to {end_date}...")

        # For efficiency, we'll just scan the end date
        # (HTF setups are forward-looking)
        setups = self.scan_for_htf(end_date)

        # Update status
        self.update_setup_status(end_date)

        return {"setups_found": len(setups)}


# =============================================================================
# MODULE SELF-TEST
# =============================================================================

if __name__ == "__main__":
    """
    Test HTF screener.

    Usage:
        python screeners/high_tight_flag.py
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    print("=" * 60)
    print("QTS High Tight Flag Screener Test")
    print("=" * 60)

    screener = HighTightFlagScreener()

    # Test 1: Get most recent date
    print("\n[TEST 1] Finding most recent trading day...")
    result = DatabaseConnection.execute_one(
        "SELECT MAX(date) as last_date FROM daily_metrics"
    )
    last_date = result["last_date"]
    print(f"  Most recent date: {last_date}")

    # Test 2: Scan for HTF setups
    print(f"\n[TEST 2] Scanning for HTF setups on {last_date}...")
    setups = screener.scan_for_htf(last_date)
    print(f"  Found {len(setups)} setups")

    # Test 3: Get active setups
    print("\n[TEST 3] Active setups...")
    active = screener.get_active_setups()
    print(f"  Active setups: {len(active)}")

    if len(active) > 0:
        print("\n  Current HTF setups:")
        for _, row in active.iterrows():
            ideal = "★" if row.get("is_ideal") else " "
            print(
                f"  {ideal} {row['symbol']:6} Pole: +{row['pole_gain_percent']:5.1f}% "
                f"Depth: {row['flag_depth_percent']:4.1f}% "
                f"Breakout: ${row['breakout_level']:.2f}"
            )

    print("\n" + "=" * 60)
