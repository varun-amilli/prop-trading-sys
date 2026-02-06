# ~/Documents/PycharmProjects/QTS/screeners/episodic_pivot.py

"""
Episodic Pivot Screener for QTS.

Detects Qullamaggie-style episodic pivots: stocks that gap up significantly
on high volume (typically earnings or news) indicating institutional accumulation.

Setup Criteria:
    1. Gap up >= 8% from prior close
    2. Volume >= 2x 20-day average
    3. Dollar volume >= $20M on gap day
    4. RS rank >= 70 (top 30%)
    5. Within 30% of 52-week high
    6. Closed in upper 60% of day's range (held gains)

After Detection:
    - Track consolidation near highs
    - Breakout trigger = high of gap day
    - Invalidation = 20%+ pullback from pivot high

Usage:
    from screeners.episodic_pivot import EpisodicPivotScreener

    screener = EpisodicPivotScreener()

    # Scan for new pivots on a specific date
    pivots = screener.scan_for_pivots(date(2025, 1, 31))

    # Get active setups (consolidating, not yet triggered/invalidated)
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

from config.settings import EPISODIC_PIVOT_CONFIG
from database.connection import DatabaseConnection

# Module logger
logger = logging.getLogger(__name__)


class EpisodicPivotScreener:
    """
    Screens for and tracks episodic pivot setups.

    An episodic pivot occurs when a stock gaps up significantly on
    high volume, typically due to earnings or news. This signals
    institutional accumulation and often precedes further gains.

    Attributes:
        config: Screening parameters from settings

    Example:
        screener = EpisodicPivotScreener()

        # Find new pivots
        new_pivots = screener.scan_for_pivots(date.today())

        # Check which old pivots are still valid
        screener.update_pivot_status()

        # Get watchlist of active setups
        active = screener.get_active_setups()
    """

    def __init__(self, config: Dict = None):
        """
        Initialize the screener.

        Args:
            config: Optional override for EPISODIC_PIVOT_CONFIG
        """
        self.config = config or EPISODIC_PIVOT_CONFIG
        logger.info(f"EpisodicPivotScreener initialized")

    def scan_for_pivots(self, scan_date: date) -> List[Dict[str, Any]]:
        """
        Scan for new episodic pivots on a given date.

        Looks for stocks that gapped up significantly on high volume
        and meet all qualifying criteria.

        Args:
            scan_date: Date to scan for pivots

        Returns:
            List of dicts containing pivot details for stocks that qualify
        """
        logger.info(f"Scanning for episodic pivots on {scan_date}...")

        # Query for gap-ups with volume surge
        # We need today's data plus yesterday's close
        query = """
            WITH today_data AS (
                SELECT 
                    dp.stock_id,
                    s.symbol,
                    s.company_name,
                    dp.date,
                    dp.open,
                    dp.high,
                    dp.low,
                    dp.close,
                    dp.volume,
                    dm.volume_sma_20,
                    dm.dollar_volume,
                    dm.rs_rank_composite,
                    dm.pct_from_52w_high
                FROM daily_prices dp
                JOIN stocks s ON dp.stock_id = s.id
                JOIN daily_metrics dm ON dp.stock_id = dm.stock_id AND dp.date = dm.date
                WHERE dp.date = %s
                  AND s.is_active = TRUE
            ),
            yesterday_data AS (
                SELECT 
                    stock_id,
                    close as prior_close
                FROM daily_prices
                WHERE date = (
                    SELECT MAX(date) FROM daily_prices WHERE date < %s
                )
            )
            SELECT 
                t.*,
                y.prior_close,
                -- Calculate gap percent
                ((t.open - y.prior_close) / y.prior_close * 100) as gap_percent,
                -- Calculate volume ratio
                (t.volume::float / NULLIF(t.volume_sma_20, 0)) as volume_ratio,
                -- Calculate where price closed in day's range (0 = low, 1 = high)
                CASE 
                    WHEN t.high = t.low THEN 0.5
                    ELSE (t.close - t.low) / (t.high - t.low)
                END as close_in_range,
                -- Calculate close vs open performance
                ((t.close - t.open) / t.open * 100) as close_vs_open
            FROM today_data t
            JOIN yesterday_data y ON t.stock_id = y.stock_id
            WHERE t.volume_sma_20 IS NOT NULL
              AND y.prior_close > 0
        """

        results = DatabaseConnection.execute_query(query, (scan_date, scan_date))

        if not results:
            logger.info("No data found for scan date")
            return []

        df = pd.DataFrame(results)

        # Apply filters
        min_gap = self.config["min_gap_percent"]
        min_vol_ratio = self.config["min_volume_ratio"]
        min_dollar_vol = self.config["min_dollar_volume"]
        min_rs = self.config["min_rs_rank"]
        max_from_high = self.config["max_pct_from_high"]
        min_close_range = self.config["min_close_in_range"]

        # Filter for qualifying pivots
        pivots = df[
            (df["gap_percent"] >= min_gap)
            & (df["volume_ratio"] >= min_vol_ratio)
            & (df["dollar_volume"] >= min_dollar_vol)
            & (df["rs_rank_composite"] >= min_rs)
            & (df["pct_from_52w_high"] >= -max_from_high)  # Within X% of high
            & (df["close_in_range"] >= min_close_range)
        ].copy()

        logger.info(f"Found {len(pivots)} qualifying pivots")

        # Save to database
        saved_pivots = []
        for _, row in pivots.iterrows():
            pivot_data = {
                "stock_id": int(row["stock_id"]),
                "symbol": row["symbol"],
                "company_name": row["company_name"],
                "date": scan_date,
                "gap_percent": float(row["gap_percent"]),
                "volume_ratio": float(row["volume_ratio"]),
                "dollar_volume": int(row["dollar_volume"]),
                "close_vs_open": float(row["close_vs_open"]),
                "close_in_range": float(row["close_in_range"]),
                "rs_rank_at_gap": (
                    int(row["rs_rank_composite"])
                    if pd.notna(row["rs_rank_composite"])
                    else None
                ),
                "pct_from_52w_high": float(row["pct_from_52w_high"]),
                "pivot_high": float(row["high"]),  # Breakout level
            }

            # Insert into database
            self._save_pivot(pivot_data)
            saved_pivots.append(pivot_data)

            logger.info(
                f"  {row['symbol']}: Gap {row['gap_percent']:.1f}%, "
                f"Vol {row['volume_ratio']:.1f}x, RS {row['rs_rank_composite']}"
            )

        return saved_pivots

    def _save_pivot(self, pivot: Dict) -> bool:
        """
        Save a pivot to the episodic_pivots table.

        Args:
            pivot: Dict with pivot data

        Returns:
            True if saved successfully
        """
        try:
            with DatabaseConnection.get_cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO episodic_pivots (
                        stock_id, date, gap_percent, gap_type, volume_ratio,
                        dollar_volume, close_vs_open, close_in_range,
                        rs_rank_at_gap, pct_from_52w_high, pivot_high, is_valid
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE
                    )
                    ON CONFLICT (stock_id, date) DO UPDATE SET
                        gap_percent = EXCLUDED.gap_percent,
                        volume_ratio = EXCLUDED.volume_ratio,
                        dollar_volume = EXCLUDED.dollar_volume,
                        close_vs_open = EXCLUDED.close_vs_open,
                        close_in_range = EXCLUDED.close_in_range,
                        rs_rank_at_gap = EXCLUDED.rs_rank_at_gap,
                        pct_from_52w_high = EXCLUDED.pct_from_52w_high,
                        pivot_high = EXCLUDED.pivot_high
                    """,
                    (
                        pivot["stock_id"],
                        pivot["date"],
                        pivot["gap_percent"],
                        "unknown",  # Would need earnings calendar to classify
                        pivot["volume_ratio"],
                        pivot["dollar_volume"],
                        pivot["close_vs_open"],
                        pivot["close_in_range"],
                        pivot["rs_rank_at_gap"],
                        pivot["pct_from_52w_high"],
                        pivot["pivot_high"],
                    ),
                )
            return True
        except Exception as e:
            logger.error(f"Failed to save pivot: {e}")
            return False

    def update_pivot_status(self, as_of_date: date = None) -> Dict[str, int]:
        """
        Update status of all active pivots.

        Checks each active pivot to see if it has:
        - Triggered (price broke above pivot high)
        - Invalidated (pulled back too much or too many days elapsed)
        - Still valid (consolidating near highs)

        Args:
            as_of_date: Date to check status as of (default: today)

        Returns:
            Dict with counts of triggered, invalidated, still_valid
        """
        if as_of_date is None:
            as_of_date = date.today()

        logger.info(f"Updating pivot status as of {as_of_date}...")

        # Get all active pivots
        active_pivots = DatabaseConnection.execute_query(
            """
            SELECT ep.*, s.symbol
            FROM episodic_pivots ep
            JOIN stocks s ON ep.stock_id = s.id
            WHERE ep.is_valid = TRUE
              AND ep.date < %s
            """,
            (as_of_date,),
        )

        stats = {"triggered": 0, "invalidated": 0, "still_valid": 0}

        max_days = self.config["max_consolidation_days"]
        max_pullback = self.config["max_pullback_percent"]

        for pivot in active_pivots:
            stock_id = pivot["stock_id"]
            pivot_date = pivot["date"]
            pivot_high = float(pivot["pivot_high"])

            # Get price data since the pivot
            prices = DatabaseConnection.execute_query(
                """
                SELECT date, high, low, close
                FROM daily_prices
                WHERE stock_id = %s AND date > %s AND date <= %s
                ORDER BY date
                """,
                (stock_id, pivot_date, as_of_date),
            )

            if not prices:
                stats["still_valid"] += 1
                continue

            # Check conditions - convert Decimal to float
            days_since = len(prices)
            highest_since = float(max(p["high"] for p in prices))
            lowest_since = float(min(p["low"] for p in prices))
            current_close = float(prices[-1]["close"])

            # Pullback from pivot high
            pullback_pct = ((pivot_high - lowest_since) / pivot_high) * 100

            # Check if triggered (broke above pivot high)
            triggered = highest_since > pivot_high

            # Check if invalidated
            invalidated = pullback_pct > max_pullback or days_since > max_days

            if triggered and not invalidated:
                # Successful breakout
                self._update_pivot_triggered(stock_id, pivot_date, as_of_date)
                stats["triggered"] += 1
                logger.debug(f"  {pivot['symbol']}: TRIGGERED")

            elif invalidated:
                # Setup failed
                reason = "pullback" if pullback_pct > max_pullback else "time"
                self._update_pivot_invalidated(stock_id, pivot_date, as_of_date)
                stats["invalidated"] += 1
                logger.debug(f"  {pivot['symbol']}: INVALIDATED ({reason})")

            else:
                # Still consolidating
                stats["still_valid"] += 1

        logger.info(
            f"Status update: {stats['triggered']} triggered, "
            f"{stats['invalidated']} invalidated, {stats['still_valid']} still valid"
        )

        return stats

    def _update_pivot_triggered(
        self, stock_id: int, pivot_date: date, trigger_date: date
    ):
        """Mark a pivot as triggered."""
        with DatabaseConnection.get_cursor() as cursor:
            cursor.execute(
                """
                UPDATE episodic_pivots
                SET is_valid = FALSE, invalidated_date = %s
                WHERE stock_id = %s AND date = %s
                """,
                (trigger_date, stock_id, pivot_date),
            )

    def _update_pivot_invalidated(
        self, stock_id: int, pivot_date: date, invalid_date: date
    ):
        """Mark a pivot as invalidated."""
        with DatabaseConnection.get_cursor() as cursor:
            cursor.execute(
                """
                UPDATE episodic_pivots
                SET is_valid = FALSE, invalidated_date = %s
                WHERE stock_id = %s AND date = %s
                """,
                (invalid_date, stock_id, pivot_date),
            )

    def get_active_setups(self) -> pd.DataFrame:
        """
        Get all currently active episodic pivot setups.

        Returns setups that are still valid (not triggered or invalidated).

        Returns:
            DataFrame with active pivot setups and current metrics
        """
        query = """
            SELECT 
                ep.stock_id,
                s.symbol,
                s.company_name,
                ep.date as pivot_date,
                ep.gap_percent,
                ep.volume_ratio,
                ep.pivot_high,
                ep.rs_rank_at_gap,
                -- Current price from daily_prices
                dp.close as current_close,
                -- Current metrics from daily_metrics
                dm.rs_rank_composite as current_rs,
                dm.pct_from_21ema,
                -- Days since pivot
                (CURRENT_DATE - ep.date) as days_since_pivot,
                -- Distance from breakout level
                ((dp.close - ep.pivot_high) / ep.pivot_high * 100) as pct_from_pivot
            FROM episodic_pivots ep
            JOIN stocks s ON ep.stock_id = s.id
            JOIN daily_prices dp ON ep.stock_id = dp.stock_id
            JOIN daily_metrics dm ON ep.stock_id = dm.stock_id AND dp.date = dm.date
            WHERE ep.is_valid = TRUE
              AND dp.date = (SELECT MAX(date) FROM daily_prices)
            ORDER BY ep.gap_percent DESC
        """

        results = DatabaseConnection.execute_query(query)

        if not results:
            return pd.DataFrame()

        return pd.DataFrame(results)

    def backfill_pivots(self, start_date: date, end_date: date) -> Dict[str, int]:
        """
        Backfill historical pivots for a date range.

        Scans each trading day for pivots and updates their status.

        Args:
            start_date: First date to scan
            end_date: Last date to scan

        Returns:
            Dict with backfill statistics
        """
        logger.info(f"Backfilling pivots from {start_date} to {end_date}...")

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

        stats = {"total_days": len(dates), "pivots_found": 0}

        for scan_date in dates:
            pivots = self.scan_for_pivots(scan_date)
            stats["pivots_found"] += len(pivots)

        # Update status for all pivots
        self.update_pivot_status(end_date)

        logger.info(f"Backfill complete: {stats['pivots_found']} pivots found")
        return stats


# =============================================================================
# MODULE SELF-TEST
# =============================================================================

if __name__ == "__main__":
    """
    Test episodic pivot screener.

    Usage:
        python screeners/episodic_pivot.py
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    print("=" * 60)
    print("QTS Episodic Pivot Screener Test")
    print("=" * 60)

    screener = EpisodicPivotScreener()

    # Test 1: Get most recent date
    print("\n[TEST 1] Finding most recent trading day...")
    result = DatabaseConnection.execute_one(
        "SELECT MAX(date) as last_date FROM daily_metrics"
    )
    last_date = result["last_date"]
    print(f"  Most recent date: {last_date}")

    # Test 2: Scan for pivots on most recent date
    print(f"\n[TEST 2] Scanning for pivots on {last_date}...")
    pivots = screener.scan_for_pivots(last_date)
    print(f"  Found {len(pivots)} pivots")

    # Test 3: Check current database state
    print("\n[TEST 3] Current pivot database state...")
    count = DatabaseConnection.get_row_count("episodic_pivots")
    print(f"  episodic_pivots rows: {count}")

    # Test 4: Get active setups
    print("\n[TEST 4] Active setups...")
    active = screener.get_active_setups()
    print(f"  Active setups: {len(active)}")
    if len(active) > 0:
        print("\n  Top setups by gap %:")
        print(
            active[["symbol", "pivot_date", "gap_percent", "pct_from_pivot"]]
            .head(10)
            .to_string()
        )

    print("\n" + "=" * 60)
    print("To backfill historical pivots, run:")
    print("  python scripts/backfill_pivots.py")
    print("=" * 60)
