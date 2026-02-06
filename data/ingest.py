# ~/Documents/PycharmProjects/QTS/data/ingest.py

"""
Price Data Ingestion for QTS.

This module handles downloading and storing historical OHLCV data:
- Daily prices for all stocks in our universe
- Index prices (SPY, QQQ) for relative strength calculations
- Incremental updates (only fetch new data)
- Full historical backfill

Data Source:
    Yahoo Finance via yfinance library (free, reliable for daily data)

Usage:
    from data.ingest import PriceIngestor

    ingestor = PriceIngestor()

    # Initial historical load (1-2 years)
    ingestor.backfill_all_stocks(days=504)  # ~2 years

    # Daily update (run after market close)
    ingestor.update_daily_prices()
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
import time
from datetime import datetime, date, timedelta
from typing import List, Dict, Optional, Tuple

import pandas as pd
import numpy as np
import yfinance as yf

from config.settings import YAHOO_CONFIG
from database.connection import DatabaseConnection
from data.universe import UniverseManager

# Module logger
logger = logging.getLogger(__name__)


class PriceIngestor:
    """
    Handles downloading and storing price data.

    Manages both initial historical backfill and ongoing daily updates
    for stocks and index ETFs.

    Attributes:
        universe_manager: UniverseManager instance for symbol lookups

    Example:
        ingestor = PriceIngestor()

        # Initial setup: load 2 years of history
        ingestor.backfill_all_stocks(days=504)
        ingestor.backfill_index_prices(days=504)

        # Daily updates (run after 4 PM ET)
        ingestor.update_daily_prices()
    """

    # Index ETFs we track for relative strength and market regime
    INDEX_SYMBOLS = ["SPY", "QQQ"]

    def __init__(self):
        """Initialize the PriceIngestor."""
        self.universe_manager = UniverseManager()
        logger.info("PriceIngestor initialized")

    def fetch_price_history(
        self,
        symbol: str,
        start_date: date = None,
        end_date: date = None,
        days: int = None,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch historical OHLCV data for a single symbol.

        Args:
            symbol: Stock ticker symbol
            start_date: Start date for history (inclusive)
            end_date: End date for history (inclusive), defaults to today
            days: Alternative to start_date - fetch last N days

        Returns:
            DataFrame with columns: date, open, high, low, close, volume, adjusted_close
            Returns None if fetch fails or no data available

        Note:
            Uses adjusted prices from yfinance which account for splits/dividends.
            The 'close' column is the adjusted close for consistency.
        """
        try:
            # Calculate date range
            if end_date is None:
                end_date = date.today()

            if days is not None:
                start_date = end_date - timedelta(days=days)
            elif start_date is None:
                start_date = end_date - timedelta(days=365)  # Default 1 year

            # Fetch data from yfinance
            ticker = yf.Ticker(symbol)
            df = ticker.history(
                start=start_date.strftime("%Y-%m-%d"),
                end=(end_date + timedelta(days=1)).strftime(
                    "%Y-%m-%d"
                ),  # end is exclusive
                auto_adjust=False,  # Get both raw and adjusted prices
            )

            if df.empty:
                logger.debug(f"No data returned for {symbol}")
                return None

            # Reset index to get date as column
            df = df.reset_index()

            # Rename columns to our standard format
            df = df.rename(
                columns={
                    "Date": "date",
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                    "Adj Close": "adjusted_close",
                }
            )

            # Convert timezone-aware datetime to date
            df["date"] = pd.to_datetime(df["date"]).dt.date

            # Select and order columns
            columns = [
                "date",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "adjusted_close",
            ]
            df = df[columns]

            # Remove any rows with NaN prices
            df = df.dropna(subset=["open", "high", "low", "close"])

            logger.debug(f"Fetched {len(df)} days of data for {symbol}")
            return df

        except Exception as e:
            logger.warning(f"Failed to fetch data for {symbol}: {e}")
            return None

    def get_last_price_date(self, stock_id: int) -> Optional[date]:
        """
        Get the most recent price date for a stock in the database.

        Args:
            stock_id: Database ID of the stock

        Returns:
            Most recent date with price data, or None if no data exists
        """
        result = DatabaseConnection.execute_one(
            "SELECT MAX(date) as last_date FROM daily_prices WHERE stock_id = %s",
            (stock_id,),
        )
        return result["last_date"] if result and result["last_date"] else None

    def get_last_index_date(self, symbol: str) -> Optional[date]:
        """
        Get the most recent price date for an index in the database.

        Args:
            symbol: Index symbol (e.g., 'SPY', 'QQQ')

        Returns:
            Most recent date with price data, or None if no data exists
        """
        result = DatabaseConnection.execute_one(
            "SELECT MAX(date) as last_date FROM index_prices WHERE symbol = %s",
            (symbol,),
        )
        return result["last_date"] if result and result["last_date"] else None

    def save_stock_prices(self, stock_id: int, df: pd.DataFrame) -> int:
        """
        Save price data to the daily_prices table.

        Uses upsert (INSERT ... ON CONFLICT UPDATE) to handle both new
        data and corrections to existing data.

        Args:
            stock_id: Database ID of the stock
            df: DataFrame with price data (from fetch_price_history)

        Returns:
            Number of rows inserted/updated
        """
        if df is None or df.empty:
            return 0

        # Prepare data for bulk insert
        # Columns: stock_id, date, open, high, low, close, volume, adjusted_close
        data = [
            (
                stock_id,
                row["date"],
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                int(row["volume"]),
                float(row["adjusted_close"]),
            )
            for _, row in df.iterrows()
        ]

        # Bulk upsert
        rows = DatabaseConnection.execute_values_insert(
            table="daily_prices",
            columns=[
                "stock_id",
                "date",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "adjusted_close",
            ],
            data=data,
            on_conflict="(stock_id, date) DO UPDATE SET "
            "open = EXCLUDED.open, "
            "high = EXCLUDED.high, "
            "low = EXCLUDED.low, "
            "close = EXCLUDED.close, "
            "volume = EXCLUDED.volume, "
            "adjusted_close = EXCLUDED.adjusted_close",
        )

        return len(data)

    def save_index_prices(self, symbol: str, df: pd.DataFrame) -> int:
        """
        Save index price data to the index_prices table.

        Args:
            symbol: Index symbol (e.g., 'SPY')
            df: DataFrame with price data

        Returns:
            Number of rows inserted/updated
        """
        if df is None or df.empty:
            return 0

        # Prepare data for bulk insert
        data = [
            (
                symbol,
                row["date"],
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                int(row["volume"]),
                float(row["adjusted_close"]),
            )
            for _, row in df.iterrows()
        ]

        # Bulk upsert
        rows = DatabaseConnection.execute_values_insert(
            table="index_prices",
            columns=[
                "symbol",
                "date",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "adjusted_close",
            ],
            data=data,
            on_conflict="(symbol, date) DO UPDATE SET "
            "open = EXCLUDED.open, "
            "high = EXCLUDED.high, "
            "low = EXCLUDED.low, "
            "close = EXCLUDED.close, "
            "volume = EXCLUDED.volume, "
            "adjusted_close = EXCLUDED.adjusted_close",
        )

        return len(data)

    def backfill_stock(
        self, symbol: str, stock_id: int, days: int = 504
    ) -> Tuple[str, int]:
        """
        Backfill historical data for a single stock.

        Args:
            symbol: Stock ticker symbol
            stock_id: Database ID
            days: Number of calendar days to fetch (504 ≈ 2 years of trading days)

        Returns:
            Tuple of (symbol, rows_inserted)
        """
        df = self.fetch_price_history(symbol, days=days)
        if df is not None:
            rows = self.save_stock_prices(stock_id, df)
            return (symbol, rows)
        return (symbol, 0)

    def backfill_all_stocks(
        self, days: int = 504, batch_size: int = 50, sleep_between_batches: float = 2.0
    ) -> Dict[str, int]:
        """
        Backfill historical data for all active stocks.

        This is the main method for initial data load. Fetches historical
        prices for all stocks in the universe.

        Args:
            days: Number of calendar days to fetch (504 ≈ 2 years trading days)
            batch_size: Number of stocks to process before sleeping
            sleep_between_batches: Seconds to pause between batches

        Returns:
            Dict with statistics:
                - total_stocks: Number of stocks processed
                - successful: Number with data loaded
                - failed: Number that failed
                - total_rows: Total price rows inserted

        Example:
            ingestor = PriceIngestor()
            stats = ingestor.backfill_all_stocks(days=504)
            print(f"Loaded {stats['total_rows']} price records")
        """
        logger.info("=" * 60)
        logger.info(f"Starting backfill for all stocks ({days} days of history)")
        logger.info("=" * 60)

        start_time = time.time()

        # Get all active stocks with their IDs
        stocks_df = self.universe_manager.get_active_stocks()
        total_stocks = len(stocks_df)

        logger.info(f"Processing {total_stocks} stocks...")

        stats = {
            "total_stocks": total_stocks,
            "successful": 0,
            "failed": 0,
            "total_rows": 0,
        }

        # Process in batches
        for i in range(0, total_stocks, batch_size):
            batch = stocks_df.iloc[i : i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (total_stocks + batch_size - 1) // batch_size

            logger.info(f"Processing batch {batch_num}/{total_batches}")

            for _, stock in batch.iterrows():
                symbol = stock["symbol"]
                stock_id = stock["id"]

                try:
                    symbol, rows = self.backfill_stock(symbol, stock_id, days)

                    if rows > 0:
                        stats["successful"] += 1
                        stats["total_rows"] += rows
                        logger.debug(f"  {symbol}: {rows} rows")
                    else:
                        stats["failed"] += 1
                        logger.warning(f"  {symbol}: No data")

                except Exception as e:
                    stats["failed"] += 1
                    logger.error(f"  {symbol}: Error - {e}")

            # Progress update
            processed = min(i + batch_size, total_stocks)
            pct = processed / total_stocks * 100
            logger.info(f"  Progress: {processed}/{total_stocks} ({pct:.1f}%)")

            # Rate limiting
            if i + batch_size < total_stocks:
                time.sleep(sleep_between_batches)

        elapsed = time.time() - start_time

        logger.info("=" * 60)
        logger.info(f"Backfill complete in {elapsed:.1f} seconds")
        logger.info(f"  Successful: {stats['successful']}/{total_stocks}")
        logger.info(f"  Failed: {stats['failed']}/{total_stocks}")
        logger.info(f"  Total rows: {stats['total_rows']:,}")
        logger.info("=" * 60)

        # Log to data_updates table
        self._log_update("backfill_prices", stats["total_rows"], elapsed, "success")

        return stats

    def backfill_index_prices(self, days: int = 504) -> Dict[str, int]:
        """
        Backfill historical data for index ETFs (SPY, QQQ).

        Args:
            days: Number of calendar days to fetch

        Returns:
            Dict mapping symbol to rows inserted
        """
        logger.info(f"Backfilling index prices for {self.INDEX_SYMBOLS}...")

        results = {}

        for symbol in self.INDEX_SYMBOLS:
            df = self.fetch_price_history(symbol, days=days)
            if df is not None:
                rows = self.save_index_prices(symbol, df)
                results[symbol] = rows
                logger.info(f"  {symbol}: {rows} rows")
            else:
                results[symbol] = 0
                logger.warning(f"  {symbol}: No data")

        return results

    def update_stock(self, symbol: str, stock_id: int) -> Tuple[str, int]:
        """
        Update a single stock with latest prices.

        Fetches only new data since the last stored date.

        Args:
            symbol: Stock ticker symbol
            stock_id: Database ID

        Returns:
            Tuple of (symbol, rows_inserted)
        """
        # Find the last date we have data for
        last_date = self.get_last_price_date(stock_id)

        if last_date is None:
            # No existing data, fetch last 30 days
            start_date = date.today() - timedelta(days=30)
        else:
            # Start from the day after last stored date
            start_date = last_date + timedelta(days=1)

        # Don't fetch if we're already up to date
        if start_date > date.today():
            return (symbol, 0)

        df = self.fetch_price_history(symbol, start_date=start_date)
        if df is not None and not df.empty:
            rows = self.save_stock_prices(stock_id, df)
            return (symbol, rows)

        return (symbol, 0)

    def update_daily_prices(
        self, batch_size: int = 50, sleep_between_batches: float = 1.0
    ) -> Dict[str, int]:
        """
        Update all stocks with the latest prices.

        This is the main method for daily updates. Should be run after
        market close (4 PM ET) to get the full day's data.

        Only fetches new data since each stock's last stored date,
        making it efficient for daily runs.

        Args:
            batch_size: Number of stocks per batch
            sleep_between_batches: Seconds to pause between batches

        Returns:
            Dict with update statistics
        """
        logger.info("=" * 60)
        logger.info("Starting daily price update")
        logger.info("=" * 60)

        start_time = time.time()

        # Get all active stocks
        stocks_df = self.universe_manager.get_active_stocks()
        total_stocks = len(stocks_df)

        stats = {
            "total_stocks": total_stocks,
            "updated": 0,
            "already_current": 0,
            "failed": 0,
            "total_rows": 0,
        }

        # Process in batches
        for i in range(0, total_stocks, batch_size):
            batch = stocks_df.iloc[i : i + batch_size]

            for _, stock in batch.iterrows():
                symbol = stock["symbol"]
                stock_id = stock["id"]

                try:
                    symbol, rows = self.update_stock(symbol, stock_id)

                    if rows > 0:
                        stats["updated"] += 1
                        stats["total_rows"] += rows
                    else:
                        stats["already_current"] += 1

                except Exception as e:
                    stats["failed"] += 1
                    logger.debug(f"  {symbol}: Error - {e}")

            # Rate limiting
            if i + batch_size < total_stocks:
                time.sleep(sleep_between_batches)

        # Also update index prices
        self.update_index_prices()

        elapsed = time.time() - start_time

        logger.info("=" * 60)
        logger.info(f"Daily update complete in {elapsed:.1f} seconds")
        logger.info(f"  Updated: {stats['updated']}")
        logger.info(f"  Already current: {stats['already_current']}")
        logger.info(f"  Failed: {stats['failed']}")
        logger.info(f"  New rows: {stats['total_rows']}")
        logger.info("=" * 60)

        self._log_update("daily_prices", stats["total_rows"], elapsed, "success")

        return stats

    def update_index_prices(self) -> Dict[str, int]:
        """
        Update index ETFs with latest prices.

        Returns:
            Dict mapping symbol to rows inserted
        """
        logger.info("Updating index prices...")

        results = {}

        for symbol in self.INDEX_SYMBOLS:
            last_date = self.get_last_index_date(symbol)

            if last_date is None:
                start_date = date.today() - timedelta(days=30)
            else:
                start_date = last_date + timedelta(days=1)

            if start_date <= date.today():
                df = self.fetch_price_history(symbol, start_date=start_date)
                if df is not None and not df.empty:
                    rows = self.save_index_prices(symbol, df)
                    results[symbol] = rows
                    logger.info(f"  {symbol}: {rows} new rows")
                else:
                    results[symbol] = 0
            else:
                results[symbol] = 0
                logger.info(f"  {symbol}: Already current")

        return results

    def _log_update(self, update_type: str, records: int, elapsed: float, status: str):
        """Log the update to data_updates table."""
        try:
            with DatabaseConnection.get_cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO data_updates 
                    (update_type, started_at, completed_at, records_processed, status)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        update_type,
                        datetime.now() - timedelta(seconds=elapsed),
                        datetime.now(),
                        records,
                        status,
                    ),
                )
        except Exception as e:
            logger.warning(f"Failed to log update: {e}")


# =============================================================================
# MODULE SELF-TEST
# =============================================================================

if __name__ == "__main__":
    """
    Test price ingestion functionality.

    Usage:
        python data/ingest.py
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    print("=" * 60)
    print("QTS Price Ingestor Test")
    print("=" * 60)

    ingestor = PriceIngestor()

    # Test 1: Fetch price history for a single stock
    print("\n[TEST 1] Fetching AAPL price history (30 days)...")
    df = ingestor.fetch_price_history("AAPL", days=30)
    if df is not None:
        print(f"  ✓ Got {len(df)} days of data")
        print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"  Latest close: ${df['close'].iloc[-1]:.2f}")
    else:
        print("  ✗ Failed to fetch data")

    # Test 2: Fetch index prices
    print("\n[TEST 2] Fetching SPY price history (30 days)...")
    df = ingestor.fetch_price_history("SPY", days=30)
    if df is not None:
        print(f"  ✓ Got {len(df)} days of data")
        print(f"  Latest close: ${df['close'].iloc[-1]:.2f}")
    else:
        print("  ✗ Failed to fetch data")

    # Test 3: Check database state
    print("\n[TEST 3] Current database state...")
    daily_count = DatabaseConnection.get_row_count("daily_prices")
    index_count = DatabaseConnection.get_row_count("index_prices")
    print(f"  daily_prices: {daily_count:,} rows")
    print(f"  index_prices: {index_count:,} rows")

    print("\n" + "=" * 60)
    print("To backfill all historical data, run:")
    print("  python scripts/backfill_prices.py")
    print("=" * 60)
