# ~/Documents/PycharmProjects/QTS/data/universe.py

"""
NASDAQ Universe Management for QTS.

This module handles:
- Fetching the list of all NASDAQ-listed stocks
- Filtering stocks by price, volume, and market cap criteria
- Managing the stocks table in the database
- Periodic universe refresh (new listings, delistings)

Data Source:
    We use the NASDAQ FTP site for the official list of traded symbols,
    supplemented by yfinance for current price/volume/market cap data.

Usage:
    from data.universe import UniverseManager

    manager = UniverseManager()

    # Full refresh (initial load or periodic update)
    manager.refresh_universe()

    # Get current active symbols
    symbols = manager.get_active_symbols()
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
from datetime import datetime, date
from typing import List, Dict, Optional, Tuple
from io import StringIO

import pandas as pd
import requests
import yfinance as yf

from config.settings import UNIVERSE_CONFIG, YAHOO_CONFIG
from database.connection import DatabaseConnection

# Module logger
logger = logging.getLogger(__name__)


# =============================================================================
# CONSTANTS
# =============================================================================

# NASDAQ provides a CSV of all traded symbols
# This URL returns all NASDAQ-listed securities
NASDAQ_TRADED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt"

# Alternative: Direct NASDAQ listing (just NASDAQ exchange, not NYSE/AMEX)
NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"


class UniverseManager:
    """
    Manages the stock universe for the trading system.

    Responsibilities:
    - Fetch current NASDAQ-listed symbols
    - Filter by trading criteria (price, volume, market cap)
    - Sync with database (add new, mark delisted as inactive)
    - Provide access to the current tradeable universe

    Attributes:
        config: Universe filtering configuration

    Example:
        manager = UniverseManager()

        # Initial setup or weekly refresh
        stats = manager.refresh_universe()
        print(f"Active stocks: {stats['active_count']}")

        # Get symbols for daily price updates
        symbols = manager.get_active_symbols()
    """

    def __init__(self, config: Dict = None):
        """
        Initialize the UniverseManager.

        Args:
            config: Optional override for UNIVERSE_CONFIG settings.
                   If None, uses default settings from config/settings.py
        """
        self.config = config or UNIVERSE_CONFIG
        logger.info(f"UniverseManager initialized with config: {self.config}")

    def fetch_nasdaq_symbols(self) -> pd.DataFrame:
        """
        Fetch the list of all NASDAQ-traded symbols from official source.

        Downloads the current list from NASDAQ's FTP site. This includes
        all securities traded on NASDAQ, NYSE, and AMEX that are
        NASDAQ-listed.

        Returns:
            DataFrame with columns: symbol, company_name, exchange, etf, etc.

        Raises:
            requests.RequestException: If download fails
            ValueError: If data parsing fails

        Note:
            The NASDAQ file uses '|' as delimiter and has a footer row
            that needs to be removed.
        """
        logger.info("Fetching NASDAQ symbol list...")

        try:
            # Download the symbol list
            response = requests.get(NASDAQ_LISTED_URL, timeout=30)
            response.raise_for_status()

            # Parse the pipe-delimited file
            # Skip the last row (contains "File Creation Time" footer)
            df = pd.read_csv(
                StringIO(response.text),
                delimiter="|",
                skipfooter=1,
                engine="python",  # Required for skipfooter
            )

            logger.info(f"Downloaded {len(df)} symbols from NASDAQ")

            # Rename columns to our standard names
            # NASDAQ file columns: Symbol|Security Name|Market Category|Test Issue|
            #                      Financial Status|Round Lot Size|ETF|NextShares
            df = df.rename(
                columns={
                    "Symbol": "symbol",
                    "Security Name": "company_name",
                    "Market Category": "market_category",
                    "ETF": "is_etf",
                    "Test Issue": "is_test",
                }
            )

            # Filter out test issues (Y = test issue)
            df = df[df["is_test"] == "N"]

            # Filter out ETFs if we only want common stocks
            # Note: 'Y' = ETF, 'N' = not ETF
            df = df[df["is_etf"] == "N"]

            # Keep only symbols with standard format (no special characters)
            # This filters out warrants, units, preferred shares, etc.
            # Valid symbols are 1-5 uppercase letters
            df = df[df["symbol"].str.match(r"^[A-Z]{1,5}$", na=False)]

            logger.info(f"After filtering: {len(df)} common stocks")

            return df[["symbol", "company_name"]].copy()

        except requests.RequestException as e:
            logger.error(f"Failed to download NASDAQ symbols: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to parse NASDAQ data: {e}")
            raise

    def get_stock_info_batch(
        self, symbols: List[str], batch_size: int = None
    ) -> pd.DataFrame:
        """
        Fetch current price, volume, and market cap for a list of symbols.

        Uses yfinance to get current trading data. Processes in batches
        to avoid rate limiting and memory issues.

        Args:
            symbols: List of stock symbols to look up
            batch_size: Number of symbols per batch (default from config)

        Returns:
            DataFrame with columns: symbol, price, volume, market_cap, sector, industry

        Note:
            Symbols that fail to fetch (delisted, invalid) are silently skipped.
            Rate limiting is applied between batches.
        """
        batch_size = batch_size or YAHOO_CONFIG["batch_size"]
        all_data = []
        total_symbols = len(symbols)

        logger.info(
            f"Fetching info for {total_symbols} symbols in batches of {batch_size}"
        )

        for i in range(0, total_symbols, batch_size):
            batch = symbols[i : i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (total_symbols + batch_size - 1) // batch_size

            logger.info(
                f"Processing batch {batch_num}/{total_batches} ({len(batch)} symbols)"
            )

            for symbol in batch:
                try:
                    ticker = yf.Ticker(symbol)
                    info = ticker.info

                    # Extract relevant fields with safe defaults
                    stock_data = {
                        "symbol": symbol,
                        "price": info.get("currentPrice")
                        or info.get("regularMarketPrice"),
                        "volume": info.get("averageVolume"),
                        "market_cap": info.get("marketCap"),
                        "sector": info.get("sector"),
                        "industry": info.get("industry"),
                    }

                    # Only add if we got valid price data
                    if stock_data["price"] is not None:
                        all_data.append(stock_data)
                    else:
                        logger.debug(f"Skipping {symbol}: no price data")

                except Exception as e:
                    logger.debug(f"Error fetching {symbol}: {e}")
                    continue

            # Rate limiting between batches
            if i + batch_size < total_symbols:
                time.sleep(1)  # 1 second pause between batches

        df = pd.DataFrame(all_data)
        logger.info(f"Successfully fetched data for {len(df)} symbols")

        return df

    def filter_by_criteria(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply universe filtering criteria to stock data.

        Filters stocks based on:
        - Minimum/maximum price
        - Minimum average daily volume
        - Minimum dollar volume (price * volume)
        - Minimum market capitalization

        Args:
            df: DataFrame with columns: symbol, price, volume, market_cap

        Returns:
            DataFrame containing only stocks meeting all criteria

        Example:
            # Default criteria from config:
            # - Price: $5 - $10,000
            # - Volume: 500,000+ shares/day
            # - Dollar Volume: $10M+/day
            # - Market Cap: $300M+
        """
        initial_count = len(df)
        logger.info(f"Filtering {initial_count} stocks by criteria...")

        # Price filter
        min_price = self.config["min_price"]
        max_price = self.config["max_price"]
        df = df[(df["price"] >= min_price) & (df["price"] <= max_price)]
        logger.info(f"  After price filter (${min_price}-${max_price}): {len(df)}")

        # Volume filter
        min_volume = self.config["min_avg_volume_20d"]
        df = df[df["volume"] >= min_volume]
        logger.info(f"  After volume filter (>={min_volume:,}): {len(df)}")

        # Dollar volume filter (price * volume)
        min_dollar_vol = self.config["min_dollar_volume"]
        df["dollar_volume"] = df["price"] * df["volume"]
        df = df[df["dollar_volume"] >= min_dollar_vol]
        logger.info(f"  After dollar volume filter (>=${min_dollar_vol:,}): {len(df)}")

        # Market cap filter
        min_market_cap = self.config["min_market_cap"]
        df = df[df["market_cap"] >= min_market_cap]
        logger.info(f"  After market cap filter (>=${min_market_cap:,}): {len(df)}")

        final_count = len(df)
        logger.info(f"Filtering complete: {initial_count} -> {final_count} stocks")

        return df

    def sync_to_database(self, df: pd.DataFrame) -> Dict[str, int]:
        """
        Synchronize filtered universe with the database.

        Operations:
        - Insert new stocks not currently in database
        - Update info for existing stocks
        - Mark stocks no longer in universe as inactive

        Args:
            df: DataFrame with filtered stock universe

        Returns:
            Dict with sync statistics:
                - inserted: Number of new stocks added
                - updated: Number of existing stocks updated
                - deactivated: Number of stocks marked inactive
                - active_count: Total active stocks after sync
        """
        stats = {"inserted": 0, "updated": 0, "deactivated": 0, "active_count": 0}

        new_symbols = set(df["symbol"].tolist())

        logger.info(f"Syncing {len(new_symbols)} symbols to database...")

        with DatabaseConnection.get_cursor() as cursor:
            # Get current symbols in database
            cursor.execute("SELECT symbol FROM stocks WHERE is_active = TRUE")
            current_symbols = {row["symbol"] for row in cursor.fetchall()}

            # Find new symbols to insert
            to_insert = new_symbols - current_symbols

            # Find symbols to deactivate (in DB but not in new universe)
            to_deactivate = current_symbols - new_symbols

            # Find symbols to update (in both)
            to_update = new_symbols & current_symbols

            # Insert new stocks
            if to_insert:
                insert_df = df[df["symbol"].isin(to_insert)]
                for _, row in insert_df.iterrows():
                    cursor.execute(
                        """
                        INSERT INTO stocks (symbol, company_name, sector, industry, market_cap, is_active)
                        VALUES (%s, %s, %s, %s, %s, TRUE)
                        ON CONFLICT (symbol) DO UPDATE SET
                            company_name = EXCLUDED.company_name,
                            sector = EXCLUDED.sector,
                            industry = EXCLUDED.industry,
                            market_cap = EXCLUDED.market_cap,
                            is_active = TRUE,
                            last_updated = CURRENT_TIMESTAMP
                        """,
                        (
                            row["symbol"],
                            row.get("company_name"),
                            row.get("sector"),
                            row.get("industry"),
                            row.get("market_cap"),
                        ),
                    )
                stats["inserted"] = len(to_insert)
                logger.info(f"  Inserted {stats['inserted']} new stocks")

            # Update existing stocks
            if to_update:
                update_df = df[df["symbol"].isin(to_update)]
                for _, row in update_df.iterrows():
                    cursor.execute(
                        """
                        UPDATE stocks SET
                            company_name = %s,
                            sector = %s,
                            industry = %s,
                            market_cap = %s,
                            last_updated = CURRENT_TIMESTAMP
                        WHERE symbol = %s
                        """,
                        (
                            row.get("company_name"),
                            row.get("sector"),
                            row.get("industry"),
                            row.get("market_cap"),
                            row["symbol"],
                        ),
                    )
                stats["updated"] = len(to_update)
                logger.info(f"  Updated {stats['updated']} existing stocks")

            # Deactivate removed stocks
            if to_deactivate:
                cursor.execute(
                    """
                    UPDATE stocks SET is_active = FALSE, last_updated = CURRENT_TIMESTAMP
                    WHERE symbol = ANY(%s)
                    """,
                    (list(to_deactivate),),
                )
                stats["deactivated"] = len(to_deactivate)
                logger.info(f"  Deactivated {stats['deactivated']} stocks")

            # Get final count
            cursor.execute(
                "SELECT COUNT(*) as count FROM stocks WHERE is_active = TRUE"
            )
            stats["active_count"] = cursor.fetchone()["count"]

        logger.info(f"Sync complete. Active stocks: {stats['active_count']}")
        return stats

    def refresh_universe(self) -> Dict[str, int]:
        """
        Perform a full universe refresh.

        This is the main entry point for universe updates. It:
        1. Downloads the current NASDAQ symbol list
        2. Fetches price/volume/market cap for each symbol
        3. Applies filtering criteria
        4. Syncs results to database

        Should be run:
        - Once during initial setup
        - Weekly to catch new listings and delistings

        Returns:
            Dict with refresh statistics (see sync_to_database)

        Example:
            manager = UniverseManager()
            stats = manager.refresh_universe()
            print(f"Universe now has {stats['active_count']} stocks")
        """
        logger.info("=" * 60)
        logger.info("Starting universe refresh")
        logger.info("=" * 60)

        start_time = time.time()

        # Step 1: Get NASDAQ symbols
        nasdaq_df = self.fetch_nasdaq_symbols()
        symbols = nasdaq_df["symbol"].tolist()

        # Step 2: Fetch current trading data
        stock_data = self.get_stock_info_batch(symbols)

        # Merge company names from NASDAQ data
        stock_data = stock_data.merge(
            nasdaq_df[["symbol", "company_name"]],
            on="symbol",
            how="left",
            suffixes=("", "_nasdaq"),
        )
        # Use NASDAQ company name if yfinance didn't provide one
        if "company_name_nasdaq" in stock_data.columns:
            stock_data["company_name"] = stock_data["company_name"].fillna(
                stock_data["company_name_nasdaq"]
            )
            stock_data = stock_data.drop(columns=["company_name_nasdaq"])

        # Step 3: Apply filters
        filtered_df = self.filter_by_criteria(stock_data)

        # Step 4: Sync to database
        stats = self.sync_to_database(filtered_df)

        elapsed = time.time() - start_time
        logger.info(f"Universe refresh completed in {elapsed:.1f} seconds")
        logger.info("=" * 60)

        # Log update to data_updates table
        self._log_update("universe_refresh", stats["active_count"], elapsed)

        return stats

    def get_active_symbols(self) -> List[str]:
        """
        Get list of all active stock symbols from database.

        Returns:
            List of symbol strings for all active stocks

        Example:
            symbols = manager.get_active_symbols()
            print(f"Tracking {len(symbols)} stocks")
        """
        result = DatabaseConnection.execute_query(
            "SELECT symbol FROM stocks WHERE is_active = TRUE ORDER BY symbol"
        )
        return [row["symbol"] for row in result]

    def get_active_stocks(self) -> pd.DataFrame:
        """
        Get full details for all active stocks.

        Returns:
            DataFrame with all columns from stocks table for active stocks
        """
        result = DatabaseConnection.execute_query("""
            SELECT id, symbol, company_name, sector, industry, market_cap, added_date
            FROM stocks 
            WHERE is_active = TRUE 
            ORDER BY symbol
            """)
        return pd.DataFrame(result)

    def get_stock_id(self, symbol: str) -> Optional[int]:
        """
        Get the database ID for a symbol.

        Args:
            symbol: Stock ticker symbol

        Returns:
            Integer ID or None if not found
        """
        result = DatabaseConnection.execute_one(
            "SELECT id FROM stocks WHERE symbol = %s", (symbol,)
        )
        return result["id"] if result else None

    def get_symbol_id_map(self) -> Dict[str, int]:
        """
        Get a mapping of all symbols to their database IDs.

        Returns:
            Dict mapping symbol -> stock_id for all active stocks

        Example:
            id_map = manager.get_symbol_id_map()
            aapl_id = id_map.get('AAPL')
        """
        result = DatabaseConnection.execute_query(
            "SELECT symbol, id FROM stocks WHERE is_active = TRUE"
        )
        return {row["symbol"]: row["id"] for row in result}

    def _log_update(self, update_type: str, records: int, elapsed: float):
        """Log the update to data_updates table for tracking."""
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
                        datetime.now() - pd.Timedelta(seconds=elapsed),
                        datetime.now(),
                        records,
                        "success",
                    ),
                )
        except Exception as e:
            logger.warning(f"Failed to log update: {e}")


# =============================================================================
# MODULE SELF-TEST
# =============================================================================

if __name__ == "__main__":
    """
    Test universe management functionality.

    Usage:
        python data/universe.py
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    print("=" * 60)
    print("QTS Universe Manager Test")
    print("=" * 60)

    manager = UniverseManager()

    # Test 1: Fetch NASDAQ symbols
    print("\n[TEST 1] Fetching NASDAQ symbol list...")
    try:
        nasdaq_df = manager.fetch_nasdaq_symbols()
        print(f"  ✓ Found {len(nasdaq_df)} NASDAQ common stocks")
        print(f"  Sample: {nasdaq_df['symbol'].head(10).tolist()}")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        sys.exit(1)

    # Test 2: Fetch info for a small sample
    print("\n[TEST 2] Fetching stock info (sample of 5)...")
    sample_symbols = nasdaq_df["symbol"].head(5).tolist()
    try:
        info_df = manager.get_stock_info_batch(sample_symbols)
        print(f"  ✓ Got info for {len(info_df)} stocks")
        if len(info_df) > 0:
            print(f"  Sample: {info_df[['symbol', 'price', 'market_cap']].to_string()}")
    except Exception as e:
        print(f"  ✗ Failed: {e}")

    # Test 3: Check current database state
    print("\n[TEST 3] Current database state...")
    try:
        symbols = manager.get_active_symbols()
        print(f"  Active stocks in DB: {len(symbols)}")
    except Exception as e:
        print(f"  ✗ Failed: {e}")

    print("\n" + "=" * 60)
    print("To perform a full universe refresh, run:")
    print("  manager.refresh_universe()")
    print("=" * 60)
