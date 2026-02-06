# ~/Documents/PycharmProjects/QTS/scripts/diagnostics.py

"""
QTS Data Diagnostics and Validation.

Comprehensive checks to verify:
1. External data source connectivity (NASDAQ, Yahoo Finance)
2. Database integrity and consistency
3. Data freshness and completeness
4. Calculation accuracy
5. Screener logic validation

Usage:
    python scripts/diagnostics.py           # Run all diagnostics
    python scripts/diagnostics.py --quick   # Quick connectivity check only
    python scripts/diagnostics.py --deep    # Include sample accuracy checks
"""

# =============================================================================
# PATH SETUP
# =============================================================================
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import logging
from datetime import date, datetime, timedelta
from typing import Dict, List, Tuple, Optional
from io import StringIO

import pandas as pd
import numpy as np
import requests
import yfinance as yf

from config.settings import (
    DB_CONFIG,
    UNIVERSE_CONFIG,
    EPISODIC_PIVOT_CONFIG,
    HTF_CONFIG,
    RS_CONFIG,
)
from database.connection import DatabaseConnection, test_connection

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class DataDiagnostics:
    """
    Comprehensive diagnostics for QTS data pipeline.

    Validates:
    - External source connectivity
    - Data freshness
    - Data completeness
    - Calculation accuracy
    - Cross-table consistency
    """

    def __init__(self):
        """Initialize diagnostics."""
        self.results = {"passed": [], "failed": [], "warnings": []}

    def log_pass(self, test_name: str, details: str = ""):
        """Log a passing test."""
        self.results["passed"].append((test_name, details))
        print(f"  ✓ {test_name}" + (f" - {details}" if details else ""))

    def log_fail(self, test_name: str, details: str = ""):
        """Log a failing test."""
        self.results["failed"].append((test_name, details))
        print(f"  ✗ {test_name}" + (f" - {details}" if details else ""))

    def log_warn(self, test_name: str, details: str = ""):
        """Log a warning."""
        self.results["warnings"].append((test_name, details))
        print(f"  ⚠ {test_name}" + (f" - {details}" if details else ""))

    # =========================================================================
    # 1. EXTERNAL SOURCE CONNECTIVITY
    # =========================================================================

    def check_nasdaq_ftp(self) -> bool:
        """
        Test connectivity to NASDAQ FTP symbol list.

        Verifies:
        - URL is reachable
        - Response contains expected data format
        - Can parse symbol list
        """
        print("\n[1.1] NASDAQ FTP Connectivity")
        print("-" * 50)

        url = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"

        try:
            response = requests.get(url, timeout=30)

            if response.status_code != 200:
                self.log_fail(
                    "HTTP Status", f"Got {response.status_code}, expected 200"
                )
                return False

            self.log_pass("HTTP Status", f"200 OK")

            # Check content format
            lines = response.text.strip().split("\n")

            if len(lines) < 100:
                self.log_fail(
                    "Content Length", f"Only {len(lines)} lines, expected 1000+"
                )
                return False

            self.log_pass("Content Length", f"{len(lines)} lines")

            # Check header format
            header = lines[0]
            expected_cols = ["Symbol", "Security Name"]

            if not all(col in header for col in expected_cols):
                self.log_fail("Header Format", f"Missing expected columns")
                return False

            self.log_pass("Header Format", "Contains expected columns")

            # Parse and count symbols
            df = pd.read_csv(
                StringIO(response.text), delimiter="|", skipfooter=1, engine="python"
            )
            symbol_count = len(df)

            self.log_pass("Symbol Parse", f"Parsed {symbol_count} symbols")

            # Verify known symbols exist
            known_symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
            found = [s for s in known_symbols if s in df["Symbol"].values]

            if len(found) < 3:
                self.log_warn(
                    "Known Symbols", f"Only found {len(found)}/5 known symbols"
                )
            else:
                self.log_pass("Known Symbols", f"Found {len(found)}/5 known symbols")

            return True

        except requests.Timeout:
            self.log_fail("Connection", "Request timed out after 30s")
            return False
        except requests.RequestException as e:
            self.log_fail("Connection", str(e))
            return False
        except Exception as e:
            self.log_fail("Parse Error", str(e))
            return False

    def check_yahoo_finance(self) -> bool:
        """
        Test Yahoo Finance API connectivity and data quality.

        Verifies:
        - Can fetch data for known symbols
        - Data contains expected fields
        - Prices are reasonable
        - Volume data is present
        """
        print("\n[1.2] Yahoo Finance Connectivity")
        print("-" * 50)

        test_symbols = ["AAPL", "SPY", "MSFT"]
        all_passed = True

        for symbol in test_symbols:
            try:
                ticker = yf.Ticker(symbol)

                # Test 1: Fetch recent history
                hist = ticker.history(period="5d")

                if hist.empty:
                    self.log_fail(f"{symbol} History", "No data returned")
                    all_passed = False
                    continue

                self.log_pass(f"{symbol} History", f"{len(hist)} days")

                # Test 2: Check required columns
                required_cols = ["Open", "High", "Low", "Close", "Volume"]
                missing_cols = [c for c in required_cols if c not in hist.columns]

                if missing_cols:
                    self.log_fail(f"{symbol} Columns", f"Missing: {missing_cols}")
                    all_passed = False
                    continue

                # Test 3: Validate price sanity
                latest_close = hist["Close"].iloc[-1]

                if symbol == "AAPL" and not (100 < latest_close < 500):
                    self.log_warn(
                        f"{symbol} Price", f"${latest_close:.2f} seems unusual"
                    )
                elif symbol == "SPY" and not (300 < latest_close < 1000):
                    self.log_warn(
                        f"{symbol} Price", f"${latest_close:.2f} seems unusual"
                    )
                else:
                    self.log_pass(f"{symbol} Price", f"${latest_close:.2f}")

                # Test 4: Check volume is non-zero
                latest_volume = hist["Volume"].iloc[-1]

                if latest_volume == 0:
                    self.log_warn(f"{symbol} Volume", "Zero volume on latest day")
                else:
                    self.log_pass(f"{symbol} Volume", f"{latest_volume:,.0f}")

                # Test 5: Check for ticker info (market cap, sector)
                info = ticker.info

                if info.get("marketCap"):
                    self.log_pass(f"{symbol} Market Cap", f"${info['marketCap']:,.0f}")
                else:
                    self.log_warn(f"{symbol} Market Cap", "Not available")

            except Exception as e:
                self.log_fail(f"{symbol} Fetch", str(e))
                all_passed = False

        return all_passed

    def check_yahoo_rate_limits(self) -> bool:
        """
        Test Yahoo Finance rate limit handling.

        Fetches multiple symbols rapidly to verify no blocking.
        """
        print("\n[1.3] Yahoo Finance Rate Limit Test")
        print("-" * 50)

        test_symbols = [
            "AAPL",
            "MSFT",
            "GOOGL",
            "AMZN",
            "NVDA",
            "META",
            "TSLA",
            "AMD",
            "INTC",
            "NFLX",
        ]

        try:
            start_time = datetime.now()
            success_count = 0

            for symbol in test_symbols:
                try:
                    ticker = yf.Ticker(symbol)
                    hist = ticker.history(period="5d")
                    if not hist.empty:
                        success_count += 1
                except:
                    pass

            elapsed = (datetime.now() - start_time).total_seconds()

            if success_count == len(test_symbols):
                self.log_pass(
                    "Rapid Fetch",
                    f"{success_count}/{len(test_symbols)} in {elapsed:.1f}s",
                )
                return True
            elif success_count >= len(test_symbols) * 0.8:
                self.log_warn(
                    "Rapid Fetch", f"{success_count}/{len(test_symbols)} succeeded"
                )
                return True
            else:
                self.log_fail(
                    "Rapid Fetch", f"Only {success_count}/{len(test_symbols)} succeeded"
                )
                return False

        except Exception as e:
            self.log_fail("Rate Limit Test", str(e))
            return False

    # =========================================================================
    # 2. DATABASE CONNECTIVITY & INTEGRITY
    # =========================================================================

    def check_database_connection(self) -> bool:
        """Test database connectivity."""
        print("\n[2.1] Database Connection")
        print("-" * 50)

        try:
            if test_connection():
                self.log_pass("PostgreSQL Connection", "Connected successfully")
                return True
            else:
                self.log_fail("PostgreSQL Connection", "Connection test returned False")
                return False
        except Exception as e:
            self.log_fail("PostgreSQL Connection", str(e))
            return False

    def check_table_existence(self) -> bool:
        """Verify all required tables exist."""
        print("\n[2.2] Table Existence")
        print("-" * 50)

        required_tables = [
            "stocks",
            "daily_prices",
            "daily_metrics",
            "index_prices",
            "episodic_pivots",
            "high_tight_flags",
            "market_regime",
            "watchlist",
            "data_updates",
        ]

        all_exist = True

        for table in required_tables:
            exists = DatabaseConnection.table_exists(table)
            if exists:
                count = DatabaseConnection.get_row_count(table)
                self.log_pass(table, f"{count:,} rows")
            else:
                self.log_fail(table, "Table does not exist")
                all_exist = False

        return all_exist

    def check_table_relationships(self) -> bool:
        """Verify foreign key relationships are intact."""
        print("\n[2.3] Table Relationships")
        print("-" * 50)

        all_valid = True

        # Check daily_prices -> stocks
        orphan_prices = DatabaseConnection.execute_one("""
            SELECT COUNT(*) as count 
            FROM daily_prices dp 
            LEFT JOIN stocks s ON dp.stock_id = s.id 
            WHERE s.id IS NULL
            """)

        if orphan_prices["count"] > 0:
            self.log_fail(
                "daily_prices → stocks", f"{orphan_prices['count']} orphan records"
            )
            all_valid = False
        else:
            self.log_pass("daily_prices → stocks", "All records linked")

        # Check daily_metrics -> stocks
        orphan_metrics = DatabaseConnection.execute_one("""
            SELECT COUNT(*) as count 
            FROM daily_metrics dm 
            LEFT JOIN stocks s ON dm.stock_id = s.id 
            WHERE s.id IS NULL
            """)

        if orphan_metrics["count"] > 0:
            self.log_fail(
                "daily_metrics → stocks", f"{orphan_metrics['count']} orphan records"
            )
            all_valid = False
        else:
            self.log_pass("daily_metrics → stocks", "All records linked")

        # Check episodic_pivots -> stocks
        orphan_pivots = DatabaseConnection.execute_one("""
            SELECT COUNT(*) as count 
            FROM episodic_pivots ep 
            LEFT JOIN stocks s ON ep.stock_id = s.id 
            WHERE s.id IS NULL
            """)

        if orphan_pivots["count"] > 0:
            self.log_fail(
                "episodic_pivots → stocks", f"{orphan_pivots['count']} orphan records"
            )
            all_valid = False
        else:
            self.log_pass("episodic_pivots → stocks", "All records linked")

        return all_valid

    # =========================================================================
    # 3. DATA FRESHNESS
    # =========================================================================

    def check_data_freshness(self) -> bool:
        """Check if data is up to date."""
        print("\n[3.1] Data Freshness")
        print("-" * 50)

        today = date.today()
        all_fresh = True

        # Check stocks table
        stocks_update = DatabaseConnection.execute_one(
            "SELECT MAX(last_updated) as latest FROM stocks"
        )

        if stocks_update["latest"]:
            days_old = (datetime.now() - stocks_update["latest"]).days
            if days_old > 7:
                self.log_warn("stocks table", f"Last updated {days_old} days ago")
            else:
                self.log_pass("stocks table", f"Updated {days_old} days ago")
        else:
            self.log_fail("stocks table", "No update timestamp")
            all_fresh = False

        # Check daily_prices
        prices_date = DatabaseConnection.execute_one(
            "SELECT MAX(date) as latest FROM daily_prices"
        )

        if prices_date["latest"]:
            days_old = (today - prices_date["latest"]).days
            # Account for weekends
            if days_old > 3:
                self.log_warn("daily_prices", f"Latest data is {days_old} days old")
            else:
                self.log_pass("daily_prices", f"Latest: {prices_date['latest']}")
        else:
            self.log_fail("daily_prices", "No data")
            all_fresh = False

        # Check daily_metrics
        metrics_date = DatabaseConnection.execute_one(
            "SELECT MAX(date) as latest FROM daily_metrics"
        )

        if metrics_date["latest"]:
            days_old = (today - metrics_date["latest"]).days
            if days_old > 3:
                self.log_warn("daily_metrics", f"Latest data is {days_old} days old")
            else:
                self.log_pass("daily_metrics", f"Latest: {metrics_date['latest']}")
        else:
            self.log_fail("daily_metrics", "No data")
            all_fresh = False

        # Check index_prices
        index_date = DatabaseConnection.execute_one(
            "SELECT MAX(date) as latest FROM index_prices WHERE symbol = 'SPY'"
        )

        if index_date["latest"]:
            days_old = (today - index_date["latest"]).days
            if days_old > 3:
                self.log_warn(
                    "index_prices (SPY)", f"Latest data is {days_old} days old"
                )
            else:
                self.log_pass("index_prices (SPY)", f"Latest: {index_date['latest']}")
        else:
            self.log_fail("index_prices (SPY)", "No data")
            all_fresh = False

        return all_fresh

    def check_data_completeness(self) -> bool:
        """Check for gaps in daily data."""
        print("\n[3.2] Data Completeness")
        print("-" * 50)

        all_complete = True

        # Check for stocks without price data
        stocks_no_prices = DatabaseConnection.execute_one("""
            SELECT COUNT(*) as count 
            FROM stocks s 
            LEFT JOIN daily_prices dp ON s.id = dp.stock_id 
            WHERE s.is_active = TRUE AND dp.id IS NULL
            """)

        if stocks_no_prices["count"] > 0:
            self.log_warn(
                "Stocks without prices", f"{stocks_no_prices['count']} stocks"
            )
        else:
            self.log_pass("Stocks without prices", "All active stocks have price data")

        # Check for stocks without metrics
        stocks_no_metrics = DatabaseConnection.execute_one("""
            SELECT COUNT(DISTINCT s.id) as count 
            FROM stocks s 
            LEFT JOIN daily_metrics dm ON s.id = dm.stock_id 
            WHERE s.is_active = TRUE AND dm.id IS NULL
            """)

        if stocks_no_metrics["count"] > 0:
            self.log_warn(
                "Stocks without metrics", f"{stocks_no_metrics['count']} stocks"
            )
        else:
            self.log_pass("Stocks without metrics", "All active stocks have metrics")

        # Check price data coverage
        coverage = DatabaseConnection.execute_one("""
            SELECT 
                COUNT(DISTINCT stock_id) as stocks_with_data,
                COUNT(DISTINCT date) as trading_days,
                MIN(date) as first_date,
                MAX(date) as last_date
            FROM daily_prices
            """)

        self.log_pass(
            "Price Coverage",
            f"{coverage['stocks_with_data']} stocks, "
            f"{coverage['trading_days']} days "
            f"({coverage['first_date']} to {coverage['last_date']})",
        )

        # Check for date gaps in SPY (should have every trading day)
        spy_gaps = DatabaseConnection.execute_query("""
            WITH date_series AS (
                SELECT date FROM index_prices WHERE symbol = 'SPY' ORDER BY date
            ),
            date_with_next AS (
                SELECT date, LEAD(date) OVER (ORDER BY date) as next_date
                FROM date_series
            )
            SELECT date, next_date, (next_date - date) as gap_days
            FROM date_with_next
            WHERE (next_date - date) > 4
            ORDER BY date DESC
            LIMIT 5
            """)

        if spy_gaps:
            self.log_warn("SPY Data Gaps", f"Found {len(spy_gaps)} gaps > 4 days")
            for gap in spy_gaps[:3]:
                print(
                    f"      {gap['date']} → {gap['next_date']} ({gap['gap_days']} days)"
                )
        else:
            self.log_pass("SPY Data Gaps", "No unexpected gaps")

        return all_complete

    # =========================================================================
    # 4. DATA ACCURACY
    # =========================================================================

    def check_price_accuracy(self) -> bool:
        """
        Verify stored prices match Yahoo Finance.

        Compares recent data for a sample of stocks.
        """
        print("\n[4.1] Price Data Accuracy")
        print("-" * 50)

        test_symbols = ["AAPL", "MSFT", "GOOGL", "SPY"]
        all_accurate = True

        for symbol in test_symbols:
            try:
                # Get latest price from database
                if symbol == "SPY":
                    db_price = DatabaseConnection.execute_one(
                        """
                        SELECT close, date 
                        FROM index_prices 
                        WHERE symbol = %s 
                        ORDER BY date DESC LIMIT 1
                        """,
                        (symbol,),
                    )
                else:
                    db_price = DatabaseConnection.execute_one(
                        """
                        SELECT dp.close, dp.date 
                        FROM daily_prices dp
                        JOIN stocks s ON dp.stock_id = s.id
                        WHERE s.symbol = %s 
                        ORDER BY dp.date DESC LIMIT 1
                        """,
                        (symbol,),
                    )

                if not db_price:
                    self.log_warn(f"{symbol}", "No data in database")
                    continue

                # Get latest price from Yahoo
                ticker = yf.Ticker(symbol)
                hist = ticker.history(period="5d")

                if hist.empty:
                    self.log_warn(f"{symbol}", "Could not fetch from Yahoo")
                    continue

                # Find matching date
                db_date = db_price["date"]
                db_close = float(db_price["close"])

                # Check if we have Yahoo data for the same date
                hist.index = hist.index.date

                if db_date in hist.index:
                    yf_close = hist.loc[db_date, "Close"]

                    # Allow 1% tolerance for rounding differences
                    pct_diff = abs(db_close - yf_close) / yf_close * 100

                    if pct_diff > 1.0:
                        self.log_fail(
                            f"{symbol} ({db_date})",
                            f"DB: ${db_close:.2f}, YF: ${yf_close:.2f} ({pct_diff:.2f}% diff)",
                        )
                        all_accurate = False
                    else:
                        self.log_pass(
                            f"{symbol} ({db_date})",
                            f"DB: ${db_close:.2f}, YF: ${yf_close:.2f} ✓",
                        )
                else:
                    self.log_warn(
                        f"{symbol}", f"Date {db_date} not in recent Yahoo data"
                    )

            except Exception as e:
                self.log_warn(f"{symbol}", f"Error: {e}")

        return all_accurate

    def check_metric_calculations(self) -> bool:
        """
        Verify metric calculations are correct.

        Recalculates a sample of metrics and compares to stored values.
        """
        print("\n[4.2] Metric Calculation Accuracy")
        print("-" * 50)

        all_accurate = True

        # Get a sample stock with full data
        sample = DatabaseConnection.execute_one("""
            SELECT s.id, s.symbol
            FROM stocks s
            JOIN daily_metrics dm ON s.id = dm.stock_id
            WHERE s.symbol = 'AAPL'
            LIMIT 1
            """)

        if not sample:
            self.log_fail("Sample Selection", "Could not find AAPL")
            return False

        stock_id = sample["id"]
        symbol = sample["symbol"]

        # Get recent price data
        prices = DatabaseConnection.execute_query(
            """
            SELECT date, open, high, low, close, volume, adjusted_close
            FROM daily_prices
            WHERE stock_id = %s
            ORDER BY date DESC
            LIMIT 60
            """,
            (stock_id,),
        )

        df = pd.DataFrame(prices)
        df = df.sort_values("date").reset_index(drop=True)

        # Get stored metrics for latest date
        latest_date = df["date"].iloc[-1]
        stored_metrics = DatabaseConnection.execute_one(
            """
            SELECT * FROM daily_metrics
            WHERE stock_id = %s AND date = %s
            """,
            (stock_id, latest_date),
        )

        if not stored_metrics:
            self.log_fail("Stored Metrics", f"No metrics for {symbol} on {latest_date}")
            return False

        # Verify SMA 20
        calculated_sma20 = df["adjusted_close"].astype(float).iloc[-20:].mean()
        stored_sma20 = (
            float(stored_metrics["sma_20"]) if stored_metrics["sma_20"] else None
        )

        if stored_sma20:
            diff = abs(calculated_sma20 - stored_sma20)
            if diff > 0.01:
                self.log_fail(
                    "SMA 20",
                    f"Calc: {calculated_sma20:.4f}, Stored: {stored_sma20:.4f}",
                )
                all_accurate = False
            else:
                self.log_pass(
                    "SMA 20",
                    f"Calc: {calculated_sma20:.4f}, Stored: {stored_sma20:.4f}",
                )

        # Verify SMA 50
        if len(df) >= 50:
            calculated_sma50 = df["adjusted_close"].astype(float).iloc[-50:].mean()
            stored_sma50 = (
                float(stored_metrics["sma_50"]) if stored_metrics["sma_50"] else None
            )

            if stored_sma50:
                diff = abs(calculated_sma50 - stored_sma50)
                if diff > 0.01:
                    self.log_fail(
                        "SMA 50",
                        f"Calc: {calculated_sma50:.4f}, Stored: {stored_sma50:.4f}",
                    )
                    all_accurate = False
                else:
                    self.log_pass(
                        "SMA 50",
                        f"Calc: {calculated_sma50:.4f}, Stored: {stored_sma50:.4f}",
                    )

        # Verify percent change 1d
        if len(df) >= 2:
            prev_close = float(df["adjusted_close"].iloc[-2])
            curr_close = float(df["adjusted_close"].iloc[-1])
            calculated_pct = ((curr_close / prev_close) - 1) * 100
            stored_pct = (
                float(stored_metrics["pct_change_1d"])
                if stored_metrics["pct_change_1d"]
                else None
            )

            if stored_pct is not None:
                diff = abs(calculated_pct - stored_pct)
                if diff > 0.01:
                    self.log_fail(
                        "Pct Change 1d",
                        f"Calc: {calculated_pct:.4f}%, Stored: {stored_pct:.4f}%",
                    )
                    all_accurate = False
                else:
                    self.log_pass(
                        "Pct Change 1d",
                        f"Calc: {calculated_pct:.4f}%, Stored: {stored_pct:.4f}%",
                    )

        # Verify volume SMA 20
        if len(df) >= 20:
            calculated_vol_sma = df["volume"].astype(float).iloc[-20:].mean()
            stored_vol_sma = (
                float(stored_metrics["volume_sma_20"])
                if stored_metrics["volume_sma_20"]
                else None
            )

            if stored_vol_sma:
                pct_diff = (
                    abs(calculated_vol_sma - stored_vol_sma) / stored_vol_sma * 100
                )
                if pct_diff > 1.0:
                    self.log_fail(
                        "Volume SMA 20",
                        f"Calc: {calculated_vol_sma:,.0f}, Stored: {stored_vol_sma:,.0f}",
                    )
                    all_accurate = False
                else:
                    self.log_pass(
                        "Volume SMA 20",
                        f"Calc: {calculated_vol_sma:,.0f}, Stored: {stored_vol_sma:,.0f}",
                    )

        return all_accurate

    def check_rs_calculations(self) -> bool:
        """Verify relative strength calculations."""
        print("\n[4.3] Relative Strength Accuracy")
        print("-" * 50)

        all_accurate = True

        # Get SPY return for comparison
        spy_data = DatabaseConnection.execute_query("""
            SELECT date, close
            FROM index_prices
            WHERE symbol = 'SPY'
            ORDER BY date DESC
            LIMIT 70
            """)

        spy_df = pd.DataFrame(spy_data).sort_values("date")

        if len(spy_df) < 63:
            self.log_warn("SPY Data", "Insufficient data for RS calculation")
            return True

        # Calculate 3-month SPY return
        spy_old = float(spy_df["close"].iloc[-64])
        spy_new = float(spy_df["close"].iloc[-1])
        spy_return_3m = ((spy_new / spy_old) - 1) * 100

        self.log_pass("SPY 3M Return", f"{spy_return_3m:.2f}%")

        # Check a sample stock's RS
        sample = DatabaseConnection.execute_one("""
            SELECT s.symbol, dm.rs_3m, dm.date
            FROM daily_metrics dm
            JOIN stocks s ON dm.stock_id = s.id
            WHERE dm.rs_3m IS NOT NULL
            ORDER BY dm.date DESC, dm.rs_rank_composite DESC
            LIMIT 1
            """)

        if sample:
            # Get stock's return
            stock_prices = DatabaseConnection.execute_query(
                """
                SELECT dp.date, dp.adjusted_close
                FROM daily_prices dp
                JOIN stocks s ON dp.stock_id = s.id
                WHERE s.symbol = %s
                ORDER BY dp.date DESC
                LIMIT 70
                """,
                (sample["symbol"],),
            )

            stock_df = pd.DataFrame(stock_prices).sort_values("date")

            if len(stock_df) >= 64:
                stock_old = float(stock_df["adjusted_close"].iloc[-64])
                stock_new = float(stock_df["adjusted_close"].iloc[-1])
                stock_return_3m = ((stock_new / stock_old) - 1) * 100

                calculated_rs = stock_return_3m - spy_return_3m
                stored_rs = float(sample["rs_3m"])

                diff = abs(calculated_rs - stored_rs)
                if diff > 1.0:
                    self.log_warn(
                        f"{sample['symbol']} RS 3M",
                        f"Calc: {calculated_rs:.2f}, Stored: {stored_rs:.2f} (diff: {diff:.2f})",
                    )
                else:
                    self.log_pass(
                        f"{sample['symbol']} RS 3M",
                        f"Calc: {calculated_rs:.2f}, Stored: {stored_rs:.2f}",
                    )

        # Check RS rank distribution
        rank_dist = DatabaseConnection.execute_one("""
            SELECT 
                MIN(rs_rank_composite) as min_rank,
                MAX(rs_rank_composite) as max_rank,
                AVG(rs_rank_composite) as avg_rank,
                COUNT(*) as count
            FROM daily_metrics
            WHERE date = (SELECT MAX(date) FROM daily_metrics)
              AND rs_rank_composite IS NOT NULL
            """)

        if rank_dist:
            if rank_dist["min_rank"] >= 0 and rank_dist["max_rank"] <= 100:
                self.log_pass(
                    "RS Rank Range",
                    f"Min: {rank_dist['min_rank']}, Max: {rank_dist['max_rank']}, Avg: {rank_dist['avg_rank']:.1f}",
                )
            else:
                self.log_fail(
                    "RS Rank Range",
                    f"Invalid range: {rank_dist['min_rank']} to {rank_dist['max_rank']}",
                )
                all_accurate = False

        return all_accurate

    # =========================================================================
    # 5. SCREENER VALIDATION
    # =========================================================================

    def check_episodic_pivot_logic(self) -> bool:
        """Verify episodic pivot detection criteria."""
        print("\n[5.1] Episodic Pivot Validation")
        print("-" * 50)

        all_valid = True

        # Get recent pivots
        pivots = DatabaseConnection.execute_query("""
            SELECT 
                s.symbol, ep.date, ep.gap_percent, ep.volume_ratio,
                ep.dollar_volume, ep.close_in_range, ep.rs_rank_at_gap,
                ep.pct_from_52w_high
            FROM episodic_pivots ep
            JOIN stocks s ON ep.stock_id = s.id
            ORDER BY ep.date DESC
            LIMIT 10
            """)

        if not pivots:
            self.log_warn("Episodic Pivots", "No pivots in database")
            return True

        config = EPISODIC_PIVOT_CONFIG
        violations = []

        for pivot in pivots:
            issues = []

            if float(pivot["gap_percent"]) < config["min_gap_percent"]:
                issues.append(
                    f"gap {pivot['gap_percent']:.1f}% < {config['min_gap_percent']}%"
                )

            if float(pivot["volume_ratio"]) < config["min_volume_ratio"]:
                issues.append(
                    f"vol ratio {pivot['volume_ratio']:.1f}x < {config['min_volume_ratio']}x"
                )

            if (
                pivot["dollar_volume"]
                and int(pivot["dollar_volume"]) < config["min_dollar_volume"]
            ):
                issues.append(
                    f"$ vol ${pivot['dollar_volume']:,} < ${config['min_dollar_volume']:,}"
                )

            if (
                pivot["rs_rank_at_gap"]
                and int(pivot["rs_rank_at_gap"]) < config["min_rs_rank"]
            ):
                issues.append(f"RS {pivot['rs_rank_at_gap']} < {config['min_rs_rank']}")

            if issues:
                violations.append((pivot["symbol"], pivot["date"], issues))

        if violations:
            self.log_warn(
                "Criteria Violations", f"{len(violations)} pivots have issues"
            )
            for symbol, dt, issues in violations[:3]:
                print(f"      {symbol} ({dt}): {', '.join(issues)}")
            all_valid = False
        else:
            self.log_pass(
                "Criteria Check", f"All {len(pivots)} recent pivots meet criteria"
            )

        return all_valid

    def check_htf_logic(self) -> bool:
        """Verify HTF detection criteria."""
        print("\n[5.2] High Tight Flag Validation")
        print("-" * 50)

        all_valid = True

        # Get recent HTF setups
        htfs = DatabaseConnection.execute_query("""
            SELECT 
                s.symbol, htf.flag_start_date, htf.pole_gain_percent,
                htf.pole_days, htf.flag_depth_percent, htf.flag_days,
                htf.status
            FROM high_tight_flags htf
            JOIN stocks s ON htf.stock_id = s.id
            ORDER BY htf.flag_start_date DESC
            LIMIT 10
            """)

        if not htfs:
            self.log_warn("High Tight Flags", "No HTFs in database")
            return True

        config = HTF_CONFIG
        violations = []

        for htf in htfs:
            issues = []

            if float(htf["pole_gain_percent"]) < config["min_pole_gain"]:
                issues.append(
                    f"pole {htf['pole_gain_percent']:.1f}% < {config['min_pole_gain']}%"
                )

            if float(htf["flag_depth_percent"]) > config["max_flag_depth"]:
                issues.append(
                    f"depth {htf['flag_depth_percent']:.1f}% > {config['max_flag_depth']}%"
                )

            if int(htf["flag_days"]) < config["min_flag_days"]:
                issues.append(
                    f"flag days {htf['flag_days']} < {config['min_flag_days']}"
                )

            if int(htf["flag_days"]) > config["max_flag_days"]:
                issues.append(
                    f"flag days {htf['flag_days']} > {config['max_flag_days']}"
                )

            if issues:
                violations.append((htf["symbol"], htf["flag_start_date"], issues))

        if violations:
            self.log_warn("Criteria Violations", f"{len(violations)} HTFs have issues")
            for symbol, dt, issues in violations[:3]:
                print(f"      {symbol} ({dt}): {', '.join(issues)}")
            all_valid = False
        else:
            self.log_pass(
                "Criteria Check", f"All {len(htfs)} recent HTFs meet criteria"
            )

        # Check for ideal HTFs
        ideal_count = DatabaseConnection.execute_one(
            "SELECT COUNT(*) as count FROM high_tight_flags WHERE pole_gain_percent >= 100"
        )

        self.log_pass("Ideal HTFs (100%+)", f"{ideal_count['count']} found")

        return all_valid

    # =========================================================================
    # RUN ALL DIAGNOSTICS
    # =========================================================================

    def run_quick(self) -> bool:
        """Run quick connectivity checks only."""
        print("\n" + "=" * 70)
        print("QTS QUICK DIAGNOSTICS")
        print("=" * 70)

        self.check_nasdaq_ftp()
        self.check_yahoo_finance()
        self.check_database_connection()

        return self.print_summary()

    def run_standard(self) -> bool:
        """Run standard diagnostic suite."""
        print("\n" + "=" * 70)
        print("QTS STANDARD DIAGNOSTICS")
        print("=" * 70)

        # External connectivity
        print("\n" + "=" * 70)
        print("1. EXTERNAL DATA SOURCES")
        print("=" * 70)
        self.check_nasdaq_ftp()
        self.check_yahoo_finance()

        # Database
        print("\n" + "=" * 70)
        print("2. DATABASE")
        print("=" * 70)
        self.check_database_connection()
        self.check_table_existence()
        self.check_table_relationships()

        # Data freshness
        print("\n" + "=" * 70)
        print("3. DATA FRESHNESS & COMPLETENESS")
        print("=" * 70)
        self.check_data_freshness()
        self.check_data_completeness()

        # Screener validation
        print("\n" + "=" * 70)
        print("5. SCREENER VALIDATION")
        print("=" * 70)
        self.check_episodic_pivot_logic()
        self.check_htf_logic()

        return self.print_summary()

    def run_deep(self, av_api_key: str = None) -> bool:
        """Run full diagnostic suite including accuracy checks."""
        print("\n" + "=" * 70)
        print("QTS DEEP DIAGNOSTICS")
        print("=" * 70)

        # Run standard checks first
        # External connectivity
        print("\n" + "=" * 70)
        print("1. EXTERNAL DATA SOURCES")
        print("=" * 70)
        self.check_nasdaq_ftp()
        self.check_yahoo_finance()
        self.check_yahoo_rate_limits()

        # Database
        print("\n" + "=" * 70)
        print("2. DATABASE")
        print("=" * 70)
        self.check_database_connection()
        self.check_table_existence()
        self.check_table_relationships()

        # Data freshness
        print("\n" + "=" * 70)
        print("3. DATA FRESHNESS & COMPLETENESS")
        print("=" * 70)
        self.check_data_freshness()
        self.check_data_completeness()

        # Accuracy checks
        print("\n" + "=" * 70)
        print("4. DATA ACCURACY")
        print("=" * 70)
        self.check_price_accuracy()
        self.check_metric_calculations()
        self.check_rs_calculations()
        self.check_price_accuracy_alphavantage(av_api_key)

        # Screener validation
        print("\n" + "=" * 70)
        print("5. SCREENER VALIDATION")
        print("=" * 70)
        self.check_episodic_pivot_logic()
        self.check_htf_logic()

        return self.print_summary()

    def print_summary(self) -> bool:
        """Print summary of all results."""
        print("\n" + "=" * 70)
        print("DIAGNOSTIC SUMMARY")
        print("=" * 70)

        total_tests = (
            len(self.results["passed"])
            + len(self.results["failed"])
            + len(self.results["warnings"])
        )

        print(f"\n  ✓ Passed:   {len(self.results['passed'])}")
        print(f"  ✗ Failed:   {len(self.results['failed'])}")
        print(f"  ⚠ Warnings: {len(self.results['warnings'])}")
        print(f"  ─────────────")
        print(f"  Total:      {total_tests}")

        if self.results["failed"]:
            print("\n  FAILURES:")
            for name, details in self.results["failed"]:
                print(f"    • {name}: {details}")

        if self.results["warnings"]:
            print("\n  WARNINGS:")
            for name, details in self.results["warnings"][:5]:
                print(f"    • {name}: {details}")
            if len(self.results["warnings"]) > 5:
                print(f"    ... and {len(self.results['warnings']) - 5} more")

        print("\n" + "=" * 70)

        if self.results["failed"]:
            print("STATUS: FAILED - Some checks did not pass")
            return False
        elif self.results["warnings"]:
            print("STATUS: PASSED WITH WARNINGS")
            return True
        else:
            print("STATUS: ALL CHECKS PASSED")
            return True

    # Add to scripts/diagnostics.py - new method in DataDiagnostics class

    def check_price_accuracy_alphavantage(self, api_key: str = None) -> bool:
        """
        Validate prices against Alpha Vantage (independent source).

        Args:
            api_key: Alpha Vantage API key (or set ALPHAVANTAGE_API_KEY env var)
        """
        print("\n[4.4] Price Validation vs Alpha Vantage")
        print("-" * 50)

        import os

        api_key = api_key or os.getenv("ALPHAVANTAGE_API_KEY")

        if not api_key:
            self.log_warn(
                "Alpha Vantage",
                "No API key provided. Set ALPHAVANTAGE_API_KEY or pass --av-key",
            )
            return True

        test_symbols = ["AAPL", "MSFT", "SPY"]
        all_accurate = True

        for symbol in test_symbols:
            try:
                # Fetch from Alpha Vantage
                url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
                response = requests.get(url, timeout=10)
                data = response.json()

                if "Global Quote" not in data or not data["Global Quote"]:
                    self.log_warn(f"{symbol} (AV)", "No data returned (rate limit?)")
                    continue

                quote = data["Global Quote"]
                av_price = float(quote.get("05. price", 0))
                av_date = quote.get("07. latest trading day", "unknown")

                if av_price == 0:
                    self.log_warn(f"{symbol} (AV)", "Zero price returned")
                    continue

                # Get from our database
                if symbol == "SPY":
                    db_data = DatabaseConnection.execute_one(
                        "SELECT close, date FROM index_prices WHERE symbol = %s ORDER BY date DESC LIMIT 1",
                        (symbol,),
                    )
                else:
                    db_data = DatabaseConnection.execute_one(
                        """
                        SELECT dp.close, dp.date 
                        FROM daily_prices dp
                        JOIN stocks s ON dp.stock_id = s.id
                        WHERE s.symbol = %s 
                        ORDER BY dp.date DESC LIMIT 1
                        """,
                        (symbol,),
                    )

                if not db_data:
                    self.log_warn(f"{symbol}", "Not in database")
                    continue

                db_price = float(db_data["close"])
                db_date = str(db_data["date"])

                # Compare (allow for different dates - just check price is reasonable)
                pct_diff = abs(db_price - av_price) / av_price * 100

                if pct_diff > 5.0:  # More than 5% difference is suspicious
                    self.log_fail(
                        f"{symbol}",
                        f"DB: ${db_price:.2f} ({db_date}), AV: ${av_price:.2f} ({av_date}) - {pct_diff:.1f}% diff",
                    )
                    all_accurate = False
                elif pct_diff > 2.0:
                    self.log_warn(
                        f"{symbol}",
                        f"DB: ${db_price:.2f} ({db_date}), AV: ${av_price:.2f} ({av_date}) - {pct_diff:.1f}% diff",
                    )
                else:
                    self.log_pass(
                        f"{symbol}",
                        f"DB: ${db_price:.2f}, AV: ${av_price:.2f} ({pct_diff:.1f}% diff)",
                    )

                # Rate limit: Alpha Vantage free tier = 5 calls/min
                import time

                time.sleep(12)  # Wait between calls

            except Exception as e:
                self.log_warn(f"{symbol} (AV)", str(e))

        return all_accurate


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="QTS Data Diagnostics")
    parser.add_argument(
        "--quick", action="store_true", help="Quick connectivity check only"
    )
    parser.add_argument(
        "--deep", action="store_true", help="Full diagnostics including accuracy checks"
    )
    parser.add_argument("--av-key", type=str, help="Alpha Vantage API key")
    args = parser.parse_args()

    diag = DataDiagnostics()

    if args.quick:
        success = diag.run_quick()
    elif args.deep:
        success = diag.run_deep(av_api_key=args.av_key)
    else:
        success = diag.run_standard()

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
