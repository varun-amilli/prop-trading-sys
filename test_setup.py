# ~/Documents/PycharmProjects/QTS/test_setup.py

"""
QTS Setup Verification Script

Runs a series of tests to verify the development environment is properly
configured. Tests include:
1. Database connectivity
2. Schema verification (all tables exist)
3. yfinance data access
4. Python package imports

Run this after initial setup to ensure everything is working:
    python test_setup.py

All tests should pass before proceeding with data ingestion.
"""

import sys
from pathlib import Path

# Ensure project root is in Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import logging

# Configure logging before imports that use it
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


def test_database_connection() -> bool:
    """Test PostgreSQL connectivity."""
    print("\n[TEST 1] Database Connection")
    print("-" * 40)

    try:
        from database.connection import test_connection

        if test_connection():
            print("  ✓ Successfully connected to PostgreSQL")
            return True
        else:
            print("  ✗ Connection test returned False")
            return False

    except Exception as e:
        print(f"  ✗ Connection failed: {e}")
        return False


def test_schema_tables() -> bool:
    """Verify all required tables exist in the database."""
    print("\n[TEST 2] Schema Verification")
    print("-" * 40)

    # All tables that should exist after running schema.sql
    required_tables = [
        "stocks",
        "daily_prices",
        "daily_metrics",
        "episodic_pivots",
        "high_tight_flags",
        "index_prices",
        "market_regime",
        "watchlist",
        "data_updates",
    ]

    try:
        from database.connection import DatabaseConnection

        all_exist = True
        for table in required_tables:
            exists = DatabaseConnection.table_exists(table)
            status = "✓" if exists else "✗"
            print(f"  {status} {table}")
            if not exists:
                all_exist = False

        return all_exist

    except Exception as e:
        print(f"  ✗ Schema check failed: {e}")
        return False


def test_yfinance() -> bool:
    """Test yfinance can fetch market data."""
    print("\n[TEST 3] Yahoo Finance Data Access")
    print("-" * 40)

    try:
        import yfinance as yf

        # Try to fetch a few days of SPY data
        spy = yf.Ticker("SPY")
        hist = spy.history(period="5d")

        if len(hist) > 0:
            latest_close = hist["Close"].iloc[-1]
            latest_date = hist.index[-1].strftime("%Y-%m-%d")
            print(f"  ✓ yfinance working")
            print(f"    Retrieved {len(hist)} days of SPY data")
            print(f"    Latest: ${latest_close:.2f} on {latest_date}")
            return True
        else:
            print("  ✗ yfinance returned empty data")
            return False

    except Exception as e:
        print(f"  ✗ yfinance test failed: {e}")
        return False


def test_imports() -> bool:
    """Verify all required packages can be imported."""
    print("\n[TEST 4] Package Imports")
    print("-" * 40)

    packages = [
        ("pandas", "pd"),
        ("numpy", "np"),
        ("sqlalchemy", None),
        ("psycopg2", None),
        ("scipy", None),
        ("yfinance", "yf"),
    ]

    all_imported = True
    for package, alias in packages:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError as e:
            print(f"  ✗ {package}: {e}")
            all_imported = False

    return all_imported


def test_config() -> bool:
    """Verify configuration loads correctly."""
    print("\n[TEST 5] Configuration")
    print("-" * 40)

    try:
        from config.settings import (
            DB_CONFIG,
            UNIVERSE_CONFIG,
            EPISODIC_PIVOT_CONFIG,
            get_db_url,
        )

        print(f"  ✓ DB Host: {DB_CONFIG['host']}")
        print(f"  ✓ DB Name: {DB_CONFIG['database']}")
        print(f"  ✓ DB User: {DB_CONFIG['user']}")
        print(f"  ✓ Universe Exchange: {UNIVERSE_CONFIG['exchange']}")
        print(f"  ✓ Min EP Gap: {EPISODIC_PIVOT_CONFIG['min_gap_percent']}%")

        # Verify we can build a connection URL
        url = get_db_url()
        print(f"  ✓ Connection URL format valid")

        return True

    except Exception as e:
        print(f"  ✗ Configuration error: {e}")
        return False


def main():
    """Run all setup tests and report results."""
    print("=" * 60)
    print("QTS - SETUP VERIFICATION")
    print("=" * 60)

    results = {
        "Database Connection": test_database_connection(),
        "Schema Tables": test_schema_tables(),
        "Yahoo Finance": test_yfinance(),
        "Package Imports": test_imports(),
        "Configuration": test_config(),
    }

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    all_passed = True
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {test_name}")
        if not passed:
            all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("All tests passed! Ready to proceed with data ingestion.")
    else:
        print("Some tests failed. Please fix the issues above before continuing.")
    print("=" * 60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
