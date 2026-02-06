# ~/Documents/PycharmProjects/QTS/scripts/backfill_prices.py

"""
Script to backfill historical price data.

Downloads 2 years of daily OHLCV data for all stocks in the universe
plus index ETFs (SPY, QQQ).

Usage:
    python scripts/backfill_prices.py

Runtime: ~30-60 minutes for ~800 stocks
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

from data.ingest import PriceIngestor


def main():
    print("=" * 60)
    print("QTS Price Data Backfill")
    print("=" * 60)
    print("\nThis will download ~2 years of daily price data.")
    print("Estimated time: 30-60 minutes for ~800 stocks.\n")

    ingestor = PriceIngestor()

    # Step 1: Backfill index prices first (needed for RS calculations)
    print("\n[STEP 1] Backfilling index prices (SPY, QQQ)...")
    index_stats = ingestor.backfill_index_prices(days=504)

    for symbol, rows in index_stats.items():
        print(f"  {symbol}: {rows} rows")

    # Step 2: Backfill all stock prices
    print("\n[STEP 2] Backfilling stock prices...")
    stats = ingestor.backfill_all_stocks(days=504)

    print("\n" + "=" * 60)
    print("BACKFILL COMPLETE")
    print("=" * 60)
    print(f"  Stocks processed: {stats['total_stocks']}")
    print(f"  Successful:       {stats['successful']}")
    print(f"  Failed:           {stats['failed']}")
    print(f"  Total rows:       {stats['total_rows']:,}")
    print("=" * 60)


if __name__ == "__main__":
    main()
