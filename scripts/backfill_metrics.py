# ~/Documents/PycharmProjects/QTS/scripts/backfill_metrics.py

"""
Script to backfill calculated metrics.

Calculates all technical indicators for historical dates.

Usage:
    python scripts/backfill_metrics.py

Runtime: ~20-40 minutes for 2 years of data
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import logging
from datetime import date, timedelta

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

from database.connection import DatabaseConnection
from indicators.calculator import MetricsCalculator


def main():
    print("=" * 60)
    print("QTS Metrics Backfill")
    print("=" * 60)

    # Find date range from price data
    result = DatabaseConnection.execute_one(
        "SELECT MIN(date) as min_date, MAX(date) as max_date FROM daily_prices"
    )

    min_date = result["min_date"]
    max_date = result["max_date"]

    # Start from 200 days after min_date (need history for 200 SMA)
    start_date = min_date + timedelta(days=200)

    print(f"\nPrice data range: {min_date} to {max_date}")
    print(f"Metrics calculation range: {start_date} to {max_date}")
    print("\nThis will take 20-40 minutes. Progress will be logged.\n")

    calc = MetricsCalculator()
    stats = calc.backfill_metrics(start_date, max_date)

    print("\n" + "=" * 60)
    print("BACKFILL COMPLETE")
    print("=" * 60)
    print(f"  Days processed: {stats['total_days']}")
    print(f"  Successful: {stats['successful']}")
    print(f"  Failed: {stats['failed']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
