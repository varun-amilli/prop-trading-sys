# ~/Documents/PycharmProjects/QTS/scripts/backfill_pivots.py

"""
Script to backfill historical episodic pivots.

Scans all historical dates for qualifying gap-ups and tracks their outcomes.

Usage:
    python scripts/backfill_pivots.py

Runtime: ~2-5 minutes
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
from screeners.episodic_pivot import EpisodicPivotScreener


def main():
    print("=" * 60)
    print("QTS Episodic Pivot Backfill")
    print("=" * 60)

    # Find date range from metrics data (need metrics for RS rank filter)
    result = DatabaseConnection.execute_one(
        "SELECT MIN(date) as min_date, MAX(date) as max_date FROM daily_metrics"
    )

    min_date = result["min_date"]
    max_date = result["max_date"]

    # Start a few days after min to ensure we have prior day's close
    start_date = min_date + timedelta(days=1)

    print(f"\nScanning for pivots from {start_date} to {max_date}")
    print("This will take 2-5 minutes.\n")

    screener = EpisodicPivotScreener()
    stats = screener.backfill_pivots(start_date, max_date)

    # Get summary
    total_pivots = DatabaseConnection.get_row_count("episodic_pivots")
    active_count = DatabaseConnection.execute_one(
        "SELECT COUNT(*) as count FROM episodic_pivots WHERE is_valid = TRUE"
    )["count"]

    print("\n" + "=" * 60)
    print("BACKFILL COMPLETE")
    print("=" * 60)
    print(f"  Days scanned: {stats['total_days']}")
    print(f"  Total pivots found: {total_pivots}")
    print(f"  Currently active: {active_count}")
    print("=" * 60)

    # Show some recent pivots
    print("\nRecent pivots found:")
    recent = DatabaseConnection.execute_query("""
        SELECT s.symbol, ep.date, ep.gap_percent, ep.volume_ratio, ep.rs_rank_at_gap, ep.is_valid
        FROM episodic_pivots ep
        JOIN stocks s ON ep.stock_id = s.id
        ORDER BY ep.date DESC
        LIMIT 15
        """)

    if recent:
        for p in recent:
            status = "ACTIVE" if p["is_valid"] else "closed"
            print(
                f"  {p['date']} {p['symbol']:6} Gap: {p['gap_percent']:6.1f}%  Vol: {p['volume_ratio']:5.1f}x  RS: {p['rs_rank_at_gap']}  [{status}]"
            )


if __name__ == "__main__":
    main()
