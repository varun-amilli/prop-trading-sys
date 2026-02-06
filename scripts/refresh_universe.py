# ~/Documents/PycharmProjects/QTS/scripts/refresh_universe.py

"""
Script to refresh the stock universe.

This fetches all NASDAQ symbols, filters by our criteria,
and syncs to the database.

Usage:
    python scripts/refresh_universe.py

Runtime: ~80-90 minutes (fetching data for ~4000 stocks)
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

from data.universe import UniverseManager


def main():
    print("=" * 60)
    print("QTS Universe Refresh")
    print("=" * 60)
    print("\nThis will take 80-90 minutes. Progress will be logged.\n")

    manager = UniverseManager()
    stats = manager.refresh_universe()

    print("\n" + "=" * 60)
    print("REFRESH COMPLETE")
    print("=" * 60)
    print(f"  New stocks added:    {stats['inserted']}")
    print(f"  Existing updated:    {stats['updated']}")
    print(f"  Stocks deactivated:  {stats['deactivated']}")
    print(f"  Total active stocks: {stats['active_count']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
