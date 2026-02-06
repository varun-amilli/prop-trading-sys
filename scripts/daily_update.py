# ~/Documents/PycharmProjects/QTS/scripts/daily_update.py

"""
Daily Update Script for QTS.

Run this after market close (4 PM ET) to:
1. Update price data for all stocks
2. Calculate metrics for the new day
3. Scan for new episodic pivots
4. Update HTF setups
5. Update pivot/HTF status

Usage:
    python scripts/daily_update.py

Recommended: Set up a cron job to run at 5 PM ET on weekdays:
    0 17 * * 1-5 cd /path/to/QTS && /path/to/venv/bin/python scripts/daily_update.py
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
import logging
from datetime import datetime, date, timedelta
import time

from database.connection import DatabaseConnection
from data.ingest import PriceIngestor
from indicators.calculator import MetricsCalculator
from screeners.episodic_pivot import EpisodicPivotScreener
from screeners.high_tight_flag import HighTightFlagScreener

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(PROJECT_ROOT / "logs" / f"daily_update_{date.today()}.log"),
    ],
)

logger = logging.getLogger(__name__)


def ensure_log_directory():
    """Create logs directory if it doesn't exist."""
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)


def log_update_status(update_type: str, status: str, details: str = None):
    """Log update status to database."""
    try:
        with DatabaseConnection.get_cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO data_updates (update_type, started_at, completed_at, status, error_message)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (update_type, datetime.now(), datetime.now(), status, details),
            )
    except Exception as e:
        logger.warning(f"Failed to log update status: {e}")


def run_daily_update():
    """
    Execute the full daily update pipeline.

    Returns:
        Dict with summary of all updates
    """
    logger.info("=" * 70)
    logger.info("QTS DAILY UPDATE")
    logger.info(f"Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)

    start_time = time.time()
    results = {}
    today = date.today()

    try:
        # =====================================================================
        # STEP 1: Update Price Data
        # =====================================================================
        logger.info("\n" + "=" * 70)
        logger.info("STEP 1: Updating Price Data")
        logger.info("=" * 70)

        ingestor = PriceIngestor()
        price_stats = ingestor.update_daily_prices()
        results["prices"] = price_stats

        logger.info(f"  Updated: {price_stats['updated']} stocks")
        logger.info(f"  New rows: {price_stats['total_rows']}")

        # =====================================================================
        # STEP 2: Calculate Metrics
        # =====================================================================
        logger.info("\n" + "=" * 70)
        logger.info("STEP 2: Calculating Metrics")
        logger.info("=" * 70)

        calculator = MetricsCalculator()

        # Get the most recent date with price data
        result = DatabaseConnection.execute_one(
            "SELECT MAX(date) as last_date FROM daily_prices"
        )
        latest_date = result["last_date"]

        if latest_date:
            metric_stats = calculator.calculate_all_metrics(latest_date)
            calculator.calculate_rs_ranks(latest_date)
            results["metrics"] = metric_stats
            logger.info(f"  Calculated metrics for {metric_stats['successful']} stocks")
        else:
            logger.warning("  No price data available for metrics calculation")
            results["metrics"] = {"successful": 0}

        # =====================================================================
        # STEP 3: Scan for Episodic Pivots
        # =====================================================================
        logger.info("\n" + "=" * 70)
        logger.info("STEP 3: Scanning for Episodic Pivots")
        logger.info("=" * 70)

        ep_screener = EpisodicPivotScreener()

        if latest_date:
            new_pivots = ep_screener.scan_for_pivots(latest_date)
            results["new_pivots"] = len(new_pivots)
            logger.info(f"  Found {len(new_pivots)} new pivots")

            # Update status of existing pivots
            pivot_status = ep_screener.update_pivot_status(latest_date)
            results["pivot_status"] = pivot_status
            logger.info(
                f"  Pivot status: {pivot_status['triggered']} triggered, "
                f"{pivot_status['invalidated']} invalidated, "
                f"{pivot_status['still_valid']} active"
            )
        else:
            results["new_pivots"] = 0
            results["pivot_status"] = {}

        # =====================================================================
        # STEP 4: Scan for High Tight Flags
        # =====================================================================
        logger.info("\n" + "=" * 70)
        logger.info("STEP 4: Scanning for High Tight Flags")
        logger.info("=" * 70)

        htf_screener = HighTightFlagScreener()

        if latest_date:
            htf_setups = htf_screener.scan_for_htf(latest_date)
            results["htf_setups"] = len(htf_setups)
            logger.info(f"  Found {len(htf_setups)} HTF setups")

            # Update status of existing HTFs
            htf_status = htf_screener.update_setup_status(latest_date)
            results["htf_status"] = htf_status
            logger.info(
                f"  HTF status: {htf_status['triggered']} triggered, "
                f"{htf_status['failed']} failed, "
                f"{htf_status['still_active']} active"
            )
        else:
            results["htf_setups"] = 0
            results["htf_status"] = {}

        # =====================================================================
        # SUMMARY
        # =====================================================================
        elapsed = time.time() - start_time

        logger.info("\n" + "=" * 70)
        logger.info("DAILY UPDATE COMPLETE")
        logger.info("=" * 70)
        logger.info(f"  Total time: {elapsed:.1f} seconds")
        logger.info(f"  Prices updated: {results['prices']['updated']}")
        logger.info(f"  Metrics calculated: {results['metrics']['successful']}")
        logger.info(f"  New pivots: {results['new_pivots']}")
        logger.info(f"  HTF setups: {results['htf_setups']}")
        logger.info("=" * 70)

        log_update_status("daily_update", "success", f"Completed in {elapsed:.1f}s")

        return results

    except Exception as e:
        logger.error(f"Daily update failed: {e}", exc_info=True)
        log_update_status("daily_update", "failed", str(e))
        raise


def print_active_setups():
    """Print summary of active setups after update."""

    logger.info("\n" + "=" * 70)
    logger.info("ACTIVE SETUPS SUMMARY")
    logger.info("=" * 70)

    # Active Episodic Pivots
    ep_screener = EpisodicPivotScreener()
    active_pivots = ep_screener.get_active_setups()

    logger.info(f"\nActive Episodic Pivots: {len(active_pivots)}")
    if len(active_pivots) > 0:
        for _, row in active_pivots.head(10).iterrows():
            logger.info(
                f"  {row['symbol']:6} Gap: {row['gap_percent']:5.1f}%  "
                f"Days: {row['days_since_pivot']}  "
                f"From Breakout: {row['pct_from_pivot']:+5.1f}%"
            )
        if len(active_pivots) > 10:
            logger.info(f"  ... and {len(active_pivots) - 10} more")

    # Active HTF Setups
    htf_screener = HighTightFlagScreener()
    active_htf = htf_screener.get_active_setups()

    # Filter for ideal setups (100%+ pole)
    if len(active_htf) > 0:
        ideal_htf = active_htf[active_htf["pole_gain_percent"] >= 100]
        other_htf = active_htf[active_htf["pole_gain_percent"] < 100]

        logger.info(f"\nIdeal HTF Setups (100%+ pole): {len(ideal_htf)}")
        for _, row in ideal_htf.head(10).iterrows():
            logger.info(
                f"  {row['symbol']:6} Pole: +{row['pole_gain_percent']:5.1f}%  "
                f"Depth: {row['flag_depth_percent']:4.1f}%  "
                f"Breakout: ${row['breakout_level']:.2f}"
            )

        logger.info(f"\nOther HTF Setups (30-100% pole): {len(other_htf)}")
        for _, row in other_htf.head(5).iterrows():
            logger.info(
                f"  {row['symbol']:6} Pole: +{row['pole_gain_percent']:5.1f}%  "
                f"Depth: {row['flag_depth_percent']:4.1f}%  "
                f"Breakout: ${row['breakout_level']:.2f}"
            )
        if len(other_htf) > 5:
            logger.info(f"  ... and {len(other_htf) - 5} more")


def main():
    """Main entry point."""
    ensure_log_directory()

    try:
        results = run_daily_update()
        print_active_setups()
        return 0
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
