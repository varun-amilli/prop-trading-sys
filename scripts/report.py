# ~/Documents/PycharmProjects/QTS/scripts/report.py

"""
QTS Daily Report Generator.

Generates a summary report of current market conditions, active setups,
and recent performance.

Usage:
    python scripts/report.py           # Terminal output
    python scripts/report.py --html    # Generate HTML dashboard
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
from typing import Dict, List, Optional

import pandas as pd

from database.connection import DatabaseConnection
from screeners.episodic_pivot import EpisodicPivotScreener
from screeners.high_tight_flag import HighTightFlagScreener

logging.basicConfig(level=logging.WARNING)  # Suppress info logs for clean output


class ReportGenerator:
    """
    Generates trading reports and dashboards.

    Provides:
    - Market overview (SPY/QQQ status)
    - Active setup summaries
    - RS leader lists
    - Recent pivot/HTF performance
    """

    def __init__(self):
        """Initialize the report generator."""
        self.ep_screener = EpisodicPivotScreener()
        self.htf_screener = HighTightFlagScreener()

    def get_latest_date(self) -> date:
        """Get the most recent date with data."""
        result = DatabaseConnection.execute_one(
            "SELECT MAX(date) as last_date FROM daily_metrics"
        )
        return result["last_date"]

    def get_market_overview(self) -> Dict:
        """
        Get current market conditions.

        Returns:
            Dict with SPY/QQQ prices and MA status
        """
        latest_date = self.get_latest_date()

        # Get SPY data
        spy = DatabaseConnection.execute_one("""
            SELECT 
                ip.close,
                ip.close - LAG(ip.close) OVER (ORDER BY ip.date) as change
            FROM index_prices ip
            WHERE ip.symbol = 'SPY'
            ORDER BY ip.date DESC
            LIMIT 1
            """)

        # Get QQQ data
        qqq = DatabaseConnection.execute_one("""
            SELECT 
                ip.close,
                ip.close - LAG(ip.close) OVER (ORDER BY ip.date) as change
            FROM index_prices ip
            WHERE ip.symbol = 'QQQ'
            ORDER BY ip.date DESC
            LIMIT 1
            """)

        # Calculate SMAs for SPY
        spy_sma = DatabaseConnection.execute_one("""
            WITH recent AS (
                SELECT close, date,
                    ROW_NUMBER() OVER (ORDER BY date DESC) as rn
                FROM index_prices
                WHERE symbol = 'SPY'
            )
            SELECT 
                (SELECT AVG(close) FROM recent WHERE rn <= 20) as sma_20,
                (SELECT AVG(close) FROM recent WHERE rn <= 50) as sma_50,
                (SELECT AVG(close) FROM recent WHERE rn <= 200) as sma_200,
                (SELECT close FROM recent WHERE rn = 1) as current_close
            """)

        # Determine market regime
        if spy_sma:
            current = float(spy_sma["current_close"]) if spy_sma["current_close"] else 0
            sma_20 = float(spy_sma["sma_20"]) if spy_sma["sma_20"] else 0
            sma_50 = float(spy_sma["sma_50"]) if spy_sma["sma_50"] else 0
            sma_200 = float(spy_sma["sma_200"]) if spy_sma["sma_200"] else 0

            above_20 = current > sma_20
            above_50 = current > sma_50
            above_200 = current > sma_200

            if above_20 and above_50 and above_200:
                regime = "RISK ON 🟢"
            elif above_50 and above_200:
                regime = "CAUTIOUS 🟡"
            elif above_200:
                regime = "NEUTRAL 🟡"
            else:
                regime = "RISK OFF 🔴"
        else:
            regime = "UNKNOWN"
            above_20 = above_50 = above_200 = None

        return {
            "date": latest_date,
            "spy_close": float(spy["close"]) if spy else None,
            "qqq_close": float(qqq["close"]) if qqq else None,
            "regime": regime,
            "spy_above_20sma": above_20,
            "spy_above_50sma": above_50,
            "spy_above_200sma": above_200,
        }

    def get_rs_leaders(self, limit: int = 20) -> pd.DataFrame:
        """
        Get top relative strength stocks.

        Args:
            limit: Number of stocks to return

        Returns:
            DataFrame with RS leaders
        """
        latest_date = self.get_latest_date()

        result = DatabaseConnection.execute_query(
            """
            SELECT 
                s.symbol,
                dm.rs_rank_composite,
                dm.rs_3m,
                dm.pct_from_52w_high,
                dm.pct_from_21ema,
                dm.adr_percent_20d,
                dp.close as price
            FROM daily_metrics dm
            JOIN stocks s ON dm.stock_id = s.id
            JOIN daily_prices dp ON dm.stock_id = dp.stock_id AND dm.date = dp.date
            WHERE dm.date = %s
              AND dm.rs_rank_composite IS NOT NULL
            ORDER BY dm.rs_rank_composite DESC
            LIMIT %s
            """,
            (latest_date, limit),
        )

        return pd.DataFrame(result)

    def get_pullback_setups(self, limit: int = 20) -> pd.DataFrame:
        """
        Get high RS stocks pulling back to key EMAs.

        Looks for RS leaders (rank 80+) within 5% of 21 EMA.

        Returns:
            DataFrame with pullback candidates
        """
        latest_date = self.get_latest_date()

        result = DatabaseConnection.execute_query(
            """
            SELECT 
                s.symbol,
                dm.rs_rank_composite,
                dm.pct_from_21ema,
                dm.pct_from_52w_high,
                dm.adr_percent_20d,
                dp.close as price
            FROM daily_metrics dm
            JOIN stocks s ON dm.stock_id = s.id
            JOIN daily_prices dp ON dm.stock_id = dp.stock_id AND dm.date = dp.date
            WHERE dm.date = %s
              AND dm.rs_rank_composite >= 80
              AND dm.pct_from_21ema BETWEEN -5 AND 2
              AND dm.pct_from_52w_high >= -15
            ORDER BY dm.rs_rank_composite DESC
            LIMIT %s
            """,
            (latest_date, limit),
        )

        return pd.DataFrame(result)

    def get_new_highs(self, limit: int = 20) -> pd.DataFrame:
        """
        Get stocks making new 52-week highs with strong RS.

        Returns:
            DataFrame with new high stocks
        """
        latest_date = self.get_latest_date()

        result = DatabaseConnection.execute_query(
            """
            SELECT 
                s.symbol,
                dm.rs_rank_composite,
                dm.relative_volume_20d,
                dm.pct_change_1d,
                dp.close as price,
                dp.volume
            FROM daily_metrics dm
            JOIN stocks s ON dm.stock_id = s.id
            JOIN daily_prices dp ON dm.stock_id = dp.stock_id AND dm.date = dp.date
            WHERE dm.date = %s
              AND dm.is_52w_high = TRUE
              AND dm.rs_rank_composite >= 70
            ORDER BY dm.rs_rank_composite DESC
            LIMIT %s
            """,
            (latest_date, limit),
        )

        return pd.DataFrame(result)

    def get_volume_surges(self, limit: int = 20) -> pd.DataFrame:
        """
        Get stocks with unusual volume.

        Returns:
            DataFrame with volume surge stocks
        """
        latest_date = self.get_latest_date()

        result = DatabaseConnection.execute_query(
            """
            SELECT 
                s.symbol,
                dm.relative_volume_20d,
                dm.pct_change_1d,
                dm.rs_rank_composite,
                dm.gap_percent,
                dp.close as price
            FROM daily_metrics dm
            JOIN stocks s ON dm.stock_id = s.id
            JOIN daily_prices dp ON dm.stock_id = dp.stock_id AND dm.date = dp.date
            WHERE dm.date = %s
              AND dm.relative_volume_20d >= 2.0
              AND dm.rs_rank_composite >= 50
            ORDER BY dm.relative_volume_20d DESC
            LIMIT %s
            """,
            (latest_date, limit),
        )

        return pd.DataFrame(result)

    def get_pivot_stats(self) -> Dict:
        """Get episodic pivot statistics."""
        total = DatabaseConnection.execute_one(
            "SELECT COUNT(*) as count FROM episodic_pivots"
        )["count"]

        active = DatabaseConnection.execute_one(
            "SELECT COUNT(*) as count FROM episodic_pivots WHERE is_valid = TRUE"
        )["count"]

        recent = DatabaseConnection.execute_query("""
            SELECT s.symbol, ep.date, ep.gap_percent, ep.volume_ratio, ep.is_valid
            FROM episodic_pivots ep
            JOIN stocks s ON ep.stock_id = s.id
            ORDER BY ep.date DESC
            LIMIT 10
            """)

        return {"total": total, "active": active, "recent": recent}

    def get_htf_stats(self) -> Dict:
        """Get High Tight Flag statistics."""
        total = DatabaseConnection.execute_one(
            "SELECT COUNT(*) as count FROM high_tight_flags"
        )["count"]

        active = DatabaseConnection.execute_one(
            "SELECT COUNT(*) as count FROM high_tight_flags WHERE status = 'active'"
        )["count"]

        ideal = DatabaseConnection.execute_one("""
            SELECT COUNT(*) as count FROM high_tight_flags 
            WHERE status = 'active' AND pole_gain_percent >= 100
            """)["count"]

        return {"total": total, "active": active, "ideal": ideal}

    def print_terminal_report(self):
        """Print a formatted report to the terminal."""

        print("\n" + "=" * 70)
        print("                    QTS DAILY REPORT")
        print("=" * 70)

        # Market Overview
        market = self.get_market_overview()
        print(f"\n📅 Date: {market['date']}")
        print(f"\n{'─' * 70}")
        print("MARKET OVERVIEW")
        print(f"{'─' * 70}")
        print(f"  SPY: ${market['spy_close']:.2f}    QQQ: ${market['qqq_close']:.2f}")
        print(f"  Regime: {market['regime']}")
        print(
            f"  SPY vs 20 SMA: {'Above ✓' if market['spy_above_20sma'] else 'Below ✗'}"
        )
        print(
            f"  SPY vs 50 SMA: {'Above ✓' if market['spy_above_50sma'] else 'Below ✗'}"
        )
        print(
            f"  SPY vs 200 SMA: {'Above ✓' if market['spy_above_200sma'] else 'Below ✗'}"
        )

        # Active Setups
        print(f"\n{'─' * 70}")
        print("ACTIVE SETUPS")
        print(f"{'─' * 70}")

        pivot_stats = self.get_pivot_stats()
        htf_stats = self.get_htf_stats()

        print(f"  Episodic Pivots: {pivot_stats['active']} active")
        print(
            f"  High Tight Flags: {htf_stats['active']} active ({htf_stats['ideal']} ideal 100%+)"
        )

        # Active Episodic Pivots
        active_pivots = self.ep_screener.get_active_setups()
        if len(active_pivots) > 0:
            print(f"\n  📌 Active Episodic Pivots:")
            for _, row in active_pivots.head(5).iterrows():
                print(
                    f"     {row['symbol']:6} Gap: {row['gap_percent']:5.1f}%  "
                    f"Days: {row['days_since_pivot']:2}  "
                    f"From Trigger: {row['pct_from_pivot']:+5.1f}%"
                )

        # Active HTF Setups (Ideal only)
        active_htf = self.htf_screener.get_active_setups()
        if len(active_htf) > 0:
            ideal_htf = active_htf[active_htf["pole_gain_percent"] >= 100]
            if len(ideal_htf) > 0:
                print(f"\n  🚩 Ideal HTF Setups (100%+ pole):")
                for _, row in ideal_htf.head(5).iterrows():
                    print(
                        f"     {row['symbol']:6} Pole: +{row['pole_gain_percent']:5.1f}%  "
                        f"Depth: {row['flag_depth_percent']:4.1f}%  "
                        f"Trigger: ${row['breakout_level']:.2f}"
                    )

        # RS Leaders
        print(f"\n{'─' * 70}")
        print("RS LEADERS (Top 10)")
        print(f"{'─' * 70}")

        rs_leaders = self.get_rs_leaders(10)
        if len(rs_leaders) > 0:
            print(
                f"  {'Symbol':<8} {'RS':>4} {'3M RS':>8} {'% From High':>12} {'Price':>10}"
            )
            print(f"  {'-'*8} {'-'*4} {'-'*8} {'-'*12} {'-'*10}")
            for _, row in rs_leaders.iterrows():
                print(
                    f"  {row['symbol']:<8} {row['rs_rank_composite']:>4} "
                    f"{row['rs_3m']:>7.1f}% {row['pct_from_52w_high']:>11.1f}% "
                    f"${float(row['price']):>9.2f}"
                )

        # Pullback Setups
        pullbacks = self.get_pullback_setups(10)
        if len(pullbacks) > 0:
            print(f"\n{'─' * 70}")
            print("PULLBACK SETUPS (RS 80+, within 5% of 21 EMA)")
            print(f"{'─' * 70}")
            print(
                f"  {'Symbol':<8} {'RS':>4} {'From 21EMA':>11} {'From High':>11} {'Price':>10}"
            )
            print(f"  {'-'*8} {'-'*4} {'-'*11} {'-'*11} {'-'*10}")
            for _, row in pullbacks.iterrows():
                print(
                    f"  {row['symbol']:<8} {row['rs_rank_composite']:>4} "
                    f"{row['pct_from_21ema']:>10.1f}% {row['pct_from_52w_high']:>10.1f}% "
                    f"${float(row['price']):>9.2f}"
                )

        # New Highs
        new_highs = self.get_new_highs(10)
        if len(new_highs) > 0:
            print(f"\n{'─' * 70}")
            print("NEW 52-WEEK HIGHS (RS 70+)")
            print(f"{'─' * 70}")
            print(
                f"  {'Symbol':<8} {'RS':>4} {'RelVol':>7} {'Change':>8} {'Price':>10}"
            )
            print(f"  {'-'*8} {'-'*4} {'-'*7} {'-'*8} {'-'*10}")
            for _, row in new_highs.iterrows():
                rel_vol = (
                    float(row["relative_volume_20d"])
                    if row["relative_volume_20d"]
                    else 0
                )
                change = float(row["pct_change_1d"]) if row["pct_change_1d"] else 0
                print(
                    f"  {row['symbol']:<8} {row['rs_rank_composite']:>4} "
                    f"{rel_vol:>6.1f}x {change:>+7.1f}% "
                    f"${float(row['price']):>9.2f}"
                )

        # Volume Surges
        volume_surges = self.get_volume_surges(5)
        if len(volume_surges) > 0:
            print(f"\n{'─' * 70}")
            print("VOLUME SURGES (2x+ average)")
            print(f"{'─' * 70}")
            print(f"  {'Symbol':<8} {'RelVol':>7} {'Change':>8} {'Gap':>7} {'RS':>4}")
            print(f"  {'-'*8} {'-'*7} {'-'*8} {'-'*7} {'-'*4}")
            for _, row in volume_surges.iterrows():
                rel_vol = (
                    float(row["relative_volume_20d"])
                    if row["relative_volume_20d"]
                    else 0
                )
                change = float(row["pct_change_1d"]) if row["pct_change_1d"] else 0
                gap = float(row["gap_percent"]) if row["gap_percent"] else 0
                print(
                    f"  {row['symbol']:<8} {rel_vol:>6.1f}x {change:>+7.1f}% "
                    f"{gap:>+6.1f}% {row['rs_rank_composite']:>4}"
                )

        print("\n" + "=" * 70)
        print(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70 + "\n")

    def generate_html_report(self) -> str:
        """
        Generate an HTML dashboard.

        Returns:
            HTML string
        """
        market = self.get_market_overview()
        rs_leaders = self.get_rs_leaders(20)
        pullbacks = self.get_pullback_setups(15)
        new_highs = self.get_new_highs(15)
        active_pivots = self.ep_screener.get_active_setups()
        active_htf = self.htf_screener.get_active_setups()
        pivot_stats = self.get_pivot_stats()
        htf_stats = self.get_htf_stats()

        # Determine regime color
        if "🟢" in market["regime"]:
            regime_color = "#22c55e"
        elif "🔴" in market["regime"]:
            regime_color = "#ef4444"
        else:
            regime_color = "#eab308"

        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>QTS Dashboard - {market['date']}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #0f172a;
            color: #e2e8f0;
            padding: 20px;
        }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        h1 {{ 
            text-align: center; 
            margin-bottom: 20px;
            color: #f8fafc;
        }}
        .date {{ text-align: center; color: #94a3b8; margin-bottom: 20px; }}
        .grid {{ 
            display: grid; 
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); 
            gap: 20px; 
            margin-bottom: 20px;
        }}
        .card {{
            background: #1e293b;
            border-radius: 12px;
            padding: 20px;
            border: 1px solid #334155;
        }}
        .card h2 {{
            color: #f8fafc;
            font-size: 1.1rem;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 1px solid #334155;
        }}
        .market-stat {{
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px solid #334155;
        }}
        .market-stat:last-child {{ border-bottom: none; }}
        .regime {{
            font-size: 1.5rem;
            font-weight: bold;
            color: {regime_color};
            text-align: center;
            padding: 15px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.85rem;
        }}
        th, td {{
            padding: 8px 6px;
            text-align: left;
            border-bottom: 1px solid #334155;
        }}
        th {{ 
            color: #94a3b8; 
            font-weight: 500;
            position: sticky;
            top: 0;
            background: #1e293b;
        }}
        tr:hover {{ background: #334155; }}
        .positive {{ color: #22c55e; }}
        .negative {{ color: #ef4444; }}
        .highlight {{ background: #365314; }}
        .ideal {{ color: #fbbf24; }}
        .stat-number {{
            font-size: 2rem;
            font-weight: bold;
            color: #f8fafc;
        }}
        .stat-label {{ color: #94a3b8; font-size: 0.9rem; }}
        .stats-row {{
            display: flex;
            justify-content: space-around;
            text-align: center;
            padding: 10px 0;
        }}
        .scrollable {{
            max-height: 400px;
            overflow-y: auto;
        }}
        .footer {{
            text-align: center;
            color: #64748b;
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid #334155;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 QTS Trading Dashboard</h1>
        <p class="date">{market['date']} • Updated {datetime.now().strftime('%H:%M:%S')}</p>

        <div class="grid">
            <!-- Market Overview -->
            <div class="card">
                <h2>Market Overview</h2>
                <div class="regime">{market['regime']}</div>
                <div class="market-stat">
                    <span>SPY</span>
                    <span>${market['spy_close']:.2f}</span>
                </div>
                <div class="market-stat">
                    <span>QQQ</span>
                    <span>${market['qqq_close']:.2f}</span>
                </div>
                <div class="market-stat">
                    <span>SPY vs 20 SMA</span>
                    <span class="{'positive' if market['spy_above_20sma'] else 'negative'}">
                        {'Above ✓' if market['spy_above_20sma'] else 'Below ✗'}
                    </span>
                </div>
                <div class="market-stat">
                    <span>SPY vs 50 SMA</span>
                    <span class="{'positive' if market['spy_above_50sma'] else 'negative'}">
                        {'Above ✓' if market['spy_above_50sma'] else 'Below ✗'}
                    </span>
                </div>
                <div class="market-stat">
                    <span>SPY vs 200 SMA</span>
                    <span class="{'positive' if market['spy_above_200sma'] else 'negative'}">
                        {'Above ✓' if market['spy_above_200sma'] else 'Below ✗'}
                    </span>
                </div>
            </div>

            <!-- Active Setups -->
            <div class="card">
                <h2>Active Setups</h2>
                <div class="stats-row">
                    <div>
                        <div class="stat-number">{pivot_stats['active']}</div>
                        <div class="stat-label">Episodic Pivots</div>
                    </div>
                    <div>
                        <div class="stat-number">{htf_stats['active']}</div>
                        <div class="stat-label">HTF Setups</div>
                    </div>
                    <div>
                        <div class="stat-number ideal">{htf_stats['ideal']}</div>
                        <div class="stat-label">Ideal HTF (100%+)</div>
                    </div>
                </div>
            </div>
        </div>

        <div class="grid">
            <!-- Active Episodic Pivots -->
            <div class="card">
                <h2>📌 Active Episodic Pivots</h2>
                <div class="scrollable">
                    <table>
                        <thead>
                            <tr>
                                <th>Symbol</th>
                                <th>Gap %</th>
                                <th>Days</th>
                                <th>From Trigger</th>
                            </tr>
                        </thead>
                        <tbody>
"""

        for _, row in active_pivots.iterrows():
            pct_class = "positive" if row["pct_from_pivot"] >= 0 else "negative"
            html += f"""
                            <tr>
                                <td><strong>{row['symbol']}</strong></td>
                                <td>{row['gap_percent']:.1f}%</td>
                                <td>{row['days_since_pivot']}</td>
                                <td class="{pct_class}">{row['pct_from_pivot']:+.1f}%</td>
                            </tr>
"""

        html += """
                        </tbody>
                    </table>
                </div>
            </div>

            <!-- Active HTF Setups -->
            <div class="card">
                <h2>🚩 Active HTF Setups</h2>
                <div class="scrollable">
                    <table>
                        <thead>
                            <tr>
                                <th>Symbol</th>
                                <th>Pole %</th>
                                <th>Depth</th>
                                <th>Breakout</th>
                            </tr>
                        </thead>
                        <tbody>
"""

        for _, row in active_htf.head(20).iterrows():
            ideal_class = "ideal" if row["pole_gain_percent"] >= 100 else ""
            html += f"""
                            <tr class="{ideal_class}">
                                <td><strong>{row['symbol']}</strong></td>
                                <td>+{row['pole_gain_percent']:.1f}%</td>
                                <td>{row['flag_depth_percent']:.1f}%</td>
                                <td>${row['breakout_level']:.2f}</td>
                            </tr>
"""

        html += """
                        </tbody>
                    </table>
                </div>
            </div>
        </div>

        <div class="grid">
            <!-- RS Leaders -->
            <div class="card">
                <h2>💪 RS Leaders</h2>
                <div class="scrollable">
                    <table>
                        <thead>
                            <tr>
                                <th>Symbol</th>
                                <th>RS</th>
                                <th>3M RS</th>
                                <th>From High</th>
                                <th>Price</th>
                            </tr>
                        </thead>
                        <tbody>
"""

        for _, row in rs_leaders.iterrows():
            html += f"""
                            <tr>
                                <td><strong>{row['symbol']}</strong></td>
                                <td>{row['rs_rank_composite']}</td>
                                <td class="positive">+{row['rs_3m']:.1f}%</td>
                                <td>{row['pct_from_52w_high']:.1f}%</td>
                                <td>${float(row['price']):.2f}</td>
                            </tr>
"""

        html += """
                        </tbody>
                    </table>
                </div>
            </div>

            <!-- Pullback Setups -->
            <div class="card">
                <h2>🎯 Pullback Setups (RS 80+)</h2>
                <div class="scrollable">
                    <table>
                        <thead>
                            <tr>
                                <th>Symbol</th>
                                <th>RS</th>
                                <th>From 21EMA</th>
                                <th>From High</th>
                                <th>Price</th>
                            </tr>
                        </thead>
                        <tbody>
"""

        for _, row in pullbacks.iterrows():
            ema_class = "negative" if row["pct_from_21ema"] < 0 else "positive"
            html += f"""
                            <tr>
                                <td><strong>{row['symbol']}</strong></td>
                                <td>{row['rs_rank_composite']}</td>
                                <td class="{ema_class}">{row['pct_from_21ema']:+.1f}%</td>
                                <td>{row['pct_from_52w_high']:.1f}%</td>
                                <td>${float(row['price']):.2f}</td>
                            </tr>
"""

        html += f"""
                        </tbody>
                    </table>
                </div>
            </div>
        </div>

        <div class="footer">
            QTS - Quantitative Trading System • Report generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
</body>
</html>
"""

        return html

    def save_html_report(self, filepath: Path = None) -> Path:
        """
        Save HTML report to file.

        Args:
            filepath: Output path (default: reports/dashboard.html)

        Returns:
            Path to saved file
        """
        if filepath is None:
            reports_dir = PROJECT_ROOT / "reports"
            reports_dir.mkdir(exist_ok=True)
            filepath = reports_dir / "dashboard.html"

        html = self.generate_html_report()
        filepath.write_text(html)

        return filepath


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="QTS Report Generator")
    parser.add_argument("--html", action="store_true", help="Generate HTML dashboard")
    parser.add_argument("--output", type=str, help="Output file for HTML report")
    args = parser.parse_args()

    generator = ReportGenerator()

    if args.html:
        output_path = Path(args.output) if args.output else None
        filepath = generator.save_html_report(output_path)
        print(f"HTML dashboard saved to: {filepath}")
        print(f"Open in browser: file://{filepath.absolute()}")
    else:
        generator.print_terminal_report()


if __name__ == "__main__":
    main()
