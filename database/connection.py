# ~/Documents/PycharmProjects/QTS/database/connection.py

"""
Database connection management for QTS.

This module provides a centralized interface for all database operations:
- Connection pooling via SQLAlchemy
- Context managers for safe session/cursor handling
- Utility functions for common query patterns
- Bulk insert operations for efficient data loading

Design Principles:
- All database access should go through this module
- Connections are pooled and reused for efficiency
- Context managers ensure proper cleanup (no connection leaks)
- Both SQLAlchemy (ORM-style) and psycopg2 (raw SQL) interfaces provided

Usage:
    # For ORM-style queries (SELECT with objects)
    from database.connection import DatabaseConnection

    with DatabaseConnection.get_session() as session:
        result = session.execute(text("SELECT * FROM stocks"))

    # For raw SQL with dict results
    with DatabaseConnection.get_cursor() as cursor:
        cursor.execute("SELECT * FROM stocks WHERE symbol = %s", ('AAPL',))
        row = cursor.fetchone()

    # For bulk inserts (fastest)
    data = [(1, '2024-01-01', 100.0), (1, '2024-01-02', 101.0)]
    DatabaseConnection.execute_many(
        "INSERT INTO daily_prices (stock_id, date, close) VALUES (%s, %s, %s)",
        data
    )
"""

# =============================================================================
# PATH SETUP - Ensure project root is in Python path
# =============================================================================
import sys
from pathlib import Path

# Add project root to path so we can import config, etc.
# This allows running the module directly: python database/connection.py
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# =============================================================================
# IMPORTS
# =============================================================================
import logging
from contextlib import contextmanager
from typing import Generator, List, Dict, Any, Optional

import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.engine import Engine

from config.settings import DB_CONFIG, get_db_url

# Module-level logger
logger = logging.getLogger(__name__)


class DatabaseConnection:
    """
    Singleton-style database connection manager.

    Provides both SQLAlchemy engine/sessions and raw psycopg2 cursors.
    Uses class-level caching to avoid creating multiple connection pools.

    Attributes:
        _engine: Cached SQLAlchemy engine (created on first use)
        _session_factory: Cached session factory (created on first use)

    Example:
        # Get a session for ORM operations
        with DatabaseConnection.get_session() as session:
            stocks = session.execute(text("SELECT * FROM stocks")).fetchall()

        # Get a cursor for raw SQL
        with DatabaseConnection.get_cursor() as cursor:
            cursor.execute("SELECT COUNT(*) FROM daily_prices")
            count = cursor.fetchone()['count']
    """

    # Class-level connection pool (shared across all instances)
    _engine: Optional[Engine] = None
    _session_factory: Optional[sessionmaker] = None

    @classmethod
    def get_engine(cls) -> Engine:
        """
        Get or create the SQLAlchemy engine (singleton pattern).

        The engine maintains a connection pool, so we only want one
        instance per application. Pool settings are tuned for a
        single-user desktop application.

        Returns:
            Engine: SQLAlchemy engine with connection pooling

        Pool Configuration:
            - pool_size=5: Maintain 5 connections ready to use
            - max_overflow=10: Allow up to 15 total during spikes
            - pool_pre_ping=True: Verify connections before use (handles timeouts)
        """
        if cls._engine is None:
            logger.info("Creating new SQLAlchemy engine")
            cls._engine = create_engine(
                get_db_url(),
                pool_size=5,  # Base pool size
                max_overflow=10,  # Additional connections allowed
                pool_pre_ping=True,  # Test connections before use
                echo=False,  # Set True to log all SQL (verbose!)
            )
        return cls._engine

    @classmethod
    def get_session_factory(cls) -> sessionmaker:
        """
        Get or create the session factory (singleton pattern).

        Sessions are the primary interface for SQLAlchemy operations.
        The factory is bound to our engine and configured for our use case.

        Returns:
            sessionmaker: Factory for creating new database sessions
        """
        if cls._session_factory is None:
            cls._session_factory = sessionmaker(
                bind=cls.get_engine(),
                expire_on_commit=False,  # Keep objects usable after commit
            )
        return cls._session_factory

    @classmethod
    @contextmanager
    def get_session(cls) -> Generator[Session, None, None]:
        """
        Context manager for database sessions with automatic cleanup.

        Provides a session that:
        - Automatically commits on successful exit
        - Automatically rolls back on exception
        - Always closes the session (returns connection to pool)

        Yields:
            Session: SQLAlchemy session for database operations

        Raises:
            Exception: Re-raises any exception after rollback

        Example:
            with DatabaseConnection.get_session() as session:
                # Insert a new stock
                session.execute(
                    text("INSERT INTO stocks (symbol) VALUES (:symbol)"),
                    {"symbol": "AAPL"}
                )
                # Commits automatically on exit
        """
        session = cls.get_session_factory()()
        try:
            yield session
            session.commit()
            logger.debug("Session committed successfully")
        except Exception as e:
            session.rollback()
            logger.error(f"Session rolled back due to error: {e}")
            raise
        finally:
            session.close()

    @classmethod
    @contextmanager
    def get_cursor(cls, dict_cursor: bool = True) -> Generator:
        """
        Context manager for raw psycopg2 cursor operations.

        Use this for:
        - Bulk insert operations (faster than ORM)
        - Complex queries that don't map to ORM
        - When you need dict-style row access

        Args:
            dict_cursor: If True, rows are returned as dicts (default).
                        If False, rows are returned as tuples.

        Yields:
            cursor: psycopg2 cursor for executing SQL

        Raises:
            Exception: Re-raises any exception after rollback

        Example:
            with DatabaseConnection.get_cursor() as cursor:
                cursor.execute("SELECT * FROM stocks WHERE symbol = %s", ('AAPL',))
                stock = cursor.fetchone()
                print(stock['company_name'])  # Dict access with dict_cursor=True
        """
        # Create a fresh connection (not from SQLAlchemy pool)
        # This is intentional - psycopg2 and SQLAlchemy shouldn't share connections
        conn = psycopg2.connect(**DB_CONFIG)
        cursor_factory = RealDictCursor if dict_cursor else None
        cursor = conn.cursor(cursor_factory=cursor_factory)

        try:
            yield cursor
            conn.commit()
            logger.debug("Cursor transaction committed")
        except Exception as e:
            conn.rollback()
            logger.error(f"Cursor transaction rolled back: {e}")
            raise
        finally:
            cursor.close()
            conn.close()

    @classmethod
    def execute_query(cls, query: str, params: tuple = None) -> List[Dict[str, Any]]:
        """
        Execute a SELECT query and return all results as a list of dicts.

        Convenience method for simple queries. For complex operations,
        use get_session() or get_cursor() context managers directly.

        Args:
            query: SQL SELECT statement (use %s for parameter placeholders)
            params: Tuple of parameter values (optional)

        Returns:
            List[Dict]: List of rows, each as a dictionary

        Example:
            # Simple query
            stocks = DatabaseConnection.execute_query("SELECT * FROM stocks")

            # Query with parameters
            prices = DatabaseConnection.execute_query(
                "SELECT * FROM daily_prices WHERE stock_id = %s AND date > %s",
                (1, '2024-01-01')
            )
        """
        with cls.get_cursor() as cursor:
            cursor.execute(query, params)
            return cursor.fetchall()

    @classmethod
    def execute_one(cls, query: str, params: tuple = None) -> Optional[Dict[str, Any]]:
        """
        Execute a SELECT query and return a single row.

        Args:
            query: SQL SELECT statement
            params: Tuple of parameter values (optional)

        Returns:
            Dict or None: Single row as dict, or None if no results

        Example:
            stock = DatabaseConnection.execute_one(
                "SELECT * FROM stocks WHERE symbol = %s",
                ('AAPL',)
            )
            if stock:
                print(f"Found: {stock['company_name']}")
        """
        with cls.get_cursor() as cursor:
            cursor.execute(query, params)
            return cursor.fetchone()

    @classmethod
    def execute_many(cls, query: str, data: List[tuple]) -> int:
        """
        Execute bulk insert/update operation.

        Uses psycopg2's executemany for batch operations. For very large
        inserts (10k+ rows), consider using execute_values() instead.

        Args:
            query: SQL INSERT/UPDATE statement with %s placeholders
            data: List of tuples, each containing values for one row

        Returns:
            int: Number of rows affected

        Example:
            data = [
                (1, '2024-01-01', 150.00, 155.00, 149.00, 154.00, 1000000),
                (1, '2024-01-02', 154.00, 158.00, 153.00, 157.00, 1200000),
            ]
            rows = DatabaseConnection.execute_many(
                '''INSERT INTO daily_prices
                   (stock_id, date, open, high, low, close, volume)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)''',
                data
            )
            print(f"Inserted {rows} rows")
        """
        with cls.get_cursor(dict_cursor=False) as cursor:
            cursor.executemany(query, data)
            return cursor.rowcount

    @classmethod
    def execute_values_insert(
        cls, table: str, columns: List[str], data: List[tuple], on_conflict: str = None
    ) -> int:
        """
        High-performance bulk insert using psycopg2's execute_values.

        This is significantly faster than execute_many for large datasets
        (10x+ faster for 10k+ rows). Uses PostgreSQL's multi-row INSERT.

        Args:
            table: Target table name
            columns: List of column names
            data: List of tuples with values
            on_conflict: Optional ON CONFLICT clause for upserts
                        e.g., "DO NOTHING" or
                        "DO UPDATE SET close = EXCLUDED.close"

        Returns:
            int: Number of rows affected

        Example:
            # Simple insert
            DatabaseConnection.execute_values_insert(
                "daily_prices",
                ["stock_id", "date", "close"],
                [(1, '2024-01-01', 150.0), (1, '2024-01-02', 151.0)]
            )

            # Upsert (insert or update on conflict)
            DatabaseConnection.execute_values_insert(
                "daily_prices",
                ["stock_id", "date", "close"],
                [(1, '2024-01-01', 150.0)],
                on_conflict="(stock_id, date) DO UPDATE SET close = EXCLUDED.close"
            )
        """
        # Build the INSERT statement
        columns_str = ", ".join(columns)
        query = f"INSERT INTO {table} ({columns_str}) VALUES %s"

        if on_conflict:
            query += f" ON CONFLICT {on_conflict}"

        with cls.get_cursor(dict_cursor=False) as cursor:
            execute_values(cursor, query, data)
            return cursor.rowcount

    @classmethod
    def table_exists(cls, table_name: str) -> bool:
        """
        Check if a table exists in the database.

        Args:
            table_name: Name of the table to check

        Returns:
            bool: True if table exists, False otherwise
        """
        result = cls.execute_one(
            """
            SELECT EXISTS (
                SELECT FROM information_schema.tables 
                WHERE table_schema = 'public' 
                AND table_name = %s
            )
            """,
            (table_name,),
        )
        return result["exists"] if result else False

    @classmethod
    def get_row_count(cls, table_name: str) -> int:
        """
        Get the number of rows in a table.

        Args:
            table_name: Name of the table

        Returns:
            int: Number of rows
        """
        result = cls.execute_one(f"SELECT COUNT(*) as count FROM {table_name}")
        return result["count"] if result else 0


def test_connection() -> bool:
    """
    Test database connectivity and basic operations.

    Performs a simple query to verify:
    - Connection can be established
    - Credentials are valid
    - Database exists and is accessible

    Returns:
        bool: True if connection successful, False otherwise

    Example:
        if test_connection():
            print("Database is ready")
        else:
            print("Check your database configuration")
    """
    try:
        with DatabaseConnection.get_cursor() as cursor:
            cursor.execute("SELECT 1 as test")
            result = cursor.fetchone()
            if result and result["test"] == 1:
                logger.info("Database connection test: SUCCESS")
                return True
            else:
                logger.error("Database connection test: Unexpected result")
                return False
    except Exception as e:
        logger.error(f"Database connection test: FAILED - {e}")
        return False


# =============================================================================
# MODULE SELF-TEST
# =============================================================================

if __name__ == "__main__":
    """
    Run basic connection tests when module is executed directly.

    Usage:
        python -m database.connection
        # or
        python database/connection.py
    """
    import sys

    # Configure logging for test output
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

    print("=" * 60)
    print("QTS Database Connection Test")
    print("=" * 60)

    # Test 1: Basic connection
    print("\n[TEST 1] Basic connection...")
    if test_connection():
        print("  ✓ Connection successful")
    else:
        print("  ✗ Connection failed")
        sys.exit(1)

    # Test 2: Check tables exist
    print("\n[TEST 2] Checking schema...")
    tables = ["stocks", "daily_prices", "daily_metrics", "index_prices"]
    all_exist = True
    for table in tables:
        exists = DatabaseConnection.table_exists(table)
        status = "✓" if exists else "✗"
        print(f"  {status} Table '{table}': {'exists' if exists else 'MISSING'}")
        if not exists:
            all_exist = False

    # Test 3: Row counts
    print("\n[TEST 3] Current row counts...")
    for table in tables:
        if DatabaseConnection.table_exists(table):
            count = DatabaseConnection.get_row_count(table)
            print(f"  {table}: {count:,} rows")

    print("\n" + "=" * 60)
    print("Connection tests complete!")
    print("=" * 60)
