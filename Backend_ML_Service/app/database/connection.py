"""PostgreSQL connection pool using DB_* environment variables.

Note: Python only reads team configuration from PostgreSQL (`teams` table).
n8n remains solely responsible for inserting processed emails into `emails`.
"""

import logging
from contextlib import contextmanager
from typing import Iterator, Optional

from psycopg import Connection
from psycopg_pool import ConnectionPool

from app.config import Settings

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages a lazy-friendly PostgreSQL connection pool."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pool: Optional[ConnectionPool] = None

    def open(self) -> None:
        """Initialize the connection pool without failing app startup if DB is offline."""
        if self._pool is not None:
            return
        try:
            self._pool = ConnectionPool(
                conninfo=self._settings.postgres_conninfo,
                min_size=1,
                max_size=5,
                open=True,
                timeout=2.0,
                kwargs={"connect_timeout": 2},
            )
            with self._pool.connection() as conn:
                conn.execute("SELECT 1")
            logger.info(
                "Connected to PostgreSQL database '%s' at %s:%s",
                self._settings.db_name,
                self._settings.db_host,
                self._settings.db_port,
            )
        except Exception as exc:
            logger.warning(
                "PostgreSQL connection check failed during startup (%s). "
                "ML inference remains available; DB-backed operations will retry when needed.",
                exc,
            )
            if self._pool is not None:
                self._pool.close()
                self._pool = None

    def close(self) -> None:
        """Close the PostgreSQL connection pool on shutdown."""
        if self._pool is not None:
            self._pool.close()
            self._pool = None
            logger.info("PostgreSQL connection pool closed.")

    @contextmanager
    def connection(self) -> Iterator[Connection]:
        """Yield a pooled PostgreSQL connection."""
        if self._pool is None:
            self.open()
        if self._pool is None:
            raise RuntimeError("PostgreSQL connection pool is unavailable.")
        with self._pool.connection() as conn:
            yield conn

    def check_health(self) -> str:
        """Return 'connected' if PostgreSQL answers SELECT 1, otherwise 'disconnected'."""
        try:
            with self.connection() as conn:
                conn.execute("SELECT 1")
            return "connected"
        except Exception as exc:
            logger.debug("PostgreSQL health check failed: %s", exc)
            return "disconnected"
