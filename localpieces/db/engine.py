"""SQLite engine with WAL mode and thread-safe connections."""
from __future__ import annotations
import sqlite3
import threading
from pathlib import Path
from localpieces.config import DB_PATH


class SQLiteEngine:
    """Thread-safe SQLite engine with WAL mode.

    Each thread gets its own connection via threading.local().
    check_same_thread=True (default) so SQLite enforces thread safety.
    """

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._local = threading.local()
        self._lock = threading.Lock()
        # Set up WAL on a temporary connection, then close it
        tmp = sqlite3.connect(str(self.db_path))
        tmp.execute("PRAGMA journal_mode=WAL")
        tmp.execute("PRAGMA synchronous=NORMAL")
        tmp.close()

    def _get_connection(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(str(self.db_path))
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA busy_timeout=5000")
        return self._local.conn

    @property
    def conn(self) -> sqlite3.Connection:
        return self._get_connection()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, params)

    def executemany(self, sql: str, params_list: list) -> sqlite3.Cursor:
        return self.conn.executemany(sql, params_list)

    def fetchone(self, sql: str, params: tuple = ()):
        return self.conn.execute(sql, params).fetchone()

    def fetchall(self, sql: str, params: tuple = ()) -> list:
        return self.conn.execute(sql, params).fetchall()

    def commit(self):
        self.conn.commit()

    def close(self):
        if hasattr(self._local, "conn") and self._local.conn:
            self._local.conn.close()
            self._local.conn = None


# Singleton engine
_engine = None


def get_engine() -> SQLiteEngine:
    global _engine
    if _engine is None:
        _engine = SQLiteEngine()
    return _engine
