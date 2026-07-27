"""
Database adapter for conversation memory.

SQLite is the default local backend. MySQL can be enabled in production by
setting DATABASE_URL, for example:
mysql+pymysql://user:password@localhost:3306/skinscope_agent
"""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import unquote, urlparse

from config import BASE_DIR, config


class DatabaseAdapter:
    """Small DB-API adapter that hides SQLite/MySQL connection differences."""

    def __init__(self, database_url: Optional[str] = None):
        self.database_url = database_url or config.database.database_url
        self.backend = self._detect_backend(self.database_url)
        self.sqlite_path = self._sqlite_path(self.database_url) if self.backend == "sqlite" else None

    @staticmethod
    def _detect_backend(database_url: str) -> str:
        scheme = urlparse(database_url).scheme.lower()
        if scheme in ("sqlite", "sqlite3"):
            return "sqlite"
        if scheme in ("mysql", "mysql+pymysql"):
            return "mysql"
        raise ValueError(f"Unsupported DATABASE_URL scheme: {scheme or '<empty>'}")

    @staticmethod
    def _sqlite_path(database_url: str) -> str:
        parsed = urlparse(database_url)
        if parsed.scheme not in ("sqlite", "sqlite3"):
            raise ValueError("Not a sqlite DATABASE_URL")

        if parsed.netloc and parsed.netloc != ".":
            raw_path = f"{parsed.netloc}{parsed.path}"
        else:
            raw_path = parsed.path

        raw_path = unquote(raw_path)
        if os.name == "nt" and raw_path.startswith("/") and len(raw_path) > 2 and raw_path[2] == ":":
            raw_path = raw_path[1:]
        elif raw_path.startswith("/./") or raw_path == "/.":
            raw_path = raw_path[1:]
        if not raw_path:
            raw_path = config.database.db_path

        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = BASE_DIR / path
        return str(path.resolve())

    def _connect_sqlite(self):
        if self.sqlite_path:
            db_dir = os.path.dirname(self.sqlite_path)
            if db_dir:
                os.makedirs(db_dir, exist_ok=True)
        return sqlite3.connect(self.sqlite_path, timeout=5)

    def _connect_mysql(self):
        try:
            import pymysql
        except ImportError as exc:
            raise RuntimeError(
                "MySQL backend requires PyMySQL. Install it with `pip install PyMySQL`."
            ) from exc

        parsed = urlparse(self.database_url)
        return pymysql.connect(
            host=parsed.hostname or "localhost",
            port=parsed.port or 3306,
            user=unquote(parsed.username or ""),
            password=unquote(parsed.password or ""),
            database=(parsed.path or "/").lstrip("/"),
            charset="utf8mb4",
            autocommit=False,
        )

    def connect(self):
        if self.backend == "mysql":
            return self._connect_mysql()
        return self._connect_sqlite()

    @property
    def placeholder(self) -> str:
        return "%s" if self.backend == "mysql" else "?"

    def prepare(self, sql: str) -> str:
        if self.backend == "mysql":
            return sql.replace("?", "%s")
        return sql

    def execute(self, cursor, sql: str, params: Optional[Iterable] = None):
        cursor.execute(self.prepare(sql), tuple(params or ()))

    @contextmanager
    def connection(self):
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    def healthcheck(self) -> bool:
        try:
            with self.connection() as conn:
                cursor = conn.cursor()
                self.execute(cursor, "SELECT 1")
            return True
        except Exception:
            return False

    def describe(self) -> str:
        if self.backend == "sqlite":
            return f"sqlite:{self.sqlite_path}"
        parsed = urlparse(self.database_url)
        return f"mysql:{parsed.hostname or 'localhost'}:{parsed.port or 3306}/{parsed.path.lstrip('/')}"


db = DatabaseAdapter()
