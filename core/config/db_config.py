"""
Database configuration factory.

SQLite is the default and needs no configuration. PostgreSQL is
supported for deployments that outgrow a single file.

MSSQL support was removed: it required the Microsoft ODBC driver and an
EULA acceptance in every container build, for a database no deployment
of this platform used.
"""

import os
from typing import Dict

DEFAULT_DATABASE_DIR = "database"


def database_dir() -> str:
    """Return the directory holding the SQLite database files.

    Single source of truth for ``DATABASE_PATH`` so the storage layer,
    the auth store and the health check all agree on where data lives.
    """
    return os.getenv("DATABASE_PATH", DEFAULT_DATABASE_DIR)


class DatabaseConfigFactory:
    """Builds database configurations from environment variables."""

    @staticmethod
    def get_postgresql_config(db_name: str) -> Dict:
        """Build PostgreSQL configuration from environment variables."""
        return {
            "db_file_name": db_name,
            "user": os.getenv("DB_USER"),
            "password": os.getenv("DB_PASSWORD"),
            "host": os.getenv("DB_HOST", "localhost"),
            "port": os.getenv("DB_PORT", "5432"),
        }

    @staticmethod
    def get_sqlite_config(db_name: str, directory: str | None = None) -> Dict:
        """Build SQLite configuration.

        *directory* defaults to ``DATABASE_PATH`` so callers do not each
        have to remember to read the environment.
        """
        return {
            "db_file_name": db_name,
            "directory": directory or database_dir(),
        }
