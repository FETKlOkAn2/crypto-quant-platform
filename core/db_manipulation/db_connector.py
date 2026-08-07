"""
Database Connectors

This module provides database connector implementations for different database types.
All connectors implement the DatabaseConnector abstract base class.

Available Connectors:
- SQLiteConnector: For SQLite databases (default)
- PostgreSQLConnector: For PostgreSQL databases

Usage:
    from db_connector import SQLiteConnector
    
    config = {"db_file_name": "mydb.db", "directory": "data"}
    connector = SQLiteConnector(config)
    engine = connector.get_engine()
"""

import os
from abc import ABC, abstractmethod

from sqlalchemy import create_engine


class DatabaseConnector(ABC):
    @abstractmethod
    def get_engine(self):
        pass
    
class PostgreSQLConnector(DatabaseConnector):
    def __init__(self, config):
        self.db_file_name = config.get("db_file_name", "postgres")
        self.user = config.get("user")
        self.password = config.get("password")
        self.host = config.get("host", "localhost")
        self.port = config.get("port", "5432")

    def get_engine(self):
        connection_string = f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.db_file_name}"
        return create_engine(connection_string, pool_pre_ping=True)

class SQLiteConnector(DatabaseConnector):
    def __init__(self, config):
        self.directory = config.get("directory", "database")
        self.db_file_name = config.get("db_file_name", "database.db")

    def get_engine(self):
        os.makedirs(self.directory, exist_ok=True)
        full_path = os.path.join(self.directory, self.db_file_name)
        db_path = f"sqlite:///{full_path}"
        return create_engine(db_path, pool_pre_ping=True)
           