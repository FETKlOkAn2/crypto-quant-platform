"""
Database Operations

Low-level SQL operations (SELECT, INSERT, UPDATE, DELETE, DDL) built on top of
a DatabaseConnector.  All higher-level repositories use this class instead of
talking to SQLAlchemy directly.

Usage:
    from core.config.db_config import DatabaseConfigFactory
    from core.db_manipulation.db_connector import SQLiteConnector
    from core.db_manipulation.db_operations import DatabaseOperations

    config = DatabaseConfigFactory.get_sqlite_config("mydb.db")
    connector = SQLiteConnector(config)
    db = DatabaseOperations(connector)

    df = db.read_sql_query("SELECT * FROM my_table")
    db.close()
"""

import logging
import traceback
from threading import Lock

import pandas as pd
from sqlalchemy import text

from core.db_manipulation.db_connector import DatabaseConnector

logger = logging.getLogger(__name__)


class DatabaseOperations:
    def __init__(self, connector: DatabaseConnector):
        self.connector = connector
        self.engine = connector.get_engine()
        self.lock = Lock()

        # Infer db_type from connector class name so schema-specific SQL
        # (get_table_names, table_exists, create_table_if_not_exists) works.
        connector_name = type(connector).__name__.lower()
        if "sqlite" in connector_name:
            self.db_type = "sqlite"
        elif "mssql" in connector_name:
            self.db_type = "mssql"
        elif "postgresql" in connector_name or "postgres" in connector_name:
            self.db_type = "postgresql"
        else:
            self.db_type = "sqlite"  # safe default

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _convert_positional_to_named_params(self, sql_text: str, params):
        """
        Convert positional ? placeholders to SQLAlchemy named :param_N style.

        SQLAlchemy's text() only accepts named parameters, so any query written
        with ? (common in older DB-API code) must be converted before execution.
        """
        if not isinstance(params, (list, tuple)):
            return sql_text, params

        param_count = sql_text.count("?")
        if len(params) != param_count:
            raise ValueError(
                f"Parameter count mismatch: expected {param_count}, got {len(params)}"
            )

        param_dict = {f"param_{i}": param for i, param in enumerate(params)}

        modified_sql = sql_text
        for i in range(param_count):
            modified_sql = modified_sql.replace("?", f":param_{i}", 1)

        logger.debug("Modified SQL: %s", modified_sql)
        logger.debug("Parameters: %s", param_dict)
        return modified_sql, param_dict

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def read_sql_query(self, query: str, params=None) -> pd.DataFrame:
        """
        Execute a SELECT query and return the results as a DataFrame.

        Args:
            query: SQL SELECT statement, optionally with ? or :name placeholders.
            params: Either a list/tuple (positional ?) or dict (named :name).

        Returns:
            pd.DataFrame with query results, or an empty DataFrame on error.
        """
        with self.lock:
            try:
                with self.engine.connect() as connection:
                    if params:
                        if isinstance(params, dict):
                            result = connection.execute(text(query), params)
                        else:  # list / tuple
                            modified_query, param_dict = self._convert_positional_to_named_params(
                                query, params
                            )
                            result = connection.execute(text(modified_query), param_dict)
                    else:
                        result = connection.execute(text(query))

                    data = result.fetchall()
                    columns = result.keys()
                    return pd.DataFrame(data, columns=columns)

            except Exception as e:
                logger.error("Error executing query: %s", e)
                traceback.print_exc()
                return pd.DataFrame()

    # ------------------------------------------------------------------
    # Write / DML / DDL
    # ------------------------------------------------------------------

    def execute_sql(self, query: str, params=None):
        """
        Execute a single SQL statement (INSERT, UPDATE, DELETE, DROP, CREATE …).

        Args:
            query: SQL statement with optional ? or :name placeholders.
            params: list/tuple or dict of bind parameters.

        Returns:
            SQLAlchemy CursorResult.
        """
        with self.lock:
            try:
                with self.engine.begin() as conn:
                    if params:
                        if isinstance(params, dict):
                            result = conn.execute(text(query), params)
                        else:
                            modified_query, param_dict = self._convert_positional_to_named_params(
                                query, params
                            )
                            result = conn.execute(text(modified_query), param_dict)
                    else:
                        result = conn.execute(text(query))
                    return result
            except Exception as e:
                logger.error("Error executing SQL: %s", e)
                raise

    def execute_many(self, query: str, params_list: list):
        """
        Execute the same SQL statement for each parameter set in params_list.

        Args:
            query: SQL statement with ? or :name placeholders.
            params_list: List of parameter sets — either list-of-lists or list-of-dicts.

        Returns:
            SQLAlchemy CursorResult from the last execution batch.
        """
        with self.lock:
            try:
                with self.engine.begin() as conn:
                    if not params_list:
                        return conn.execute(text(query))

                    first = params_list[0]
                    if isinstance(first, (list, tuple)):
                        modified_query, _ = self._convert_positional_to_named_params(
                            query, first
                        )
                        param_dicts = [
                            {f"param_{i}": v for i, v in enumerate(p)}
                            for p in params_list
                        ]
                        return conn.execute(text(modified_query), param_dicts)
                    else:
                        # list of dicts — named parameters already
                        return conn.execute(text(query), params_list)

            except Exception as e:
                logger.error("Error in execute_many: %s", e)
                raise

    def to_sql(
        self,
        dataframe: pd.DataFrame,
        table_name: str,
        if_exists: str = "replace",
        index: bool = True,
        chunksize: int = 1000,
    ):
        """
        Write a DataFrame to a SQL table.

        Args:
            dataframe: Data to write.
            table_name: Destination table name.
            if_exists: 'replace', 'append', or 'fail'.
            index: Whether to write the DataFrame index as a column.
            chunksize: Number of rows per INSERT batch.
        """
        with self.lock:
            try:
                # Convert timedelta columns to int (seconds) explicitly so pandas
                # does not silently coerce them and emit a UserWarning.
                df = dataframe.copy()
                for col in df.columns:
                    if pd.api.types.is_timedelta64_dtype(df[col]):
                        df[col] = df[col].dt.total_seconds().astype("int64")
                if pd.api.types.is_timedelta64_dtype(df.index):
                    df.index = df.index.total_seconds().astype("int64")

                # Pass a SQLAlchemy connection object (not engine directly) to
                # avoid the pandas DBAPI2 UserWarning.
                with self.engine.connect() as conn:
                    df.to_sql(
                        table_name,
                        conn,
                        if_exists=if_exists,
                        index=index,
                        chunksize=chunksize,
                        method="multi",
                    )
                    conn.commit()
            except Exception as e:
                logger.error("Error writing to SQL: %s", e)
                raise

    # ------------------------------------------------------------------
    # Schema helpers
    # ------------------------------------------------------------------

    def get_table_names(self) -> list:
        """Return a list of all user table names in the connected database."""
        if self.db_type == "sqlite":
            query = "SELECT name FROM sqlite_master WHERE type='table'"
        else:
            query = (
                "SELECT TABLE_NAME as name FROM INFORMATION_SCHEMA.TABLES "
                "WHERE TABLE_TYPE = 'BASE TABLE'"
            )
        result = self.read_sql_query(query)
        return result["name"].tolist() if not result.empty else []

    def get_column_names(self, table_name: str) -> list:
        """Return the column names of *table_name*, or [] if it has none.

        Used to detect tables written before a column existed, so callers
        can degrade deliberately instead of failing on a missing column.
        """
        if self.db_type == "sqlite":
            result = self.read_sql_query(f'PRAGMA table_info("{table_name}")')
            return result["name"].tolist() if not result.empty else []

        result = self.read_sql_query(
            "SELECT column_name AS name FROM INFORMATION_SCHEMA.COLUMNS "
            "WHERE table_name = :t",
            {"t": table_name},
        )
        return result["name"].tolist() if not result.empty else []

    def table_exists(self, table_name: str, schema_name: str = None) -> bool:
        """Return True if the given table exists in the database."""
        if self.db_type == "sqlite":
            query = "SELECT name FROM sqlite_master WHERE type='table' AND name = ?"
            params = [table_name]

        elif self.db_type == "mssql":
            ref = (
                f"[{schema_name}].[{table_name}]" if schema_name else f"[{table_name}]"
            )
            query = (
                "SELECT CASE WHEN OBJECT_ID(?, 'U') IS NOT NULL THEN 1 ELSE 0 END "
                "AS table_exists"
            )
            params = [ref]

        else:  # PostgreSQL
            if schema_name:
                query = (
                    "SELECT tablename FROM pg_tables "
                    "WHERE schemaname = ? AND tablename = ?"
                )
                params = [schema_name, table_name]
            else:
                query = "SELECT tablename FROM pg_tables WHERE tablename = ?"
                params = [table_name]

        result = self.read_sql_query(query, params)

        if self.db_type == "mssql" and "table_exists" in result.columns:
            return not result.empty and result.iloc[0]["table_exists"] == 1
        return not result.empty

    def create_table_if_not_exists(
        self, table_name: str, df: pd.DataFrame, schema: str = None
    ):
        """
        Create a table using the schema inferred from a DataFrame, if it doesn't
        already exist.

        Args:
            table_name: Name of the table to create.
            df: DataFrame whose dtypes define the column types.
            schema: Optional schema/owner prefix (MSSQL / PostgreSQL).
        """
        if self.table_exists(table_name, schema):
            logger.info("Table %s already exists — skipping creation.", table_name)
            return

        try:
            sql_dtypes = []
            for col, dtype in df.dtypes.items():
                if self.db_type == "sqlite":
                    if pd.api.types.is_integer_dtype(dtype):
                        sql_type = "INTEGER"
                    elif pd.api.types.is_float_dtype(dtype):
                        sql_type = "REAL"
                    elif str(dtype) == "datetime64[ns]":
                        sql_type = "TIMESTAMP"
                    else:
                        sql_type = "TEXT"
                    sql_dtypes.append(f'"{col}" {sql_type}')

                elif self.db_type == "mssql":
                    if pd.api.types.is_integer_dtype(dtype):
                        sql_type = "INT"
                    elif pd.api.types.is_float_dtype(dtype):
                        sql_type = "FLOAT"
                    elif str(dtype) == "datetime64[ns]":
                        sql_type = "DATETIME2"
                    else:
                        sql_type = "NVARCHAR(MAX)"
                    sql_dtypes.append(f"[{col}] {sql_type}")

                else:  # PostgreSQL
                    if pd.api.types.is_integer_dtype(dtype):
                        sql_type = "INTEGER"
                    elif pd.api.types.is_float_dtype(dtype):
                        sql_type = "DOUBLE PRECISION"
                    elif str(dtype) == "datetime64[ns]":
                        sql_type = "TIMESTAMP"
                    else:
                        sql_type = "TEXT"
                    sql_dtypes.append(f'"{col}" {sql_type}')

            if self.db_type == "sqlite":
                table_ref = f'"{table_name}"'
            elif self.db_type == "mssql":
                table_ref = (
                    f"[{schema}].[{table_name}]" if schema else f"[{table_name}]"
                )
            else:
                table_ref = (
                    f'"{schema}"."{table_name}"' if schema else f'"{table_name}"'
                )

            ddl = f"CREATE TABLE {table_ref} ({', '.join(sql_dtypes)});"
            self.execute_sql(ddl)
            logger.info("Table %s created successfully.", table_name)

        except Exception as e:
            logger.error("Error creating table %s: %s", table_name, e)
            raise

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self):
        """Dispose of the SQLAlchemy engine connection pool."""
        if hasattr(self, "engine"):
            self.engine.dispose()