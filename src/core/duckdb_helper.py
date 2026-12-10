"""CPU-bounded DuckDB utilities for Parquet ingestion and SQL aggregation."""
from __future__ import annotations

import hashlib
from pathlib import Path

import duckdb


def sha256_file(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_duckdb_connection(
    db_path: str = ":memory:",
    *,
    memory_limit: str = "2GB",
    threads: int = 4,
    temp_dir: Path | None = None,
) -> duckdb.DuckDBPyConnection:
    """Create a memory-bounded DuckDB connection with disk spill configured."""
    spill = temp_dir or Path(".duckdb_tmp")
    spill.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(db_path)
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={int(threads)}")
    con.execute(f"SET temp_directory='{spill.as_posix()}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def csv_to_parquet(
    csv_path: Path,
    parquet_path: Path,
    *,
    select_sql: str = "*",
    order_by: str | None = None,
    temp_dir: Path | None = None,
) -> Path:
    """Convert a CSV file into ZSTD-compressed Parquet using bounded DuckDB."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    con = get_duckdb_connection(temp_dir=temp_dir)
    try:
        order_clause = f" ORDER BY {order_by}" if order_by else ""
        con.execute(
            f"COPY (SELECT {select_sql} FROM read_csv_auto('{csv_path.as_posix()}')"
            f"{order_clause}) TO '{parquet_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    finally:
        con.close()
    return parquet_path
