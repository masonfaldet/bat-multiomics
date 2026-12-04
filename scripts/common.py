from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import psycopg
from dotenv import load_dotenv

load_dotenv()

ALLOWED_ASSAYS = ("LP", "LN", "MP", "MN", "P", "T")
ALLOWED_TIMES = (1, 6, 24, 48)


def get_connection() -> psycopg.Connection:
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        return psycopg.connect(database_url)

    return psycopg.connect(
        host=os.getenv("PGHOST", "localhost"),
        port=os.getenv("PGPORT", "5432"),
        dbname=os.getenv("PGDATABASE"),
        user=os.getenv("PGUSER"),
        password=os.getenv("PGPASSWORD"),
    )


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise ValueError(f"Unsupported file type: {path}. Expected csv, tsv, xlsx, or xls.")


def require_columns(df: pd.DataFrame, required: Iterable[str], file_label: str) -> None:
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{file_label} is missing required columns: {missing}")


def optional_str(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def optional_float(value: Any) -> float | None:
    if pd.isna(value):
        return None
    return float(value)


def optional_int(value: Any) -> int | None:
    if pd.isna(value):
        return None
    return int(float(value))


def json_safe(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def load_json_file(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def canonical_token(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            numeric = float(text)
        except ValueError:
            return text
        return format_numeric_token(numeric)
    if isinstance(value, (int, float)):
        return format_numeric_token(float(value))
    return str(value)


def format_numeric_token(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return format(value, "g")


def fetch_preprocess_row(cur: psycopg.Cursor, preprocess_id: int) -> tuple[int, str, str]:
    cur.execute(
        "SELECT preprocess_id, assay_type, run_name FROM preprocessing_run WHERE preprocess_id = %s",
        (preprocess_id,),
    )
    row = cur.fetchone()
    if row is None:
        raise ValueError(f"preprocess_id not found: {preprocess_id}")
    return row
