from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
from dotenv import load_dotenv

load_dotenv()

ALLOWED_ASSAYS = ("LP", "LN", "MP", "MN", "P", "T")
VIEW_BY_ASSAY = {
    "LP": "v_lp_long",
    "LN": "v_ln_long",
    "MP": "v_mp_long",
    "MN": "v_mn_long",
    "P": "v_p_long",
    "T": "v_t_long",
}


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


def fetch_preprocess_info(preprocess_id: int) -> dict[str, Any]:
    sql = """
    SELECT preprocess_id, assay_type, run_name, release_label, parameter_json, created_at
    FROM preprocessing_run
    WHERE preprocess_id = %s
    """
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(sql, (preprocess_id,))
        row = cur.fetchone()
    if row is None:
        raise ValueError(f"preprocess_id not found: {preprocess_id}")
    return {
        "preprocess_id": row[0],
        "assay_type": row[1],
        "run_name": row[2],
        "release_label": row[3],
        "parameter_json": row[4] if isinstance(row[4], dict) else json.loads(row[4] or "{}"),
        "created_at": str(row[5]),
    }


def fetch_long_assay_df(assay_type: str, preprocess_id: int) -> pd.DataFrame:
    assay_type = assay_type.upper()
    if assay_type not in ALLOWED_ASSAYS:
        raise ValueError(f"Unsupported assay_type: {assay_type}")

    preprocess = fetch_preprocess_info(preprocess_id)
    if preprocess["assay_type"] != assay_type:
        raise ValueError(
            f"preprocess_id {preprocess_id} is registered as assay_type={preprocess['assay_type']}, not {assay_type}."
        )

    view_name = VIEW_BY_ASSAY[assay_type]
    sql = f"SELECT * FROM {view_name} WHERE preprocess_id = %s ORDER BY sample_id, feature_id"
    with get_connection() as conn:
        long_df = pd.read_sql_query(sql, conn, params=(preprocess_id,))

    if long_df.empty:
        raise ValueError(f"No rows found for assay_type={assay_type}, preprocess_id={preprocess_id}.")
    return long_df


def build_analysis_tables(assay_type: str, preprocess_id: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    long_df = fetch_long_assay_df(assay_type=assay_type, preprocess_id=preprocess_id)
    preprocess_info = fetch_preprocess_info(preprocess_id)

    sample_cols = ["sample_id", "time_hours", "replicate", "condition", "group_label"]
    samples_df = (
        long_df[sample_cols]
        .drop_duplicates()
        .sort_values(["group_label", "condition", "time_hours", "replicate", "sample_id"])
        .reset_index(drop=True)
    )

    feature_common_cols = ["feature_id", "external_feature_id", "feature_label"]
    if assay_type in {"LP", "LN"}:
        feature_cols = feature_common_cols + ["lipid_class", "tentative_id", "mz", "rt"]
    elif assay_type in {"MP", "MN"}:
        feature_cols = feature_common_cols + ["tentative_id", "mz", "rt"]
    elif assay_type == "P":
        feature_cols = feature_common_cols + [
            "accession",
            "gene_id",
            "description",
            "confidence_level",
            "n_pep",
            "n_unique_pep",
        ]
    else:
        feature_cols = feature_common_cols + ["gene_id", "chr", "start_pos", "end_pos", "strand", "length"]

    feature_df = (
        long_df[feature_cols]
        .drop_duplicates(subset=["feature_id"])
        .sort_values(["feature_id"])
        .reset_index(drop=True)
    )

    matrix_df = long_df.pivot(index="sample_id", columns="feature_id", values="abundance")
    matrix_df = matrix_df.loc[samples_df["sample_id"]]
    matrix_df = matrix_df.reindex(columns=feature_df["feature_id"].tolist())
    matrix_df.columns.name = None

    return samples_df, feature_df, matrix_df, preprocess_info


_slug_pattern = re.compile(r"[^A-Za-z0-9._-]+")


def slugify(value: str) -> str:
    text = value.strip().replace(" ", "_")
    text = _slug_pattern.sub("_", text)
    return text.strip("_") or "run"


def make_output_dir(base_dir: str | Path, assay_type: str, preprocess_info: dict[str, Any]) -> Path:
    base_path = Path(base_dir)
    run_slug = slugify(preprocess_info["run_name"])
    release = preprocess_info.get("release_label") or "no_release"
    release_slug = slugify(str(release))
    output_dir = base_path / f"{assay_type}_pre{preprocess_info['preprocess_id']}_{run_slug}_{release_slug}"
    (output_dir / "data").mkdir(parents=True, exist_ok=True)
    (output_dir / "plots").mkdir(parents=True, exist_ok=True)
    (output_dir / "stats").mkdir(parents=True, exist_ok=True)
    return output_dir


def dump_json(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
