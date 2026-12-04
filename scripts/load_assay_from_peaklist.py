from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd

from common import fetch_preprocess_row, get_connection, json_safe, optional_float, optional_int, optional_str, read_table, require_columns

ASSAY_CONFIG = {
    "LP": {
        "sample_key_column": "lp_key",
        "feature_table": "lipid_feature",
        "abundance_table": "lipid_abundance",
        "required_columns": ["id", "mz", "rt"],
        "feature_drop_columns": {"annotation", "tentative_id", "adduct", "abduct", "confidence_level"},
    },
    "LN": {
        "sample_key_column": "ln_key",
        "feature_table": "lipid_feature",
        "abundance_table": "lipid_abundance",
        "required_columns": ["id", "mz", "rt"],
        "feature_drop_columns": {"annotation", "tentative_id", "adduct", "abduct", "confidence_level"},
    },
    "MP": {
        "sample_key_column": "mp_key",
        "feature_table": "metabolite_feature",
        "abundance_table": "metabolite_abundance",
        "required_columns": ["id", "mz", "rt"],
        "feature_drop_columns": {"annotation", "tentative_id", "confidence_level"},
    },
    "MN": {
        "sample_key_column": "mn_key",
        "feature_table": "metabolite_feature",
        "abundance_table": "metabolite_abundance",
        "required_columns": ["id", "mz", "rt"],
        "feature_drop_columns": {"annotation", "tentative_id", "confidence_level"},
    },
    "P": {
        "sample_key_column": "p_key",
        "feature_table": "protein_feature",
        "abundance_table": "protein_abundance",
        "required_columns": ["Accession", "Gene ID", "Description", "# Peptides", "# Unique Peptides"],
        "feature_drop_columns": set(),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load one assay peak list / proteomics table directly into its feature and abundance tables."
    )
    parser.add_argument("--assay-type", required=True, choices=sorted(ASSAY_CONFIG))
    parser.add_argument("--preprocess-id", required=True, type=int)
    parser.add_argument("--input", required=True, help="Peak list or proteomics table path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ASSAY_CONFIG[args.assay_type]
    df = read_table(args.input).copy()
    require_columns(df, cfg["required_columns"], f"{args.assay_type} source table")

    with get_connection() as conn:
        with conn.cursor() as cur:
            _, registered_assay, run_name = fetch_preprocess_row(cur, args.preprocess_id)
            if registered_assay != args.assay_type:
                raise ValueError(
                    f"preprocess_id {args.preprocess_id} is registered as assay_type={registered_assay}, not {args.assay_type}."
                )

            cur.execute(
                f"SELECT sample_pk, {cfg['sample_key_column']} FROM sample WHERE {cfg['sample_key_column']} IS NOT NULL"
            )
            sample_map = {key: sample_pk for sample_pk, key in cur.fetchall()}
            if not sample_map:
                raise ValueError("Sample table is empty or assay keys have not been loaded yet.")

            source_sample_columns = [column for column in df.columns if column in sample_map]
            missing_columns = sorted(set(sample_map) - set(source_sample_columns))
            if missing_columns:
                raise ValueError(
                    f"Input table is missing expected assay columns for {args.assay_type}: {missing_columns[:10]}"
                )

            feature_rows = build_feature_rows(args.assay_type, df, source_sample_columns)

            clear_existing_run(cur, args.assay_type, args.preprocess_id)
            insert_feature_rows(cur, args.assay_type, args.preprocess_id, feature_rows)
            feature_id_map = fetch_feature_id_map(cur, args.assay_type, args.preprocess_id)
            abundance_rows = build_abundance_rows(df, feature_rows, source_sample_columns, sample_map, feature_id_map)

            cur.executemany(
                f"INSERT INTO {cfg['abundance_table']} (sample_pk, feature_id, abundance) VALUES (%s, %s, %s)",
                abundance_rows,
            )
        conn.commit()

    print(
        f"Loaded assay={args.assay_type}, run={run_name}, preprocess_id={args.preprocess_id}: "
        f"{len(feature_rows)} features and {len(abundance_rows)} abundance rows."
    )


def build_feature_rows(assay_type: str, df: pd.DataFrame, sample_columns: list[str]) -> list[dict[str, Any]]:
    if assay_type in {"LP", "LN", "MP", "MN"}:
        if df["id"].duplicated().any():
            duplicates = df.loc[df["id"].duplicated(), "id"].astype(str).tolist()[:10]
            raise ValueError(f"Duplicate feature ids in {assay_type} table: {duplicates}")

        feature_rows: list[dict[str, Any]] = []
        drop_columns = ASSAY_CONFIG[assay_type]["feature_drop_columns"]
        for record in df.to_dict(orient="records"):
            external_feature_id = str(record["id"])
            metadata_json = {
                key: json_safe(value)
                for key, value in record.items()
                if key not in {"id", "mz", "rt", *sample_columns, *drop_columns} and not pd.isna(value)
            }
            base = {
                "external_feature_id": external_feature_id,
                "feature_label": f"{assay_type}{external_feature_id}",
                "mz": optional_float(record.get("mz")),
                "rt": optional_float(record.get("rt")),
                "metadata_json": metadata_json,
            }
            if assay_type in {"LP", "LN"}:
                base["lipid_class"] = None
                base["tentative_id"] = None
            else:
                base["tentative_id"] = None
            feature_rows.append(base)
        return feature_rows

    feature_rows = []
    for row_index, record in enumerate(df.to_dict(orient="records"), start=1):
        metadata_json = {
            key: json_safe(value)
            for key, value in record.items()
            if key not in {"Accession", "Gene ID", "Description", "# Peptides", "# Unique Peptides", *sample_columns}
            and not pd.isna(value)
        }
        feature_rows.append(
            {
                "external_feature_id": str(row_index),
                "feature_label": f"P{row_index}",
                "accession": optional_str(record.get("Accession")),
                "gene_id": optional_str(record.get("Gene ID")),
                "description": optional_str(record.get("Description")),
                "confidence_level": None,
                "n_pep": optional_int(record.get("# Peptides")),
                "n_unique_pep": optional_int(record.get("# Unique Peptides")),
                "metadata_json": metadata_json,
            }
        )
    return feature_rows


def clear_existing_run(cur, assay_type: str, preprocess_id: int) -> None:
    if assay_type in {"LP", "LN"}:
        cur.execute(
            """
            DELETE FROM lipid_abundance la
            USING lipid_feature lf
            WHERE la.feature_id = lf.feature_id AND lf.preprocess_id = %s
            """,
            (preprocess_id,),
        )
        cur.execute("DELETE FROM lipid_feature WHERE preprocess_id = %s", (preprocess_id,))
    elif assay_type in {"MP", "MN"}:
        cur.execute(
            """
            DELETE FROM metabolite_abundance ma
            USING metabolite_feature mf
            WHERE ma.feature_id = mf.feature_id AND mf.preprocess_id = %s
            """,
            (preprocess_id,),
        )
        cur.execute("DELETE FROM metabolite_feature WHERE preprocess_id = %s", (preprocess_id,))
    elif assay_type == "P":
        cur.execute(
            """
            DELETE FROM protein_abundance pa
            USING protein_feature pf
            WHERE pa.feature_id = pf.feature_id AND pf.preprocess_id = %s
            """,
            (preprocess_id,),
        )
        cur.execute("DELETE FROM protein_feature WHERE preprocess_id = %s", (preprocess_id,))
    else:
        raise ValueError(f"Unsupported assay_type: {assay_type}")


def insert_feature_rows(cur, assay_type: str, preprocess_id: int, feature_rows: list[dict[str, Any]]) -> None:
    if assay_type in {"LP", "LN"}:
        cur.executemany(
            """
            INSERT INTO lipid_feature (
                preprocess_id, assay_type, external_feature_id, feature_label,
                lipid_class, tentative_id, mz, rt, metadata_json
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            """,
            [
                (
                    preprocess_id,
                    assay_type,
                    row["external_feature_id"],
                    row["feature_label"],
                    row["lipid_class"],
                    row["tentative_id"],
                    row["mz"],
                    row["rt"],
                    json.dumps(row["metadata_json"]),
                )
                for row in feature_rows
            ],
        )
        return

    if assay_type in {"MP", "MN"}:
        cur.executemany(
            """
            INSERT INTO metabolite_feature (
                preprocess_id, assay_type, external_feature_id, feature_label,
                tentative_id, mz, rt, metadata_json
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            """,
            [
                (
                    preprocess_id,
                    assay_type,
                    row["external_feature_id"],
                    row["feature_label"],
                    row["tentative_id"],
                    row["mz"],
                    row["rt"],
                    json.dumps(row["metadata_json"]),
                )
                for row in feature_rows
            ],
        )
        return

    if assay_type == "P":
        cur.executemany(
            """
            INSERT INTO protein_feature (
                preprocess_id, external_feature_id, feature_label, accession,
                gene_id, description, confidence_level, n_pep, n_unique_pep, metadata_json
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            """,
            [
                (
                    preprocess_id,
                    row["external_feature_id"],
                    row["feature_label"],
                    row["accession"],
                    row["gene_id"],
                    row["description"],
                    row["confidence_level"],
                    row["n_pep"],
                    row["n_unique_pep"],
                    json.dumps(row["metadata_json"]),
                )
                for row in feature_rows
            ],
        )
        return

    raise ValueError(f"Unsupported assay_type: {assay_type}")


def fetch_feature_id_map(cur, assay_type: str, preprocess_id: int) -> dict[str, int]:
    if assay_type in {"LP", "LN"}:
        cur.execute(
            "SELECT external_feature_id, feature_id FROM lipid_feature WHERE preprocess_id = %s",
            (preprocess_id,),
        )
    elif assay_type in {"MP", "MN"}:
        cur.execute(
            "SELECT external_feature_id, feature_id FROM metabolite_feature WHERE preprocess_id = %s",
            (preprocess_id,),
        )
    elif assay_type == "P":
        cur.execute(
            "SELECT external_feature_id, feature_id FROM protein_feature WHERE preprocess_id = %s",
            (preprocess_id,),
        )
    else:
        raise ValueError(f"Unsupported assay_type: {assay_type}")
    return {external_feature_id: feature_id for external_feature_id, feature_id in cur.fetchall()}


def build_abundance_rows(
    df: pd.DataFrame,
    feature_rows: list[dict[str, Any]],
    sample_columns: list[str],
    sample_map: dict[str, int],
    feature_id_map: dict[str, int],
) -> list[tuple[int, int, float]]:
    abundance_rows: list[tuple[int, int, float]] = []
    external_feature_ids = [row["external_feature_id"] for row in feature_rows]
    if len(external_feature_ids) != len(df.index):
        raise ValueError("Feature row count does not match source table row count.")

    for external_feature_id, (_, source_row) in zip(external_feature_ids, df.iterrows()):
        feature_id = feature_id_map[external_feature_id]
        for column in sample_columns:
            numeric_value = pd.to_numeric(pd.Series([source_row[column]]), errors="coerce").iloc[0]
            if pd.isna(numeric_value):
                continue
            abundance_rows.append((sample_map[column], feature_id, float(numeric_value)))
    return abundance_rows


if __name__ == "__main__":
    main()
