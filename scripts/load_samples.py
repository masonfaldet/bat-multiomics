from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from common import ALLOWED_TIMES, canonical_token, get_connection, read_table, require_columns

LIPID_REQUIRED = ["SampleID", "Time", "Replicate", "Condition", "Group", "filename"]
PROTEIN_REQUIRED = ["Sample_ID", "Condition", "Time", "BioRep"]

SAMPLE_UPSERT_SQL = """
INSERT INTO sample (
    sample_id,
    time_hours,
    replicate,
    condition,
    group_label,
    lp_key,
    ln_key,
    mp_key,
    mn_key,
    p_key,
    t_key
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (sample_id)
DO UPDATE SET
    time_hours = EXCLUDED.time_hours,
    replicate = EXCLUDED.replicate,
    condition = EXCLUDED.condition,
    group_label = EXCLUDED.group_label,
    lp_key = EXCLUDED.lp_key,
    ln_key = EXCLUDED.ln_key,
    mp_key = EXCLUDED.mp_key,
    mn_key = EXCLUDED.mn_key,
    p_key = EXCLUDED.p_key,
    t_key = EXCLUDED.t_key
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build and load the sample table from lipidomics and proteomics metadata "
            "CSV/XLSX files, including transcriptomics file keys."
        )
    )
    parser.add_argument("--lipid-metadata", required=True)
    parser.add_argument("--proteomics-metadata", required=True)
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Optional path to write the resolved sample manifest before inserting into SQL.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lipid_df = read_table(args.lipid_metadata).copy()
    protein_df = read_table(args.proteomics_metadata).copy()

    require_columns(lipid_df, LIPID_REQUIRED, "lipid metadata")
    require_columns(protein_df, PROTEIN_REQUIRED, "proteomics metadata")

    manifest_df = build_sample_manifest(lipid_df, protein_df)

    if args.output_csv:
        output_path = Path(args.output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_df.to_csv(output_path, index=False)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                SAMPLE_UPSERT_SQL,
                [
                    (
                        sql_null(row["sample_id"]),
                        int(row["time"]),
                        int(row["replicate"]),
                        sql_null(row["condition"]),
                        sql_null(row["group"]),
                        sql_null(row["LP_key"]),
                        sql_null(row["LN_key"]),
                        sql_null(row["MP_key"]),
                        sql_null(row["MN_key"]),
                        sql_null(row["P_key"]),
                        sql_null(row["T_key"]),
                    )
                    for row in manifest_df.to_dict(orient="records")
                ],
            )
        conn.commit()

    print(f"Loaded {len(manifest_df)} samples into table sample.")
    if args.output_csv:
        print(f"Wrote resolved manifest to {args.output_csv}")


def build_sample_manifest(lipid_df: pd.DataFrame, protein_df: pd.DataFrame) -> pd.DataFrame:
    lipid_df = _clean_frame(lipid_df)
    protein_df = _clean_frame(protein_df)

    if lipid_df["SampleID"].duplicated().any():
        duplicates = lipid_df.loc[lipid_df["SampleID"].duplicated(), "SampleID"].tolist()[:10]
        raise ValueError(f"Duplicate SampleID values in lipid metadata: {duplicates}")

    protein_lookup = build_protein_lookup(protein_df)
    rows: list[dict[str, Any]] = []

    for record in lipid_df.to_dict(orient="records"):
        sample_id = _clean_str(record["SampleID"])
        time_token = canonical_token(record["Time"])
        replicate_token = canonical_token(record["Replicate"])
        condition = _clean_str(record["Condition"])
        group_label = _clean_str(record["Group"])
        lp_key = _clean_str(record["filename"])

        if None in {sample_id, time_token, replicate_token, condition, group_label, lp_key}:
            raise ValueError(f"Incomplete lipid metadata row: {record}")

        time_hours = _as_allowed_hour(time_token)
        replicate_int = int(float(replicate_token))

        protein_match_key = (condition, str(time_hours), replicate_token)
        p_key = protein_lookup.get(protein_match_key)
        if p_key is None:
            raise ValueError(
                "No proteomics Sample_ID found for "
                f"(Condition={condition}, Time=T{time_hours}, BioRep={replicate_token})."
            )
        else:
            parts = p_key.split(" ")
            p_key = f"Abundances (Scaled): {parts[0]}: {parts[1]}, Sample, {parts[2]}"

        rows.append(
            {
                "sample_id": sample_id,
                "time": time_hours,
                "replicate": replicate_int,
                "condition": condition,
                "group": group_label,
                "LP_key": lp_key,
                "LN_key": derive_key(lp_key, "LP", "LN", "250730", "250731"),
                "MP_key": derive_key(lp_key, "LP", "MP", "250730", "250814"),
                "MN_key": derive_key(lp_key, "LP", "MN", "250730", "250815"),
                "P_key": p_key,
                "T_key": derive_transcript_key(sample_id, replicate_int),
            }
        )

    manifest_df = pd.DataFrame(rows)

    for column in ["LP_key", "LN_key", "MP_key", "MN_key", "P_key", "T_key"]:
        non_null = manifest_df[column].dropna()
        duplicates = non_null[non_null.duplicated()].tolist()[:10]
        if duplicates:
            raise ValueError(f"Duplicate values detected in {column}: {duplicates}")

    return manifest_df.sort_values(["group", "time", "replicate", "sample_id"]).reset_index(drop=True)


def build_protein_lookup(protein_df: pd.DataFrame) -> dict[tuple[str, str, str], str]:
    lookup: dict[tuple[str, str, str], str] = {}
    for record in protein_df.to_dict(orient="records"):
        p_key = _clean_str(record["Sample_ID"])
        condition = _clean_str(record["Condition"])
        time_token = canonical_token(record["Time"])
        replicate_token = canonical_token(record["BioRep"])

        if time_token is not None and time_token.startswith("T"):
            time_token = time_token[1:]
        if time_token is None:
            raise ValueError(f"Proteomics row has empty Time value: {record}")
        time_hours = _as_allowed_hour(time_token)

        if None in {p_key, condition, replicate_token}:
            raise ValueError(f"Incomplete proteomics metadata row: {record}")

        key = (condition, str(time_hours), replicate_token)
        if key in lookup and lookup[key] != p_key:
            raise ValueError(
                "Proteomics metadata is not unique for "
                f"(Condition={condition}, Time=T{time_hours}, BioRep={replicate_token}): "
                f"{lookup[key]} vs {p_key}"
            )
        lookup[key] = p_key
    return lookup


def derive_key(lp_key: str, old_mode: str, new_mode: str, old_date: str, new_date: str) -> str:
    if old_mode not in lp_key:
        raise ValueError(f"Expected token {old_mode!r} in LP filename key: {lp_key}")
    if old_date not in lp_key:
        raise ValueError(f"Expected token {old_date!r} in LP filename key: {lp_key}")
    return lp_key.replace(old_mode, new_mode, 1).replace(old_date, new_date, 1)


def derive_transcript_key(sample_id: str, replicate: int) -> str | None:
    if replicate in {1, 2, 3}:
        return f"trimmed.{sample_id}_R2_001_featureCounts.txt"
    if replicate in {4, 5}:
        return None
    raise ValueError(f"Unexpected replicate {replicate} for sample {sample_id}; expected 1-5.")


def sql_null(value: Any) -> Any:
    return None if pd.isna(value) else value


def _as_allowed_hour(token: str) -> int:
    try:
        value = int(float(token))
    except ValueError as exc:
        raise ValueError(f"Time value must be numeric hours, got {token!r}") from exc
    if value not in ALLOWED_TIMES:
        raise ValueError(f"Unexpected time value {value}. Expected one of {ALLOWED_TIMES} hours.")
    return value


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    clean = df.copy()
    for column in clean.columns:
        clean[column] = clean[column].map(lambda v: _clean_str(v) if isinstance(v, str) else v)
    return clean


def _clean_str(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


if __name__ == "__main__":
    main()