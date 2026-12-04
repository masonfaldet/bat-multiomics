from __future__ import annotations

import argparse
import io
import re
import zipfile
from pathlib import Path
from typing import Iterator

import pandas as pd
from psycopg.types.json import Json

from common import fetch_preprocess_row, get_connection, json_safe, optional_int, optional_str


SAMPLE_ID_PATTERN = re.compile(r"([SBC](?:1|6|24|48)R[123])")
TARGET_TOTAL_DEFAULT = 100_000_000.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load transcriptomics featureCounts outputs into transcript_feature and transcript_counts. "
            "Accepts either a directory containing .txt files or a .zip archive. "
            "Only samples with non-null sample.t_key are expected to have transcript files."
        )
    )
    parser.add_argument("--preprocess-id", required=True, type=int)
    parser.add_argument("--input", required=True, help="Directory or .zip file holding featureCounts .txt files.")
    parser.add_argument("--target-total", type=float, default=TARGET_TOTAL_DEFAULT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with get_connection() as conn:
        with conn.cursor() as cur:
            _, registered_assay, run_name = fetch_preprocess_row(cur, args.preprocess_id)
            if registered_assay != "T":
                raise ValueError(
                    f"preprocess_id {args.preprocess_id} is registered as assay_type={registered_assay}, not T."
                )

            cur.execute(
                """
                SELECT sample_pk, sample_id, t_key
                FROM sample
                WHERE t_key IS NOT NULL
                ORDER BY sample_id
                """
            )
            sample_rows = cur.fetchall()
            if not sample_rows:
                raise ValueError(
                    "No transcript-enabled samples found in sample table. "
                    "Expected sample.t_key to be populated for transcript-available samples."
                )

            sample_map = {t_key: (sample_pk, sample_id) for sample_pk, sample_id, t_key in sample_rows}

            feature_rows, abundance_rows, seen_sample_keys = build_transcript_payload(
                input_path=args.input,
                sample_map=sample_map,
                target_total=args.target_total,
            )

            missing_sample_keys = sorted(set(sample_map) - seen_sample_keys)
            if missing_sample_keys:
                raise ValueError(
                    "Transcript input is missing expected sample files for transcript-enabled samples: "
                    f"{missing_sample_keys[:10]}"
                )

            clear_existing_run(cur, args.preprocess_id)
            insert_feature_rows(cur, args.preprocess_id, feature_rows)
            feature_id_map = fetch_feature_id_map(cur, args.preprocess_id)

            abundance_rows_db = [
                (sample_pk, feature_id_map[gene_id], normalized_count)
                for sample_pk, gene_id, normalized_count in abundance_rows
            ]
            insert_abundance_rows(cur, abundance_rows_db)

        conn.commit()

    print(
        f"Loaded assay=T, run={run_name}, preprocess_id={args.preprocess_id}: "
        f"{len(feature_rows)} features and {len(abundance_rows)} transcript count rows."
    )


def build_transcript_payload(
    *,
    input_path: str | Path,
    sample_map: dict[str, tuple[int, str]],
    target_total: float,
) -> tuple[list[dict[str, object]], list[tuple[int, str, float]], set[str]]:
    feature_rows: list[dict[str, object]] = []
    abundance_rows: list[tuple[int, str, float]] = []
    seen_sample_keys: set[str] = set()
    feature_signature: tuple[str, ...] | None = None

    for basename, handle in iter_featurecount_tables(input_path):
        if basename not in sample_map:
            raise ValueError(
                f"Transcript file {basename!r} does not match any non-null sample.t_key value in BATDB."
            )

        sample_pk, expected_sample_id = sample_map[basename]
        observed_sample_id = extract_sample_id_from_name(basename)
        if observed_sample_id != expected_sample_id:
            raise ValueError(
                f"Transcript file {basename!r} maps to sample_id={observed_sample_id}, "
                f"but BATDB sample manifest expects {expected_sample_id}."
            )

        df = pd.read_csv(handle, sep="\t", skiprows=1)
        require_transcript_columns(df, basename)

        gene_ids = df.iloc[:, 0].astype(str)
        if gene_ids.duplicated().any():
            duplicates = gene_ids[gene_ids.duplicated()].tolist()[:10]
            raise ValueError(f"Duplicate gene_ids in {basename}: {duplicates}")

        signature = tuple(gene_ids.tolist())
        if feature_signature is None:
            feature_signature = signature
            feature_rows = build_feature_rows(df)
        elif signature != feature_signature:
            raise ValueError(
                f"Gene ordering / membership mismatch in {basename}; transcript features must align across samples."
            )

        count_series = pd.to_numeric(df.iloc[:, -1], errors="coerce")
        if count_series.isna().any():
            bad = gene_ids[count_series.isna()].tolist()[:10]
            raise ValueError(f"Non-numeric transcript counts in {basename} for genes: {bad}")

        total = float(count_series.sum())
        if total <= 0:
            raise ValueError(f"Transcript counts in {basename} sum to {total}; expected a positive total.")

        scale_factor = float(target_total) / total
        normalized = count_series.astype(float) * scale_factor

        abundance_rows.extend(
            (sample_pk, gene_id, float(value))
            for gene_id, value in zip(gene_ids.tolist(), normalized.tolist())
        )
        seen_sample_keys.add(basename)

    if not feature_rows:
        raise ValueError("No transcript .txt files were found in the provided input.")

    return feature_rows, abundance_rows, seen_sample_keys


def iter_featurecount_tables(input_path: str | Path) -> Iterator[tuple[str, io.TextIOBase]]:
    path = Path(input_path)

    if path.is_dir():
        for file_path in sorted(path.rglob("*.txt")):
            if should_skip_member(file_path.name, str(file_path)):
                continue
            with open(file_path, "r", encoding="utf-8") as handle:
                yield file_path.name, handle
        return

    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            for member in sorted(zf.namelist()):
                basename = Path(member).name
                if should_skip_member(basename, member):
                    continue
                with zf.open(member, "r") as raw:
                    with io.TextIOWrapper(raw, encoding="utf-8") as handle:
                        yield basename, handle
        return

    raise ValueError(f"Expected a directory or .zip input, got: {input_path}")


def should_skip_member(basename: str, member: str) -> bool:
    if basename.startswith("._"):
        return True
    if "__MACOSX" in member:
        return True
    if basename.endswith(".summary"):
        return True
    return not basename.endswith(".txt")


def extract_sample_id_from_name(filename: str) -> str:
    match = SAMPLE_ID_PATTERN.search(filename)
    if not match:
        raise ValueError(
            f"Could not extract transcript sample_id from filename {filename!r}. "
            "Expected an R1/R2/R3 transcript file such as trimmed.S24R2_R2_001_featureCounts.txt."
        )
    return match.group(1)


def require_transcript_columns(df: pd.DataFrame, basename: str) -> None:
    expected_first = "Geneid"
    if df.columns[0] != expected_first:
        raise ValueError(
            f"Expected first transcript column to be {expected_first!r} in {basename}, got {df.columns[0]!r}."
        )
    if df.shape[1] < 2:
        raise ValueError(f"Transcript table {basename} must have at least two columns.")


def build_feature_rows(df: pd.DataFrame) -> list[dict[str, object]]:
    sample_count_col = df.columns[-1]
    feature_rows: list[dict[str, object]] = []

    for record in df.to_dict(orient="records"):
        gene_id = str(record[df.columns[0]])
        metadata_json = {
            key: json_safe(value)
            for key, value in record.items()
            if key not in {"Geneid", "Chr", "Start", "End", "Strand", "Length", sample_count_col}
            and not pd.isna(value)
        }

        feature_rows.append(
            {
                "external_feature_id": gene_id,
                "gene_id": gene_id,
                "feature_label": gene_id,
                "chr": optional_str(record.get("Chr")),
                "start_pos": optional_str(record.get("Start")),
                "end_pos": optional_str(record.get("End")),
                "strand": optional_str(record.get("Strand")),
                "length": optional_int(record.get("Length")),
                "metadata_json": metadata_json if metadata_json is not None else {},
            }
        )

    return feature_rows


def clear_existing_run(cur, preprocess_id: int) -> None:
    cur.execute(
        """
        DELETE FROM transcript_counts tc
        USING transcript_feature tf
        WHERE tc.feature_id = tf.feature_id AND tf.preprocess_id = %s
        """,
        (preprocess_id,),
    )
    cur.execute("DELETE FROM transcript_feature WHERE preprocess_id = %s", (preprocess_id,))


def insert_feature_rows(cur, preprocess_id: int, feature_rows: list[dict[str, object]]) -> None:
    chunk_size = 5000
    for start in range(0, len(feature_rows), chunk_size):
        chunk = feature_rows[start : start + chunk_size]
        cur.executemany(
            """
            INSERT INTO transcript_feature (
                preprocess_id,
                external_feature_id,
                gene_id,
                feature_label,
                chr,
                start_pos,
                end_pos,
                strand,
                length,
                metadata_json
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (preprocess_id, external_feature_id) DO UPDATE SET
                gene_id = EXCLUDED.gene_id,
                feature_label = EXCLUDED.feature_label,
                chr = EXCLUDED.chr,
                start_pos = EXCLUDED.start_pos,
                end_pos = EXCLUDED.end_pos,
                strand = EXCLUDED.strand,
                length = EXCLUDED.length,
                metadata_json = EXCLUDED.metadata_json
            """,
            [
                (
                    preprocess_id,
                    row["external_feature_id"],
                    row["gene_id"],
                    row["feature_label"],
                    row["chr"],
                    row["start_pos"],
                    row["end_pos"],
                    row["strand"],
                    row["length"],
                    Json(row["metadata_json"] or {}),
                )
                for row in chunk
            ],
        )


def fetch_feature_id_map(cur, preprocess_id: int) -> dict[str, int]:
    cur.execute(
        """
        SELECT external_feature_id, feature_id
        FROM transcript_feature
        WHERE preprocess_id = %s
        """,
        (preprocess_id,),
    )
    return dict(cur.fetchall())


def insert_abundance_rows(cur, abundance_rows: list[tuple[int, int, float]]) -> None:
    chunk_size = 10000
    for start in range(0, len(abundance_rows), chunk_size):
        chunk = abundance_rows[start : start + chunk_size]
        cur.executemany(
            """
            INSERT INTO transcript_counts (sample_pk, feature_id, normalized_count)
            VALUES (%s, %s, %s)
            ON CONFLICT (sample_pk, feature_id) DO UPDATE SET
                normalized_count = EXCLUDED.normalized_count
            """,
            chunk,
        )


if __name__ == "__main__":
    main()