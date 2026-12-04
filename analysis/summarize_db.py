from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.db import get_connection  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize BATDB sample counts and available preprocessing runs.")
    parser.add_argument("--output-csv", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with get_connection() as conn:
        sample_summary = pd.read_sql_query(
            """
            SELECT condition, time_hours, group_label, COUNT(*) AS n_samples
            FROM sample
            GROUP BY condition, time_hours, group_label
            ORDER BY condition, time_hours, group_label
            """,
            conn,
        )
        run_summary = pd.read_sql_query(
            """
            SELECT preprocess_id, assay_type, run_name, release_label, created_at
            FROM preprocessing_run
            ORDER BY assay_type, preprocess_id
            """,
            conn,
        )

    payload = {
        "sample_summary": sample_summary.to_dict(orient="records"),
        "preprocessing_runs": run_summary.to_dict(orient="records"),
    }
    print(json.dumps(payload, indent=2, default=str))

    if args.output_csv:
        out = Path(args.output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        sample_summary.to_csv(out.with_name(out.stem + "_samples.csv"), index=False)
        run_summary.to_csv(out.with_name(out.stem + "_preprocess_runs.csv"), index=False)


if __name__ == "__main__":
    main()
