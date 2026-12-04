from __future__ import annotations

import argparse
import json

from common import ALLOWED_ASSAYS, get_connection, load_json_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Register or update one preprocessing run for one assay type.")
    parser.add_argument("--assay-type", required=True, choices=ALLOWED_ASSAYS)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--description", default=None)
    parser.add_argument("--software-name", default=None)
    parser.add_argument("--software-version", default=None)
    parser.add_argument("--git-commit", default=None)
    parser.add_argument("--created-by", default=None)
    parser.add_argument("--params-json", default=None)
    parser.add_argument("--is-release", action="store_true")
    parser.add_argument("--release-label", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = load_json_file(args.params_json)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO preprocessing_run (
                    assay_type,
                    run_name,
                    description,
                    software_name,
                    software_version,
                    git_commit,
                    parameter_json,
                    created_by,
                    is_release,
                    release_label
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                ON CONFLICT (assay_type, run_name)
                DO UPDATE SET
                    description = EXCLUDED.description,
                    software_name = EXCLUDED.software_name,
                    software_version = EXCLUDED.software_version,
                    git_commit = EXCLUDED.git_commit,
                    parameter_json = EXCLUDED.parameter_json,
                    created_by = EXCLUDED.created_by,
                    is_release = EXCLUDED.is_release,
                    release_label = EXCLUDED.release_label
                RETURNING preprocess_id
                """,
                (
                    args.assay_type,
                    args.run_name,
                    args.description,
                    args.software_name,
                    args.software_version,
                    args.git_commit,
                    json.dumps(params),
                    args.created_by,
                    args.is_release,
                    args.release_label,
                ),
            )
            preprocess_id = cur.fetchone()[0]
        conn.commit()

    print(preprocess_id)


if __name__ == "__main__":
    main()
