from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.db import build_analysis_tables, make_output_dir  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export assay data from BATDB to matrices/metadata CSVs.")
    parser.add_argument("--assay-type", required=True, choices=["LP", "LN", "MP", "MN", "P", "T"])
    parser.add_argument("--preprocess-id", required=True, type=int)
    parser.add_argument("--output-root", default="out/analysis")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples_df, feature_df, matrix_df, preprocess_info = build_analysis_tables(
        assay_type=args.assay_type,
        preprocess_id=args.preprocess_id,
    )
    output_dir = make_output_dir(args.output_root, args.assay_type, preprocess_info)
    samples_df.to_csv(output_dir / "data" / "sample_metadata.csv", index=False)
    feature_df.to_csv(output_dir / "data" / "feature_metadata.csv", index=False)
    matrix_df.to_csv(output_dir / "data" / "raw_abundance_matrix.csv")
    print(output_dir)


if __name__ == "__main__":
    main()
