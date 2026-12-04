from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.db import build_analysis_tables, dump_json, make_output_dir  # noqa: E402
from analysis.plots import (  # noqa: E402
    save_contingency_heatmap,
    save_hierarchical_clustering,
    save_laplacian_eigenmap_plots,
    save_lda_plots,
    save_pca_plots,
    save_sample_correlation_heatmap,
    save_sample_distance_heatmap,
    save_top_variable_feature_heatmap,
)
from analysis.preprocess import (  # noqa: E402
    SAMPLE_NORMALIZED_ASSAYS,
    ZERO_IS_MISSING_ASSAYS,
    align_feature_table,
    filter_groupwise_missingness,
    filter_proteomics_features,
    fit_transform_matrices,
    pqn_normalize,
    zeros_to_missing,
)
from analysis.stats import (  # noqa: E402
    CONDITION_ADJ_TIME,
    agglomerative_cluster_against_labels,
    global_differential_analysis,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query BATDB and run first-pass omics analyses.")
    parser.add_argument("--assay-type", required=True, choices=["LP", "LN", "MP", "MN", "P", "T"])
    parser.add_argument("--preprocess-id", required=True, type=int)
    parser.add_argument("--output-root", default="out/analysis")

    parser.add_argument("--missing-group-cols", nargs="+", default=["condition", "time_hours"])
    parser.add_argument("--missing-min-prop", type=float, default=0.6)
    parser.add_argument("--missing-min-group-n", type=int, default=3)
    parser.add_argument("--missing-require-all-groups", dest="missing_require_all_groups", action="store_true")
    parser.add_argument("--missing-allow-any-group", dest="missing_require_all_groups", action="store_false")
    parser.set_defaults(missing_require_all_groups=True)

    parser.add_argument("--protein-min-peptides", type=int, default=None)
    parser.add_argument("--protein-min-n-pep", type=int, default=None)
    parser.add_argument("--protein-min-n-unique-pep", type=int, default=None)
    parser.add_argument("--protein-peptide-rule", choices=["any", "all"], default="any")

    parser.add_argument("--imputer", choices=["median", "knn", "two_step_label_agnostic"], default="two_step_label_agnostic")
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--two-step-noise-scale", type=float, default=0.01)
    parser.add_argument("--two-step-nan-threshold", type=float, default=0.5)
    parser.add_argument("--two-step-k", type=int, default=5)
    parser.add_argument("--two-step-random-state", type=int, default=42)
    parser.add_argument("--two-step-drop-all-nan-in-any-label", action="store_true")
    parser.add_argument("--label-col-for-two-step", default="group_label")

    parser.add_argument(
        "--zero-as-missing",
        choices=["auto", "yes", "no"],
        default="auto",
        help=(
            "Recode exact zeros as missing before filtering. 'auto' does so for the LC-MS and proteomics "
            "assays, where a zero is a non-detect, and not for transcript counts, where it is a measurement."
        ),
    )
    parser.add_argument(
        "--sample-normalization",
        choices=["auto", "none", "pqn"],
        default="auto",
        help=(
            "Per-sample scale normalisation applied after the missingness filter and before imputation. "
            "'auto' uses probabilistic quotient normalisation for the LC-MS assays (LP LN MP MN) and none "
            "for proteomics and transcriptomics, which arrive normalised."
        ),
    )

    parser.add_argument(
        "--global-factors",
        nargs="+",
        default=["group_label", "condition", "time_hours", CONDITION_ADJ_TIME],
        help=(
            f"Factors to test. {CONDITION_ADJ_TIME!r} is not a metadata column: it is the nested F test of "
            "condition within time (cell means versus time-only means)."
        ),
    )
    parser.add_argument("--global-method", choices=["anova", "kruskal"], default="anova")
    parser.add_argument("--top-heatmap-features", type=int, default=100)
    return parser.parse_args()


def save_tables(
    output_dir: Path,
    *,
    samples_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    raw_matrix_df: pd.DataFrame,
    filtered_matrix_df: pd.DataFrame,
    transformed_df: pd.DataFrame,
    scaled_df: pd.DataFrame,
) -> None:
    samples_df.to_csv(output_dir / "data" / "sample_metadata.csv", index=False)
    feature_df.to_csv(output_dir / "data" / "feature_metadata.csv", index=False)
    raw_matrix_df.to_csv(output_dir / "data" / "raw_abundance_matrix.csv")
    filtered_matrix_df.to_csv(output_dir / "data" / "filtered_abundance_matrix.csv")
    transformed_df.to_csv(output_dir / "data" / "transformed_matrix_log2_imputed.csv")
    scaled_df.to_csv(output_dir / "data" / "preprocessed_matrix_log2_imputed_scaled.csv")


def main() -> None:
    args = parse_args()

    samples_df, feature_df, raw_matrix_df, preprocess_info = build_analysis_tables(
        assay_type=args.assay_type,
        preprocess_id=args.preprocess_id,
    )
    output_dir = make_output_dir(args.output_root, args.assay_type, preprocess_info)

    samples_df.to_csv(output_dir / "data" / "sample_data.csv", index=False)
    feature_df.to_csv(output_dir / "data" / "feature_data.csv", index=False)
    raw_matrix_df.to_csv(output_dir / "data" / "raw_abundance_matrix.csv")

    feature_df_work = feature_df.copy()
    matrix_df_work = raw_matrix_df.copy()

    protein_default = args.protein_min_peptides
    protein_min_n_pep = args.protein_min_n_pep if args.protein_min_n_pep is not None else protein_default
    protein_min_n_unique_pep = (
        args.protein_min_n_unique_pep if args.protein_min_n_unique_pep is not None else protein_default
    )

    protein_filter_applied = False
    if args.assay_type == "P" and (protein_min_n_pep is not None or protein_min_n_unique_pep is not None):
        keep_feature_ids = filter_proteomics_features(
            feature_df_work,
            min_n_pep=protein_min_n_pep,
            min_n_unique_pep=protein_min_n_unique_pep,
            rule=args.protein_peptide_rule,
        )
        feature_df_work = feature_df_work[feature_df_work["feature_id"].isin(keep_feature_ids)].copy()
        matrix_df_work = matrix_df_work.loc[:, keep_feature_ids]
        protein_filter_applied = True

    zero_as_missing = (
        args.assay_type in ZERO_IS_MISSING_ASSAYS if args.zero_as_missing == "auto" else args.zero_as_missing == "yes"
    )
    n_zeros_recoded = 0
    if zero_as_missing:
        matrix_df_work, n_zeros_recoded = zeros_to_missing(matrix_df_work)

    missingness_filtered_df = filter_groupwise_missingness(
        matrix_df_work,
        samples_df=samples_df,
        group_cols=args.missing_group_cols,
        min_prop=args.missing_min_prop,
        min_group_n=args.missing_min_group_n,
        require_all_groups=args.missing_require_all_groups,
    )
    feature_df_work = feature_df_work[feature_df_work["feature_id"].isin(missingness_filtered_df.columns)].copy()

    sample_normalization = args.sample_normalization
    if sample_normalization == "auto":
        sample_normalization = "pqn" if args.assay_type in SAMPLE_NORMALIZED_ASSAYS else "none"
    if sample_normalization == "pqn":
        # Estimated on the features that survived the missingness filter, so the
        # dilution factors are not driven by sporadically detected peaks.
        missingness_filtered_df, pqn_factors = pqn_normalize(missingness_filtered_df)
        pqn_factors.rename_axis("sample_id").reset_index().to_csv(
            output_dir / "data" / "sample_normalization_factors.csv", index=False
        )

    transformed_df, scaled_df, _, _ = fit_transform_matrices(
        missingness_filtered_df,
        samples_df=samples_df,
        label_col_for_two_step=args.label_col_for_two_step,
        imputer=args.imputer,
        knn_k=args.knn_k,
        two_step_noise_scale=args.two_step_noise_scale,
        two_step_nan_threshold=args.two_step_nan_threshold,
        two_step_k=args.two_step_k,
        two_step_random_state=args.two_step_random_state,
        two_step_drop_all_nan_in_any_label=args.two_step_drop_all_nan_in_any_label,
    )
    feature_df_final = align_feature_table(feature_df_work, transformed_df.columns)

    save_tables(
        output_dir,
        samples_df=samples_df,
        feature_df=feature_df_final,
        raw_matrix_df=raw_matrix_df,
        filtered_matrix_df=missingness_filtered_df,
        transformed_df=transformed_df,
        scaled_df=scaled_df,
    )

    manifest = {
        "assay_type": args.assay_type,
        "preprocess_info": preprocess_info,
        "analysis_parameters": {
            "missing_group_cols": args.missing_group_cols,
            "missing_min_prop": args.missing_min_prop,
            "missing_min_group_n": args.missing_min_group_n,
            "missing_require_all_groups": args.missing_require_all_groups,
            "protein_filter_applied": protein_filter_applied,
            "protein_min_n_pep": protein_min_n_pep,
            "protein_min_n_unique_pep": protein_min_n_unique_pep,
            "protein_peptide_rule": args.protein_peptide_rule,
            "zero_as_missing": bool(zero_as_missing),
            "n_zeros_recoded_as_missing": int(n_zeros_recoded),
            "sample_normalization": sample_normalization,
            "imputer": args.imputer,
            "knn_k": args.knn_k,
            "two_step_noise_scale": args.two_step_noise_scale,
            "two_step_nan_threshold": args.two_step_nan_threshold,
            "two_step_k": args.two_step_k,
            "two_step_random_state": args.two_step_random_state,
            "two_step_drop_all_nan_in_any_label": args.two_step_drop_all_nan_in_any_label,
            "label_col_for_two_step": args.label_col_for_two_step,
            "global_factors": args.global_factors,
            "global_method": args.global_method,
        },
        "counts": {
            "n_samples": int(samples_df.shape[0]),
            "n_features_initial": int(raw_matrix_df.shape[1]),
            "n_features_after_missingness": int(missingness_filtered_df.shape[1]),
            "n_features_after_preprocess": int(transformed_df.shape[1]),
        },
    }
    dump_json(manifest, output_dir / "analysis_manifest.json")

    scores_df, explained_df = save_pca_plots(
        scaled_df,
        samples_df=samples_df,
        out_dir=output_dir / "plots",
        color_columns=("condition", "time_hours", "group_label"),
    )
    scores_df.to_csv(output_dir / "stats" / "pca_scores.csv", index=False)
    explained_df.to_csv(output_dir / "stats" / "pca_explained_variance.csv", index=False)


    laplacian_df = save_laplacian_eigenmap_plots(
        scaled_df,
        samples_df=samples_df,
        out_dir=output_dir / "plots",
        color_columns=("condition", "time_hours", "group_label"),
    )
    laplacian_df.to_csv(output_dir / "stats" / "laplacian_eigenmap_coordinates.csv", index=False)

    lda_df, lda_explained_df = save_lda_plots(
        scaled_df,
        samples_df=samples_df,
        out_dir=output_dir / "plots",
        color_columns=("condition", "time_hours", "group_label"),
        label_col="group_label",
    )
    lda_df.to_csv(output_dir / "stats" / "lda_scores.csv", index=False)
    lda_explained_df.to_csv(output_dir / "stats" / "lda_explained_variance.csv", index=False)

    corr_df = save_sample_correlation_heatmap(
        scaled_df,
        samples_df=samples_df,
        path=output_dir / "plots" / "sample_correlation_heatmap.png",
    )
    corr_df.to_csv(output_dir / "stats" / "sample_correlation_matrix.csv")

    distance_df = save_sample_distance_heatmap(
        scaled_df,
        path=output_dir / "plots" / "sample_distance_heatmap.png",
    )
    distance_df.to_csv(output_dir / "stats" / "sample_distance_matrix.csv")

    dendro_order_df = save_hierarchical_clustering(
        scaled_df,
        samples_df=samples_df,
        path=output_dir / "plots" / "hierarchical_clustering_dendrogram.png",
    )
    dendro_order_df.to_csv(output_dir / "stats" / "hierarchical_clustering_leaf_order.csv", index=False)

    heatmap_df = save_top_variable_feature_heatmap(
        scaled_df,
        samples_df=samples_df,
        path=output_dir / "plots" / "top_variable_features_heatmap.png",
        top_n=args.top_heatmap_features,
    )
    heatmap_df.to_csv(output_dir / "stats" / "top_variable_features_heatmap_matrix.csv")

    assignments_df, cluster_metrics, contingency_df = agglomerative_cluster_against_labels(
        scaled_df,
        samples_df=samples_df,
        label_col="group_label",
    )
    assignments_df.to_csv(output_dir / "stats" / "agglomerative_cluster_assignments.csv", index=False)
    pd.DataFrame([cluster_metrics.__dict__]).to_csv(
        output_dir / "stats" / "agglomerative_cluster_metrics.csv", index=False
    )
    contingency_df.to_csv(output_dir / "stats" / "agglomerative_cluster_vs_group_label.csv")
    save_contingency_heatmap(
        contingency_df,
        path=output_dir / "plots" / "agglomerative_cluster_vs_group_label.png",
        title="Agglomerative clusters vs group_label",
    )

    for factor_col in args.global_factors:
        if factor_col == CONDITION_ADJ_TIME:
            if not {"condition", "time_hours"}.issubset(samples_df.columns):
                continue
        elif factor_col not in samples_df.columns:
            continue
        diff_df = global_differential_analysis(
            transformed_df,
            samples_df=samples_df,
            feature_df=feature_df_final,
            factor_col=factor_col,
            method=args.global_method,
        )
        diff_df.to_csv(output_dir / "stats" / f"global_differential_{factor_col}.csv", index=False)

    print(json.dumps({"output_dir": str(output_dir), **manifest["counts"]}, indent=2))


if __name__ == "__main__":
    main()
