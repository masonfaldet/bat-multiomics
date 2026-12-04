from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from scipy import linalg, stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering
from sklearn.covariance import GraphicalLasso, GraphicalLassoCV
from sklearn.manifold import MDS
from sklearn.preprocessing import StandardScaler

if __package__ in {None, ""}:
    # Allows the script to be dropped into BATDB/analysis/ and run directly.
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.stats import (  # noqa: E402
    CONDITION_ADJ_TIME,
    benjamini_hochberg,
    cell_labels,
    merge_control_labels,
    nested_anova,
)


ASSAY_CHOICES = ["LP", "LN", "MP", "MN", "P", "T"]
NETWORK_GROUP_CHOICES = ["group_label", "condition", "time_hours"]
# Factors the features can be ranked on. CONDITION_ADJ_TIME is the nested F
# test of condition within time; it has no metadata column of its own.
GROUP_CHOICES = NETWORK_GROUP_CHOICES + [CONDITION_ADJ_TIME]
ADJ_CHOICES = ["spearman", "partial_correlation"]

# Minimum group size for a within-group network. The smallest two-sided
# p-value a Spearman correlation can attain is 2/n! (1/60 at n = 5), which
# cannot pass a multiplicity correction over ~10^4 feature pairs.
MIN_NETWORK_SAMPLES = 8
# Exact permutation p-values are used up to this n; beyond it the t
# approximation is accurate.
EXACT_SPEARMAN_MAX_N = 9
COHERENCE_DRAWS = 1000


EIGENMAP_SIGMA_QUANTILE = 0.50
GRAPH_LAYOUT_MIN_DIST = 0.10
GRAPH_LAYOUT_STEP = 0.015
GRAPH_LAYOUT_MAX_ITER = 500
MODULE_TARGET_SIZE = 12
MODULE_MIN_SIZE = 2

# 13-C minus 12-C. An M+1 isotopologue sits this far above its monoisotopic peak
# for a singly charged ion, and half that for a doubly charged one.
NEUTRON_MASS_DIFF = 1.0033548
ISOTOPE_MZ_TOL = 0.012
ISOTOPE_RT_TOL = 0.05
ISOTOPE_MIN_CORR = 0.90
ISOTOPE_MAX_CHARGE = 2
ISOTOPE_MAX_STEPS = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build group-specific multi-assay feature association networks from BATDB analysis runs. "
            "For each assay, the script reads a global differential analysis CSV, selects the top-k "
            "features for the requested grouping factor, aligns samples across assays, and builds a "
            "single combined network over all selected features. Differential networks are computed "
            "for every pair of groups. In addition to network plots, the script writes Laplacian "
            "Eigenmap plots derived from the same correlation information used to build graph weights."
        )
    )
    parser.add_argument(
        "--assay",
        required=True,
        nargs="+",
        choices=ASSAY_CHOICES,
        help="One or more assays, e.g. --assay LP LN T",
    )
    parser.add_argument(
        "--global-differential-analysis",
        required=True,
        nargs="+",
        help=(
            "One global differential analysis CSV per assay, in the same order as --assay. "
            "Example: --assay LP LN --global-differential-analysis path/to/lp.csv path/to/ln.csv"
        ),
    )
    parser.add_argument("--top-k", required=True, type=int)
    parser.add_argument(
        "--group-by",
        required=True,
        choices=GROUP_CHOICES,
        help=(
            "Factor the per-assay differential CSVs were computed for, i.e. the feature-selection factor. "
            f"{CONDITION_ADJ_TIME!r} selects on the time-adjusted infection effect."
        ),
    )
    parser.add_argument(
        "--network-group-by",
        choices=NETWORK_GROUP_CHOICES,
        default=None,
        help=(
            "Sample metadata column that defines the within-group networks. Defaults to --group-by, or to "
            f"'condition' when --group-by is {CONDITION_ADJ_TIME!r}."
        ),
    )
    parser.add_argument(
        "--min-network-samples",
        type=int,
        default=MIN_NETWORK_SAMPLES,
        help="Groups with fewer samples are skipped: their correlation network is not estimable.",
    )
    parser.add_argument(
        "--coherence-draws",
        type=int,
        default=COHERENCE_DRAWS,
        help="Random same-size feature sets drawn per module size for the module coherence null (0 disables).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for the module coherence null.")
    parser.add_argument("--adjacency", required=True, choices=ADJ_CHOICES)
    parser.add_argument(
        "--collapse-isotopologues",
        action="store_true",
        help=(
            "For assays with m/z and retention time, collapse each 13-C isotopologue series to its "
            "monoisotopic peak before ranking. Without this, an M and its M+1 enter the network as two "
            "features, correlate near-perfectly by construction, and inflate module density."
        ),
    )
    parser.add_argument("--isotope-mz-tol", type=float, default=ISOTOPE_MZ_TOL)
    parser.add_argument("--isotope-rt-tol", type=float, default=ISOTOPE_RT_TOL)
    parser.add_argument("--isotope-min-corr", type=float, default=ISOTOPE_MIN_CORR)
    parser.add_argument("--isotope-max-charge", type=int, default=ISOTOPE_MAX_CHARGE)
    parser.add_argument("--module-target-size", type=int, default=MODULE_TARGET_SIZE)
    parser.add_argument("--module-min-size", type=int, default=MODULE_MIN_SIZE)
    parser.add_argument("--module-score-method", choices=["pc1", "mean_z"], default="pc1")
    parser.add_argument(
        "--module-test-factors",
        nargs="+",
        default=["condition", "time_hours", "group_label"],
        help="Sample metadata columns to test against the derived module scores.",
    )
    parser.add_argument(
        "--module-test-method",
        choices=["anova", "kruskal"],
        default="anova",
        help="Association test used for module scores versus metadata factors.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Optional output directory. Defaults to a folder under the first analysis run root: "
            "<analysis_run_root>/stats/network_analysis/<assays>_<group_by>_<adjacency>_top<k>."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    assays = list(args.assay)
    global_diff_paths = [Path(p).resolve() for p in args.global_differential_analysis]

    if len(assays) != len(global_diff_paths):
        raise ValueError(
            "The number of assays must match the number of --global-differential-analysis paths. "
            f"Got {len(assays)} assays and {len(global_diff_paths)} CSV paths."
        )

    assay_to_diff_path = dict(zip(assays, global_diff_paths))
    for assay, diff_path in assay_to_diff_path.items():
        if not diff_path.exists():
            raise FileNotFoundError(f"Global differential analysis file for assay {assay} not found: {diff_path}")

    default_network_group_by = "condition" if args.group_by == CONDITION_ADJ_TIME else args.group_by
    network_group_by = args.network_group_by or default_network_group_by

    if args.output_dir is None:
        first_root = infer_analysis_root(global_diff_paths[0])
        assays_slug = "__".join(slugify(a) for a in assays)
        run_name = f"{assays_slug}_{args.group_by}"
        if network_group_by != default_network_group_by:
            run_name += f"_net-{network_group_by}"
        run_name += f"_{args.adjacency}_top{args.top_k}"
        if args.collapse_isotopologues:
            run_name += "_deiso"
        out_dir = first_root / "stats" / "network_analysis" / run_name
    else:
        out_dir = Path(args.output_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adjacency_matrices").mkdir(exist_ok=True)
    (out_dir / "plots").mkdir(exist_ok=True)
    (out_dir / "selected_features").mkdir(exist_ok=True)
    (out_dir / "modules").mkdir(exist_ok=True)
    (out_dir / "modules" / "assignments").mkdir(exist_ok=True)
    (out_dir / "modules" / "summaries").mkdir(exist_ok=True)
    (out_dir / "modules" / "scores").mkdir(exist_ok=True)

    (
        selected_df,
        X_df,
        samples_df,
        sample_metadata_sources,
        matrix_sources,
        analysis_roots,
        assay_feature_counts,
        dropped_samples_by_assay,
        isotope_report,
        isotope_counts,
    ) = load_multi_assay_inputs(
        assays=assays,
        assay_to_diff_path=assay_to_diff_path,
        top_k=args.top_k,
        group_by=args.group_by,
        network_group_by=network_group_by,
        collapse_isotopes=args.collapse_isotopologues,
        isotope_mz_tol=args.isotope_mz_tol,
        isotope_rt_tol=args.isotope_rt_tol,
        isotope_min_corr=args.isotope_min_corr,
        isotope_max_charge=args.isotope_max_charge,
    )

    selected_df.to_csv(out_dir / "selected_features" / "top_features.csv", index=False)
    if args.collapse_isotopologues:
        if not isotope_report.empty:
            isotope_report.to_csv(out_dir / "selected_features" / "collapsed_isotopologues.csv", index=False)
        print(
            "Collapsed isotopologues before ranking: "
            + (", ".join(f"{a} -{n}" for a, n in sorted(isotope_counts.items())) or "none")
        )

    X_scaled_df = standardize_matrix_df(X_df)

    feature_labels = selected_df["network_feature_id"].astype(str).tolist()
    feature_assays = selected_df["assay"].astype(str).tolist()
    groups = ordered_groups(samples_df[network_group_by])
    group_key = samples_df[network_group_by].astype(str)
    coherence_rng = np.random.default_rng(args.seed)

    adjacency_by_group: dict[str, np.ndarray] = {}
    thresholded_by_group: dict[str, np.ndarray] = {}
    threshold_meta_by_group: dict[str, dict[str, float | int | str | None]] = {}
    eigenmap_by_group: dict[str, np.ndarray] = {}
    skipped_groups: dict[str, str] = {}

    for group_value in groups:
        # Compared as strings: ordered_groups returns strings, and a numeric
        # column such as time_hours would otherwise never match.
        mask = group_key == str(group_value)
        sample_ids = samples_df.loc[mask, "sample_id"].tolist()
        X_group = X_df.loc[sample_ids].to_numpy(dtype=float)

        if len(sample_ids) < int(args.min_network_samples):
            skipped_groups[str(group_value)] = (
                f"{len(sample_ids)} samples < --min-network-samples {int(args.min_network_samples)}: "
                "a correlation network is not estimable at this group size."
            )
            continue

        try:
            if args.adjacency == "spearman":
                adjacency, thresholded, meta = compute_spearman_network(X_group)
            else:
                adjacency, thresholded, meta = compute_partial_correlation_network(X_group)
        except ValueError as exc:
            skipped_groups[str(group_value)] = str(exc)
            continue

        label = slugify(str(group_value))
        adjacency_by_group[str(group_value)] = adjacency
        thresholded_by_group[str(group_value)] = thresholded
        eigenmap_by_group[str(group_value)] = compute_laplacian_eigenmap_positions_from_correlation(adjacency)
        meta["group"] = str(group_value)
        meta["n_samples"] = int(len(sample_ids))
        threshold_meta_by_group[str(group_value)] = meta

        save_matrix_csv(adjacency, feature_labels, out_dir / "adjacency_matrices" / f"adjacency_{label}.csv")
        save_matrix_csv(
            thresholded,
            feature_labels,
            out_dir / "adjacency_matrices" / f"adjacency_thresholded_{label}.csv",
        )

    if not thresholded_by_group:
        raise RuntimeError(
            "No group-specific networks could be computed. "
            f"Skipped groups: {json.dumps(skipped_groups, indent=2)}"
        )

    graph_positions = compute_shared_graph_positions(list(thresholded_by_group.values()))

    module_assignment_frames: list[pd.DataFrame] = []
    module_summary_frames: list[pd.DataFrame] = []
    module_loading_frames: list[pd.DataFrame] = []
    module_score_long_frames: list[pd.DataFrame] = []
    module_association_frames: list[pd.DataFrame] = []
    module_score_wide = samples_df.set_index("sample_id").loc[X_scaled_df.index].reset_index().copy()

    for group_value, matrix in thresholded_by_group.items():
        assignments_df, summary_df = detect_modules_from_network(
            matrix=matrix,
            selected_df=selected_df,
            group_value=str(group_value),
            module_min_size=args.module_min_size,
            module_target_size=args.module_target_size,
        )
        retained_for_coherence = assignments_df[assignments_df["module_retained"].fillna(False)]
        if int(args.coherence_draws) > 0 and not retained_for_coherence.empty and not summary_df.empty:
            coherence_df = module_coherence_table(
                assignments_df=retained_for_coherence,
                X_scaled_df=X_scaled_df,
                n_draws=int(args.coherence_draws),
                rng=coherence_rng,
            )
            summary_df = summary_df.merge(coherence_df, on="module_id", how="left")

        module_assignment_frames.append(assignments_df)
        module_summary_frames.append(summary_df)
        assignments_df.to_csv(
            out_dir / "modules" / "assignments" / f"module_assignments_{slugify(group_value)}.csv",
            index=False,
        )
        summary_df.to_csv(
            out_dir / "modules" / "summaries" / f"module_summary_{slugify(group_value)}.csv",
            index=False,
        )

        retained_assignments = assignments_df[assignments_df["module_retained"].fillna(False)].copy()
        if not retained_assignments.empty:
            group_score_wide, group_score_long, group_loadings = compute_module_scores(
                assignments_df=retained_assignments,
                X_scaled_df=X_scaled_df,
                samples_df=samples_df,
                score_method=args.module_score_method,
            )
            for score_col in [c for c in group_score_wide.columns if c not in samples_df.columns and c != "sample_id"]:
                module_score_wide[score_col] = group_score_wide[score_col].to_numpy()
            module_score_long_frames.append(group_score_long)
            module_loading_frames.append(group_loadings)

            assoc_df = compute_module_associations(
                module_score_long_df=group_score_long,
                module_summary_df=summary_df,
                module_test_factors=args.module_test_factors,
                method=args.module_test_method,
            )
            if not assoc_df.empty:
                module_association_frames.append(assoc_df)

    for group_value, matrix in thresholded_by_group.items():
        plot_weighted_graph(
            matrix,
            feature_ids=feature_labels,
            feature_assays=feature_assays,
            positions=graph_positions,
            title=(
                f"{'/'.join(assays)} {args.adjacency.replace('_', ' ')} network\n"
                f"selected on {args.group_by}, {network_group_by}={group_value}, top_k_per_assay={args.top_k}"
            ),
            output_path=out_dir / "plots" / f"network_{slugify(group_value)}.png",
            subtitle=threshold_summary_string(threshold_meta_by_group[group_value]),
            signed=True,
        )
        plot_embedding(
            positions=eigenmap_by_group[group_value],
            feature_ids=feature_labels,
            feature_assays=feature_assays,
            title=(
                f"Laplacian Eigenmap\n"
                f"selected on {args.group_by}, {network_group_by}={group_value}, adjacency={args.adjacency}"
            ),
            output_path=out_dir / "plots" / f"laplacian_eigenmap_{slugify(group_value)}.png",
            subtitle=(
                "Built from the same correlation matrix used to define graph weights "
                "via a correlation-derived affinity."
            ),
        )

    diff_meta: dict[str, dict[str, float | int]] = {}
    diff_eigenmap_meta: dict[str, dict[str, float | int]] = {}
    group_names = list(thresholded_by_group)

    for g1, g2 in itertools.combinations(group_names, 2):
        raw_diff = adjacency_by_group[g1] - adjacency_by_group[g2]
        diff = threshold_difference_matrix(thresholded_by_group[g1] - thresholded_by_group[g2])
        name = f"{slugify(g1)}_minus_{slugify(g2)}"

        save_matrix_csv(diff, feature_labels, out_dir / "adjacency_matrices" / f"differential_{name}.csv")
        plot_weighted_graph(
            diff,
            feature_ids=feature_labels,
            feature_assays=feature_assays,
            positions=graph_positions,
            title=f"Differential network: {g1} minus {g2}",
            output_path=out_dir / "plots" / f"differential_{name}.png",
            subtitle="Red = stronger in first group; blue = stronger in second group",
            signed=True,
        )

        diff_positions = compute_laplacian_eigenmap_positions_from_correlation(raw_diff)
        plot_embedding(
            positions=diff_positions,
            feature_ids=feature_labels,
            feature_assays=feature_assays,
            title=f"Differential Laplacian Eigenmap: {g1} minus {g2}",
            output_path=out_dir / "plots" / f"laplacian_eigenmap_differential_{name}.png",
            subtitle="Uses the pairwise differential correlation structure.",
        )

        diff_meta[f"{g1} - {g2}"] = differential_summary(diff)
        diff_eigenmap_meta[f"{g1} - {g2}"] = differential_summary(raw_diff)

    module_assignments_all = pd.concat(module_assignment_frames, ignore_index=True) if module_assignment_frames else pd.DataFrame()
    module_summary_all = pd.concat(module_summary_frames, ignore_index=True) if module_summary_frames else pd.DataFrame()
    module_scores_long_all = pd.concat(module_score_long_frames, ignore_index=True) if module_score_long_frames else pd.DataFrame()
    module_loadings_all = pd.concat(module_loading_frames, ignore_index=True) if module_loading_frames else pd.DataFrame()
    module_associations_all = pd.concat(module_association_frames, ignore_index=True) if module_association_frames else pd.DataFrame()

    if not module_assignments_all.empty:
        module_assignments_all.to_csv(out_dir / "modules" / "module_assignments_all_groups.csv", index=False)
    if not module_summary_all.empty:
        module_summary_all.to_csv(out_dir / "modules" / "module_summary_all_groups.csv", index=False)
    if not module_loadings_all.empty:
        module_loadings_all.to_csv(out_dir / "modules" / "module_feature_loadings.csv", index=False)
    if not module_scores_long_all.empty:
        module_scores_long_all.to_csv(out_dir / "modules" / "scores" / "module_scores_long.csv", index=False)
    module_score_wide.to_csv(out_dir / "modules" / "scores" / "module_scores_wide.csv", index=False)
    if not module_associations_all.empty:
        module_associations_all.to_csv(out_dir / "modules" / "module_score_associations.csv", index=False)

    manifest = {
        "assays": assays,
        "group_by": args.group_by,
        "selection_factor": args.group_by,
        "network_group_by": network_group_by,
        "min_network_samples": int(args.min_network_samples),
        "adjacency": args.adjacency,
        "top_k_per_assay": int(args.top_k),
        "n_total_features": int(len(feature_labels)),
        "analysis_roots_by_assay": analysis_roots,
        "global_differential_analysis_by_assay": {k: str(v) for k, v in assay_to_diff_path.items()},
        "matrix_source_by_assay": matrix_sources,
        "sample_metadata_source_by_assay": sample_metadata_sources,
        "selected_feature_counts_by_assay": assay_feature_counts,
        "dropped_samples_by_assay": dropped_samples_by_assay,
        "selected_feature_ids": feature_labels,
        "ranking_rule": ["q_value ascending", "p_value ascending", "effect_size descending", "missing_fraction ascending"],
        "isotopologue_collapsing": {
            "enabled": bool(args.collapse_isotopologues),
            "mz_tol": float(args.isotope_mz_tol),
            "rt_tol": float(args.isotope_rt_tol),
            "min_correlation": float(args.isotope_min_corr),
            "max_charge": int(args.isotope_max_charge),
            "features_dropped_by_assay": isotope_counts,
        },
        "groups_used": group_names,
        "skipped_groups": skipped_groups,
        "thresholding": threshold_meta_by_group,
        "module_pipeline": {
            "module_target_size": int(args.module_target_size),
            "module_min_size": int(args.module_min_size),
            "module_score_method": args.module_score_method,
            "module_test_factors": list(args.module_test_factors),
            "module_test_method": args.module_test_method,
            "coherence_draws": int(args.coherence_draws),
            "coherence_seed": int(args.seed),
            "n_retained_modules": int(module_summary_all["module_retained"].fillna(False).sum()) if not module_summary_all.empty else 0,
        },
        "pairwise_differential_summary": diff_meta,
        "pairwise_raw_differential_summary": diff_eigenmap_meta,
    }
    with open(out_dir / "network_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)

    print(f"Wrote network analysis to: {out_dir}")


def load_multi_assay_inputs(
    *,
    assays: list[str],
    assay_to_diff_path: dict[str, Path],
    top_k: int,
    group_by: str,
    network_group_by: str | None = None,
    collapse_isotopes: bool = False,
    isotope_mz_tol: float = ISOTOPE_MZ_TOL,
    isotope_rt_tol: float = ISOTOPE_RT_TOL,
    isotope_min_corr: float = ISOTOPE_MIN_CORR,
    isotope_max_charge: int = ISOTOPE_MAX_CHARGE,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, str],
    dict[str, str],
    dict[str, str],
    dict[str, int],
    dict[str, list[str]],
    pd.DataFrame,
    dict[str, int],
]:
    # `group_by` is the selection factor; `network_group_by` is the metadata
    # column the samples are split on. They coincide unless stated otherwise.
    network_group_by = network_group_by or group_by
    selected_frames: list[pd.DataFrame] = []
    isotope_reports: list[pd.DataFrame] = []
    isotope_counts: dict[str, int] = {}
    matrix_by_assay: dict[str, pd.DataFrame] = {}
    metadata_by_assay: dict[str, pd.DataFrame] = {}
    sample_metadata_sources: dict[str, str] = {}
    matrix_sources: dict[str, str] = {}
    analysis_roots: dict[str, str] = {}
    assay_feature_counts: dict[str, int] = {}

    for assay in assays:
        global_diff_path = assay_to_diff_path[assay]
        analysis_root = infer_analysis_root(global_diff_path)
        data_dir = analysis_root / "data"
        if not data_dir.exists():
            raise FileNotFoundError(f"Expected analysis data directory next to stats folder: {data_dir}")

        sample_metadata_path = data_dir / "sample_metadata.csv"
        matrix_path = data_dir / "transformed_matrix_log2_imputed.csv"
        if not sample_metadata_path.exists():
            raise FileNotFoundError(f"Missing sample metadata CSV for assay {assay}: {sample_metadata_path}")
        if not matrix_path.exists():
            raise FileNotFoundError(f"Missing transformed matrix CSV for assay {assay}: {matrix_path}")

        matrix_df = pd.read_csv(matrix_path, index_col=0)
        matrix_df.index = matrix_df.index.astype(str)
        matrix_df.columns = matrix_df.columns.astype(str)

        global_df = pd.read_csv(global_diff_path)
        if collapse_isotopes:
            n_before = int(global_df.shape[0])
            global_df, dropped_report = collapse_isotopologues(
                global_df,
                matrix_df,
                assay=assay,
                mz_tol=isotope_mz_tol,
                rt_tol=isotope_rt_tol,
                min_corr=isotope_min_corr,
                max_charge=isotope_max_charge,
            )
            isotope_reports.append(dropped_report)
            isotope_counts[assay] = n_before - int(global_df.shape[0])

        selected_df = select_top_features(global_df, top_k, group_by)
        selected_df.insert(0, "assay", assay)
        selected_df["feature_id"] = selected_df["feature_id"].astype(str)
        selected_df["network_feature_id"] = selected_df["assay"].astype(str) + ":" + selected_df["feature_id"].astype(str)
        selected_frames.append(selected_df)
        assay_feature_counts[assay] = int(selected_df.shape[0])

        missing_features = [f for f in selected_df["feature_id"].tolist() if f not in matrix_df.columns]
        if missing_features:
            raise ValueError(
                f"The selected global differential features for assay {assay} are not present in "
                f"transformed_matrix_log2_imputed.csv. Missing examples: {missing_features[:10]}"
            )

        matrix_df = matrix_df.loc[:, selected_df["feature_id"].tolist()].copy()
        matrix_df.columns = selected_df["network_feature_id"].tolist()
        matrix_by_assay[assay] = matrix_df

        samples_df = pd.read_csv(sample_metadata_path)
        samples_df["sample_id"] = samples_df["sample_id"].astype(str)
        if network_group_by not in samples_df.columns:
            raise ValueError(
                f"Sample metadata for assay {assay} does not contain the network grouping column {network_group_by!r}."
            )
        metadata_by_assay[assay] = samples_df.copy()

        sample_metadata_sources[assay] = str(sample_metadata_path)
        matrix_sources[assay] = str(matrix_path)
        analysis_roots[assay] = str(analysis_root)

    common_sample_ids = sorted(set.intersection(*(set(df.index) for df in matrix_by_assay.values())))
    if not common_sample_ids:
        raise ValueError("No overlapping sample_ids were found across the requested assays.")

    dropped_samples_by_assay: dict[str, list[str]] = {}
    for assay, matrix_df in matrix_by_assay.items():
        dropped = sorted(set(matrix_df.index) - set(common_sample_ids))
        dropped_samples_by_assay[assay] = dropped
        matrix_by_assay[assay] = matrix_df.loc[common_sample_ids].copy()

    base_assay = assays[0]
    base_meta = metadata_by_assay[base_assay].set_index("sample_id").loc[common_sample_ids].reset_index()
    base_meta[network_group_by] = normalized_group_labels(base_meta[network_group_by], network_group_by)

    for assay in assays[1:]:
        meta = metadata_by_assay[assay].set_index("sample_id").loc[common_sample_ids].reset_index()
        meta[network_group_by] = normalized_group_labels(meta[network_group_by], network_group_by)
        mismatch = base_meta[["sample_id", network_group_by]].merge(
            meta[["sample_id", network_group_by]],
            on="sample_id",
            how="inner",
            suffixes=("_base", "_current"),
        )
        bad = mismatch[
            mismatch[f"{network_group_by}_base"].astype(str) != mismatch[f"{network_group_by}_current"].astype(str)
        ]
        if not bad.empty:
            raise ValueError(
                f"Group labels for {network_group_by!r} are inconsistent between assays {base_assay} and {assay}. "
                f"Example sample_ids: {bad['sample_id'].head(10).tolist()}"
            )

    combined_matrix = pd.concat([matrix_by_assay[a] for a in assays], axis=1)
    combined_matrix = combined_matrix.loc[common_sample_ids]
    combined_matrix.index = combined_matrix.index.astype(str)

    selected_df = pd.concat(selected_frames, ignore_index=True)
    selected_df.insert(0, "network_rank", np.arange(1, len(selected_df) + 1))

    isotope_report = (
        pd.concat(isotope_reports, ignore_index=True) if isotope_reports else pd.DataFrame()
    )

    return (
        selected_df,
        combined_matrix,
        base_meta,
        sample_metadata_sources,
        matrix_sources,
        analysis_roots,
        assay_feature_counts,
        dropped_samples_by_assay,
        isotope_report,
        isotope_counts,
    )


def standardize_matrix_df(X_df: pd.DataFrame) -> pd.DataFrame:
    scaler = StandardScaler()
    values = scaler.fit_transform(X_df.to_numpy(dtype=float))
    return pd.DataFrame(values, index=X_df.index.copy(), columns=X_df.columns.copy())


def detect_modules_from_network(
    *,
    matrix: np.ndarray,
    selected_df: pd.DataFrame,
    group_value: str,
    module_min_size: int = MODULE_MIN_SIZE,
    module_target_size: int = MODULE_TARGET_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    matrix = np.asarray(matrix, dtype=float)
    abs_matrix = np.abs(matrix).copy()
    np.fill_diagonal(abs_matrix, 0.0)
    n_features = matrix.shape[0]

    assignments_df = selected_df.copy().reset_index(drop=True)
    assignments_df["network_group"] = str(group_value)
    assignments_df["node_index"] = np.arange(n_features)
    assignments_df["abs_degree"] = abs_matrix.sum(axis=1)
    assignments_df["signed_degree"] = matrix.sum(axis=1)

    if n_features == 0:
        assignments_df["component_id"] = []
        assignments_df["component_size"] = []
        assignments_df["module_id"] = []
        assignments_df["module_size"] = []
        assignments_df["module_retained"] = []
        return assignments_df, pd.DataFrame()

    graph = csr_matrix((abs_matrix > 0).astype(int))
    n_components, comp_labels = connected_components(graph, directed=False, return_labels=True)
    assignments_df["component_id"] = comp_labels

    component_sizes = pd.Series(comp_labels).value_counts().to_dict()
    assignments_df["component_size"] = assignments_df["component_id"].map(component_sizes).astype(int)
    assignments_df["module_id"] = pd.Series([pd.NA] * n_features, dtype="object")
    assignments_df["module_size"] = 0
    assignments_df["module_retained"] = False

    summary_rows: list[dict[str, object]] = []
    module_counter = 1

    for component_id in range(int(n_components)):
        component_idx = np.flatnonzero(comp_labels == component_id)
        component_size = int(component_idx.size)
        if component_size == 0:
            continue

        sub_labels = split_component_into_modules(
            abs_matrix[np.ix_(component_idx, component_idx)],
            target_size=module_target_size,
        )

        for sub_label in sorted(pd.unique(sub_labels).tolist()):
            local_mask = sub_labels == sub_label
            node_idx = component_idx[local_mask]
            module_size = int(node_idx.size)
            module_id = f"{slugify(group_value)}__M{module_counter:02d}"
            retained = module_size >= int(module_min_size)

            assignments_df.loc[node_idx, "module_id"] = module_id
            assignments_df.loc[node_idx, "module_size"] = module_size
            assignments_df.loc[node_idx, "module_retained"] = retained

            submatrix = matrix[np.ix_(node_idx, node_idx)]
            abs_submatrix = np.abs(submatrix)
            tri = np.triu_indices(module_size, k=1)
            abs_edges = abs_submatrix[tri]
            signed_edges = submatrix[tri]
            nonzero_abs = abs_edges[abs_edges > 0]
            mean_abs_weight = float(np.mean(nonzero_abs)) if nonzero_abs.size else 0.0
            density = float(np.mean(abs_edges > 0)) if abs_edges.size else 0.0
            fraction_positive = float(np.mean(signed_edges > 0)) if signed_edges.size else np.nan

            node_abs_degree = abs_submatrix.sum(axis=1)
            top_local_idx = int(np.argmax(node_abs_degree)) if module_size else 0
            top_feature = assignments_df.loc[node_idx[top_local_idx], "network_feature_id"]
            assay_counts = assignments_df.loc[node_idx, "assay"].astype(str).value_counts()

            summary_rows.append(
                {
                    "network_group": str(group_value),
                    "module_id": module_id,
                    "component_id": int(component_id),
                    "module_size": module_size,
                    "module_retained": bool(retained),
                    "mean_abs_weight": mean_abs_weight,
                    "edge_density": density,
                    "fraction_positive_edges": fraction_positive,
                    "top_hub_feature": top_feature,
                    "assays_present": "|".join(sorted(assignments_df.loc[node_idx, "assay"].astype(str).unique())),
                    "dominant_assay": assay_counts.index[0] if not assay_counts.empty else pd.NA,
                    "n_assays_present": int(assay_counts.shape[0]),
                }
            )
            module_counter += 1

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(["module_retained", "module_size", "module_id"], ascending=[False, False, True]).reset_index(drop=True)
    return assignments_df, summary_df


def split_component_into_modules(abs_submatrix: np.ndarray, *, target_size: int = MODULE_TARGET_SIZE) -> np.ndarray:
    abs_submatrix = np.asarray(abs_submatrix, dtype=float)
    n = abs_submatrix.shape[0]
    if n <= 1 or n <= max(1, int(target_size)):
        return np.zeros(n, dtype=int)

    distance = 1.0 - np.clip(abs_submatrix, 0.0, 1.0)
    np.fill_diagonal(distance, 0.0)

    n_clusters = max(1, int(math.ceil(n / max(1, int(target_size)))))
    if n_clusters >= n:
        return np.arange(n, dtype=int)

    try:
        model = AgglomerativeClustering(n_clusters=n_clusters, metric="precomputed", linkage="average")
        labels = model.fit_predict(distance)
        return np.asarray(labels, dtype=int)
    except Exception:
        return np.zeros(n, dtype=int)


def compute_module_scores(
    *,
    assignments_df: pd.DataFrame,
    X_scaled_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    score_method: str = "pc1",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base_samples = samples_df.set_index("sample_id").loc[X_scaled_df.index].reset_index().copy()
    score_wide = base_samples.copy()
    long_rows: list[dict[str, object]] = []
    loading_rows: list[dict[str, object]] = []

    for module_id, module_df in assignments_df.groupby("module_id", dropna=True):
        feature_ids = module_df["network_feature_id"].astype(str).tolist()
        X_module = X_scaled_df.loc[:, feature_ids].to_numpy(dtype=float)
        scores, loadings, method_used, explained = module_score_vector(X_module, preferred_method=score_method)
        score_wide[str(module_id)] = scores

        network_group = str(module_df["network_group"].iloc[0])
        assays_present = "|".join(sorted(module_df["assay"].astype(str).unique()))
        for sample_id, score in zip(X_scaled_df.index.tolist(), scores.tolist()):
            row = {
                "sample_id": sample_id,
                "network_group": network_group,
                "module_id": str(module_id),
                "module_size": int(module_df.shape[0]),
                "assays_present": assays_present,
                "score_method": method_used,
                "score_explained_variance_ratio": explained,
                "module_score": float(score),
            }
            for col in base_samples.columns:
                if col != "sample_id":
                    row[col] = base_samples.loc[base_samples["sample_id"] == sample_id, col].iloc[0]
            long_rows.append(row)

        for feature_id, loading in zip(feature_ids, loadings.tolist()):
            feature_row = module_df.loc[module_df["network_feature_id"] == feature_id].iloc[0]
            loading_rows.append(
                {
                    "network_group": network_group,
                    "module_id": str(module_id),
                    "network_feature_id": feature_id,
                    "feature_id": str(feature_row["feature_id"]),
                    "assay": str(feature_row["assay"]),
                    "feature_loading": float(loading),
                    "loading_abs": float(abs(loading)),
                    "score_method": method_used,
                    "score_explained_variance_ratio": explained,
                }
            )

    score_long = pd.DataFrame(long_rows)
    loadings_df = pd.DataFrame(loading_rows)
    return score_wide, score_long, loadings_df


def module_score_vector(X_module: np.ndarray, *, preferred_method: str = "pc1") -> tuple[np.ndarray, np.ndarray, str, float]:
    X_module = np.asarray(X_module, dtype=float)
    n_samples, n_features = X_module.shape
    if n_features == 0:
        raise ValueError("Cannot compute a module score for an empty module.")

    centered = X_module - X_module.mean(axis=0, keepdims=True)

    if preferred_method == "mean_z" or n_features == 1:
        scores = np.mean(X_module, axis=1)
        loadings = np.ones(n_features, dtype=float) / math.sqrt(n_features)
        return scores, loadings, "mean_z" if n_features > 1 else "single_feature", 1.0

    try:
        _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
        loading = vh[0].astype(float)
        # NumPy 2.0 on Apple Accelerate raises spurious floating-point flags
        # from matmul on finite inputs; the product itself is correct.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scores = centered @ loading
        reference = np.mean(X_module, axis=1)
        if np.std(reference) > 1e-12 and np.std(scores) > 1e-12:
            corr = float(np.corrcoef(scores, reference)[0, 1])
            if np.isfinite(corr) and corr < 0:
                scores = -scores
                loading = -loading
        elif float(np.sum(loading)) < 0:
            scores = -scores
            loading = -loading

        denom = float(np.sum(singular_values ** 2))
        explained = float((singular_values[0] ** 2) / denom) if denom > 0 else np.nan
        return scores, loading, "pc1", explained
    except Exception:
        scores = np.mean(X_module, axis=1)
        loadings = np.ones(n_features, dtype=float) / math.sqrt(n_features)
        return scores, loadings, "mean_z_fallback", np.nan


def pc1_explained_variance(X_module: np.ndarray) -> float:
    """Share of a feature set's variance carried by its first principal component."""
    centered = X_module - X_module.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    denom = float(np.sum(singular_values ** 2))
    return float(singular_values[0] ** 2 / denom) if denom > 0 else np.nan


def module_coherence_table(
    *,
    assignments_df: pd.DataFrame,
    X_scaled_df: pd.DataFrame,
    n_draws: int = COHERENCE_DRAWS,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Compare each module's coherence with random feature sets of the same size.

    Every selected feature already separates the groups, so any subset of them
    yields a module score that does too. What the network step can add is
    grouping features that move *together*. Coherence is measured by the PC1
    explained-variance ratio over all samples, and referred to the same
    quantity for ``n_draws`` random same-size subsets of the selected pool:

        p_coherence = (1 + #{null >= observed}) / (1 + n_draws).

    A module with a large p_coherence is no more internally consistent than an
    arbitrary handful of selected features.
    """
    rng = rng or np.random.default_rng(0)
    pool = X_scaled_df.to_numpy(dtype=float)
    n_pool = pool.shape[1]
    null_by_size: dict[int, np.ndarray] = {}
    rows: list[dict[str, object]] = []

    for module_id, module_df in assignments_df.groupby("module_id", dropna=True):
        feature_ids = module_df["network_feature_id"].astype(str).tolist()
        size = len(feature_ids)
        if size < 2 or size >= n_pool:
            rows.append({"module_id": str(module_id), "coherence_evr": np.nan,
                         "coherence_null_median": np.nan, "p_coherence": np.nan})
            continue
        if size not in null_by_size:
            null_by_size[size] = np.array([
                pc1_explained_variance(pool[:, rng.choice(n_pool, size=size, replace=False)])
                for _ in range(int(n_draws))
            ])
        null = null_by_size[size]
        observed = pc1_explained_variance(X_scaled_df.loc[:, feature_ids].to_numpy(dtype=float))
        rows.append({
            "module_id": str(module_id),
            "coherence_evr": observed,
            "coherence_null_median": float(np.median(null)),
            "p_coherence": float((1 + np.sum(null >= observed - 1e-12)) / (1 + null.size)),
        })
    return pd.DataFrame(rows)


def compute_module_associations(
    *,
    module_score_long_df: pd.DataFrame,
    module_summary_df: pd.DataFrame,
    module_test_factors: list[str],
    method: str = "anova",
) -> pd.DataFrame:
    if module_score_long_df.empty:
        return pd.DataFrame()

    summary_lookup = module_summary_df.set_index("module_id") if not module_summary_df.empty else pd.DataFrame()
    rows: list[dict[str, object]] = []

    for module_id, module_df in module_score_long_df.groupby("module_id", dropna=True):
        values = module_df["module_score"].to_numpy(dtype=float)
        for factor_col in module_test_factors:
            if factor_col == CONDITION_ADJ_TIME:
                if not {"condition", "time_hours"}.issubset(module_df.columns):
                    continue
                # Always the nested F test, whatever --module-test-method is.
                labels = cell_labels(module_df, ("condition", "time_hours"))
                stats_row = nested_anova(values, labels, cell_labels(module_df, ("time_hours",)))
            elif factor_col not in module_df.columns:
                continue
            else:
                labels = normalized_group_labels(module_df[factor_col], factor_col).to_numpy()
                stats_row = one_variable_association(values, labels, method=method)

            grouped = pd.DataFrame({"value": values, factor_col: labels}).dropna().groupby(factor_col, observed=True)["value"]
            means = grouped.mean()
            max_mean_diff = float(means.max() - means.min()) if not means.empty else np.nan
            row = {
                "network_group": str(module_df["network_group"].iloc[0]),
                "module_id": str(module_id),
                "factor_col": factor_col,
                "score_method": str(module_df["score_method"].iloc[0]),
                "score_explained_variance_ratio": float(module_df["score_explained_variance_ratio"].iloc[0]) if pd.notna(module_df["score_explained_variance_ratio"].iloc[0]) else np.nan,
                "n_samples": int(np.isfinite(values).sum()),
                "n_groups_observed": int(means.shape[0]),
                "max_group_mean_diff": max_mean_diff,
                **stats_row,
            }
            if not summary_lookup.empty and module_id in summary_lookup.index:
                for col in summary_lookup.columns:
                    row[col] = summary_lookup.at[module_id, col]
            rows.append(row)

    result_df = pd.DataFrame(rows)
    if result_df.empty:
        return result_df

    result_df["q_value"] = np.nan
    for factor_col, idx in result_df.groupby("factor_col").groups.items():
        qvals = benjamini_hochberg(result_df.loc[list(idx), "p_value"].fillna(1.0).to_numpy())
        result_df.loc[list(idx), "q_value"] = qvals
    return result_df.sort_values(["factor_col", "q_value", "p_value", "module_id"]).reset_index(drop=True)


def one_variable_association(values: np.ndarray, labels: np.ndarray, *, method: str = "anova") -> dict[str, float]:
    if method == "anova":
        return anova_one_variable(values, labels)
    if method == "kruskal":
        return kruskal_one_variable(values, labels)
    raise ValueError("method must be 'anova' or 'kruskal'")


def anova_one_variable(values: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(values) & pd.notna(labels)
    values = values[valid]
    labels = labels[valid]
    if values.size == 0:
        return {"statistic": np.nan, "p_value": np.nan, "eta_sq": np.nan, "omega_sq": np.nan}

    unique_labels = pd.unique(labels)
    groups = [values[labels == lab] for lab in unique_labels]
    groups = [g for g in groups if g.size >= 2]
    if len(groups) < 2:
        return {"statistic": np.nan, "p_value": np.nan, "eta_sq": np.nan, "omega_sq": np.nan}

    n_total = sum(g.size for g in groups)
    grand_mean = np.mean(np.concatenate(groups))
    ss_between = sum(g.size * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    ss_total = ss_between + ss_within
    df_between = len(groups) - 1
    df_within = n_total - len(groups)
    if df_within <= 0:
        return {"statistic": np.nan, "p_value": np.nan, "eta_sq": np.nan, "omega_sq": np.nan}

    result = stats.f_oneway(*groups)
    ms_within = ss_within / df_within if df_within > 0 else np.nan
    eta_sq = ss_between / ss_total if ss_total > 0 else np.nan
    omega_sq = (ss_between - df_between * ms_within) / (ss_total + ms_within) if (ss_total + ms_within) > 0 else np.nan
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "eta_sq": float(eta_sq),
        "omega_sq": float(omega_sq),
        "df_between": float(df_between),
        "df_within": float(df_within),
    }


def kruskal_one_variable(values: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(values) & pd.notna(labels)
    values = values[valid]
    labels = labels[valid]
    if values.size == 0:
        return {"statistic": np.nan, "p_value": np.nan, "epsilon_sq": np.nan}

    unique_labels = pd.unique(labels)
    groups = [values[labels == lab] for lab in unique_labels]
    groups = [g for g in groups if g.size >= 2]
    if len(groups) < 2:
        return {"statistic": np.nan, "p_value": np.nan, "epsilon_sq": np.nan}

    result = stats.kruskal(*groups, nan_policy="omit")
    n = sum(g.size for g in groups)
    k = len(groups)
    epsilon_sq = (result.statistic - k + 1) / (n - k) if n > k else np.nan
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "epsilon_sq": float(epsilon_sq),
        "df_between": float(k - 1),
        "df_within": float(n - k),
    }


def infer_analysis_root(global_diff_path: Path) -> Path:
    if global_diff_path.parent.name == "stats":
        return global_diff_path.parent.parent
    if global_diff_path.parent.parent.name == "stats":
        return global_diff_path.parent.parent.parent
    return global_diff_path.parent.parent


def collapse_isotopologues(
    global_df: pd.DataFrame,
    matrix_df: pd.DataFrame,
    *,
    assay: str,
    mz_tol: float = ISOTOPE_MZ_TOL,
    rt_tol: float = ISOTOPE_RT_TOL,
    min_corr: float = ISOTOPE_MIN_CORR,
    max_charge: int = ISOTOPE_MAX_CHARGE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reduce each 13-C isotopologue series to its monoisotopic peak.

    Two features are treated as the same molecule when they co-elute (retention
    times within ``rt_tol``), their m/z differ by a whole number of neutron
    masses over an assumed charge (within ``mz_tol``), and their abundance
    profiles correlate at or above ``min_corr``. The lowest-m/z member of a
    series is kept; the heavier members are dropped.

    Returns the reduced table and a record of what was dropped. Assays without
    ``mz``/``rt`` columns (proteomics, transcriptomics) pass through untouched.
    """
    empty_report = pd.DataFrame(
        columns=["assay", "dropped_feature_id", "kept_feature_id", "charge", "n_steps", "delta_mz", "delta_rt", "correlation"]
    )
    if "mz" not in global_df.columns or "rt" not in global_df.columns:
        return global_df, empty_report

    df = global_df.copy()
    df["_mz"] = pd.to_numeric(df["mz"], errors="coerce")
    df["_rt"] = pd.to_numeric(df["rt"], errors="coerce")
    df["_fid"] = df["feature_id"].astype(str)

    usable = df["_mz"].notna() & df["_rt"].notna() & df["_fid"].isin(set(matrix_df.columns))
    if usable.sum() < 2:
        return global_df, empty_report

    candidates = df.loc[usable].sort_values("_mz", ascending=True)
    values = matrix_df.loc[:, candidates["_fid"].tolist()].to_numpy(dtype=float)
    column_of = {fid: i for i, fid in enumerate(candidates["_fid"].tolist())}

    # Bucket kept features by retention time so each lookup only scans co-eluting peaks.
    buckets: dict[int, list[tuple[str, float, float]]] = {}
    dropped_rows: list[dict[str, object]] = []
    dropped_ids: set[str] = set()

    for fid, mz, rt in zip(candidates["_fid"], candidates["_mz"], candidates["_rt"]):
        home = int(math.floor(rt / rt_tol))
        parent = None
        for bucket in (home - 1, home, home + 1):
            for kept_fid, kept_mz, kept_rt in buckets.get(bucket, ()):
                if abs(rt - kept_rt) > rt_tol:
                    continue
                delta_mz = mz - kept_mz
                if delta_mz <= 0:
                    continue
                for charge in range(1, int(max_charge) + 1):
                    step = NEUTRON_MASS_DIFF / charge
                    n_steps = round(delta_mz / step)
                    if not 1 <= n_steps <= ISOTOPE_MAX_STEPS:
                        continue
                    if abs(delta_mz - n_steps * step) > mz_tol:
                        continue
                    corr = pearson(values[:, column_of[fid]], values[:, column_of[kept_fid]])
                    if not np.isfinite(corr) or corr < min_corr:
                        continue
                    parent = {
                        "assay": assay,
                        "dropped_feature_id": fid,
                        "kept_feature_id": kept_fid,
                        "charge": int(charge),
                        "n_steps": int(n_steps),
                        "delta_mz": float(delta_mz),
                        "delta_rt": float(rt - kept_rt),
                        "correlation": float(corr),
                    }
                    break
                if parent is not None:
                    break
            if parent is not None:
                break

        if parent is not None:
            dropped_rows.append(parent)
            dropped_ids.add(fid)
        else:
            buckets.setdefault(home, []).append((fid, mz, rt))

    if not dropped_ids:
        return global_df, empty_report

    keep_mask = ~df["_fid"].isin(dropped_ids)
    reduced = df.loc[keep_mask].drop(columns=["_mz", "_rt", "_fid"]).copy()
    return reduced, pd.DataFrame(dropped_rows)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 3:
        return np.nan
    a, b = a[valid], b[valid]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def select_top_features(global_df: pd.DataFrame, top_k: int, factor_col: str) -> pd.DataFrame:
    if "feature_id" not in global_df.columns:
        raise ValueError("Global differential analysis CSV must contain a 'feature_id' column.")

    if "factor_col" in global_df.columns:
        available_factors = set(global_df["factor_col"].astype(str))
        if str(factor_col) not in available_factors:
            raise ValueError(
                f"Requested group_by={factor_col!r}, but the global differential CSV contains factor_col values {sorted(available_factors)}"
            )
        global_df = global_df[global_df["factor_col"].astype(str) == str(factor_col)].copy()

    df = global_df.copy()
    effect_col = choose_effect_col(df)
    df["feature_id"] = df["feature_id"].astype(str)
    df["_rank_q"] = pd.to_numeric(df.get("q_value", 1.0), errors="coerce").fillna(1.0)
    df["_rank_p"] = pd.to_numeric(df.get("p_value", 1.0), errors="coerce").fillna(1.0)
    df["_rank_effect"] = pd.to_numeric(df.get(effect_col, 0.0), errors="coerce").fillna(0.0)
    df["_rank_missing"] = pd.to_numeric(df.get("missing_fraction", 1.0), errors="coerce").fillna(1.0)

    df = df.sort_values(
        by=["_rank_q", "_rank_p", "_rank_effect", "_rank_missing", "feature_id"],
        ascending=[True, True, False, True, True],
    ).reset_index(drop=True)
    df.insert(0, "selected_rank", np.arange(1, len(df) + 1))
    df.insert(1, "ranking_effect_col", effect_col)
    return df.head(int(top_k)).copy()


def choose_effect_col(df: pd.DataFrame) -> str:
    for col in ["omega_sq", "epsilon_sq", "eta_sq", "max_group_mean_diff", "statistic"]:
        if col in df.columns:
            return col
    return "feature_id"


def normalized_group_labels(series: pd.Series, group_by: str) -> pd.Series:
    out = series.copy()
    if group_by == "group_label":
        out = merge_control_labels(out, label_col=group_by)
    return out


def ordered_groups(series: pd.Series) -> list[str]:
    values = pd.Series(series).dropna().unique().tolist()
    try:
        return [str(v) for v in sorted(values, key=lambda x: float(x))]
    except Exception:
        return [str(v) for v in sorted(values, key=lambda x: str(x))]


_EXACT_SPEARMAN_NULL: dict[int, np.ndarray] = {}


def exact_spearman_abs_null(n: int) -> np.ndarray:
    """Sorted |rho| over all n! rankings: the exact two-sided null without ties."""
    if n not in _EXACT_SPEARMAN_NULL:
        base = np.arange(n, dtype=float)
        perms = np.array(list(itertools.permutations(range(n))), dtype=float)
        d_sq = ((perms - base) ** 2).sum(axis=1)
        rho = 1.0 - 6.0 * d_sq / (n * (n * n - 1))
        _EXACT_SPEARMAN_NULL[n] = np.sort(np.abs(rho))
    return _EXACT_SPEARMAN_NULL[n]


def spearman_p_values(rho: np.ndarray, n: int) -> tuple[np.ndarray, str]:
    """Two-sided p-values for Spearman correlations computed from ``n`` samples.

    Up to EXACT_SPEARMAN_MAX_N samples the p-value is exact, from the full
    permutation distribution. SciPy's t approximation is not usable there: it
    returns p = 0 for |rho| = 1, whereas the true value at n = 5 is 1/60.
    """
    rho = np.asarray(rho, dtype=float)
    if n <= EXACT_SPEARMAN_MAX_N:
        null = exact_spearman_abs_null(n)
        n_ge = null.size - np.searchsorted(null, np.abs(rho) - 1e-9, side="left")
        return n_ge / null.size, "exact_permutation"

    dof = n - 2
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = rho * np.sqrt(np.clip(dof / ((rho + 1.0) * (1.0 - rho)), 0.0, None))
    p = 2.0 * stats.t.sf(np.abs(t_stat), dof)
    return np.where(np.isfinite(p), p, 1.0), "t_approximation"


def spearman_correlations(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int, str]:
    """All pairwise Spearman correlations between the columns of ``X``.

    Returns (rho, p, n_constant_features, n_pairs_tested, p_value_method).
    Constant features get rho = 0 and p = 1 against everything. Complete data
    take a vectorised path; with missing values each pair uses its own complete
    cases.
    """
    n_samples, n_features = X.shape
    X = np.asarray(X, dtype=float)

    if np.isfinite(X).all():
        ranks = stats.rankdata(X, axis=0)
        constant = np.ptp(ranks, axis=0) == 0
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(ranks, rowvar=False)
        corr = np.where(np.isfinite(corr), corr, 0.0)
        corr = np.clip(corr, -1.0, 1.0)
        corr[constant, :] = 0.0
        corr[:, constant] = 0.0
        pvals, method = spearman_p_values(corr, n_samples)
        pvals = np.array(pvals, dtype=float)
        pvals[constant, :] = 1.0
        pvals[:, constant] = 1.0
        n_ok = int(np.sum(~constant))
        return corr, pvals, int(np.sum(constant)), n_ok * (n_ok - 1) // 2, method

    corr = np.zeros((n_features, n_features), dtype=float)
    pvals = np.ones((n_features, n_features), dtype=float)
    constant_features = 0
    finite_pair_count = 0
    methods: set[str] = set()

    for i in range(n_features):
        xi = X[:, i]
        xi = xi[np.isfinite(xi)]
        if xi.size < 2 or np.unique(xi).size < 2:
            constant_features += 1
            continue

        for j in range(i + 1, n_features):
            mask = np.isfinite(X[:, i]) & np.isfinite(X[:, j])
            n_pair = int(np.sum(mask))
            if n_pair < 3:
                continue
            xi_pair = X[mask, i]
            xj_pair = X[mask, j]
            if np.unique(xi_pair).size < 2 or np.unique(xj_pair).size < 2:
                continue

            rho = float(np.corrcoef(stats.rankdata(xi_pair), stats.rankdata(xj_pair))[0, 1])
            if not np.isfinite(rho):
                rho = 0.0
            p_pair, method = spearman_p_values(np.array([rho]), n_pair)
            methods.add(method)
            corr[i, j] = corr[j, i] = rho
            pvals[i, j] = pvals[j, i] = float(p_pair[0])
            finite_pair_count += 1

    return corr, pvals, constant_features, finite_pair_count, "+".join(sorted(methods)) or "none"


def compute_spearman_network(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | str | None]]:
    n_samples, n_features = X.shape
    if n_samples < 3:
        raise ValueError("Spearman network requires at least 3 samples in the group.")
    if n_features < 2:
        raise ValueError("At least 2 features are required to build a network.")

    corr, pvals, constant_features, finite_pair_count, p_value_method = spearman_correlations(X)

    np.fill_diagonal(corr, 0.0)
    np.fill_diagonal(pvals, 1.0)

    tri = np.triu_indices(n_features, k=1)
    flat_p = pvals[tri]
    flat_q = benjamini_hochberg(np.nan_to_num(flat_p, nan=1.0, posinf=1.0))
    abs_edges = np.abs(corr[tri])
    finite_abs = abs_edges[np.isfinite(abs_edges) & (abs_edges > 0)]

    if finite_abs.size == 0:
        raise ValueError(
            "No finite nonzero pairwise Spearman correlations could be computed. "
            "This group likely has too many constant features after top-k selection."
        )

    adaptive_floor = float(np.nanquantile(finite_abs, 0.85))
    min_abs = max(0.30, min(0.80, adaptive_floor))
    keep_flat = (flat_q <= 0.10) & (abs_edges >= min_abs)

    if int(np.sum(keep_flat)) < max(3, n_features // 3):
        relaxed_floor = max(0.30, float(np.nanquantile(finite_abs, 0.90)))
        keep_flat = abs_edges >= relaxed_floor
        strategy = "fallback_top_quantile"
        effective_q = None
        effective_min_abs = relaxed_floor
    else:
        strategy = "fdr_and_effect_floor"
        effective_q = 0.10
        effective_min_abs = min_abs

    thresholded = np.zeros_like(corr)
    thresholded[tri] = np.where(keep_flat, corr[tri], 0.0)
    thresholded[(tri[1], tri[0])] = thresholded[tri]

    meta = {
        "method": "spearman",
        "threshold_strategy": strategy,
        "min_abs_weight": float(effective_min_abs),
        "fdr_q": effective_q,
        "n_edges_retained": int(np.sum(keep_flat)),
        "n_constant_features_in_group": int(constant_features),
        "n_finite_pairs_tested": int(finite_pair_count),
        "p_value_method": p_value_method,
    }
    return corr, thresholded, meta


def compute_partial_correlation_network(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | str | None]]:
    n_samples, n_features = X.shape
    if n_samples < 4:
        raise ValueError("Partial-correlation network requires at least 4 samples in the group.")
    if n_features < 2:
        raise ValueError("At least 2 features are required to build a network.")

    X_scaled = StandardScaler().fit_transform(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = GraphicalLassoCV()
            model.fit(X_scaled)
            strategy = "graphical_lasso_cv"
            alpha = float(model.alpha_)
        except Exception:
            alpha = 0.10
            model = GraphicalLasso(alpha=alpha, max_iter=200)
            model.fit(X_scaled)
            strategy = "graphical_lasso_fixed_alpha"

    precision = np.asarray(model.precision_, dtype=float)
    diag = np.sqrt(np.diag(precision))
    partial = -precision / np.outer(diag, diag)
    np.fill_diagonal(partial, 0.0)

    tri = np.triu_indices(n_features, k=1)
    support_flat = np.abs(precision[tri]) > 1e-10
    abs_edges = np.abs(partial[tri])
    nonzero_abs = abs_edges[support_flat]
    if nonzero_abs.size == 0:
        raise ValueError("Graphical lasso estimated no nonzero partial-correlation edges for this group.")

    adaptive_floor = max(0.05, float(np.nanquantile(nonzero_abs, 0.60)))
    keep_flat = support_flat & (abs_edges >= adaptive_floor)
    if int(np.sum(keep_flat)) < max(3, n_features // 3):
        keep_flat = support_flat
        strategy = strategy + "_support_only"
        effective_floor = None
    else:
        effective_floor = adaptive_floor

    thresholded = np.zeros_like(partial)
    thresholded[tri] = np.where(keep_flat, partial[tri], 0.0)
    thresholded[(tri[1], tri[0])] = thresholded[tri]

    meta = {
        "method": "partial_correlation",
        "threshold_strategy": strategy,
        "alpha": float(alpha),
        "min_abs_weight": effective_floor,
        "n_edges_retained": int(np.sum(keep_flat)),
    }
    return partial, thresholded, meta


def compute_shared_graph_positions(weighted_mats: list[np.ndarray]) -> np.ndarray:
    avg_abs = np.mean([np.abs(mat) for mat in weighted_mats], axis=0)
    np.fill_diagonal(avg_abs, 0.0)
    max_w = float(np.max(avg_abs)) if avg_abs.size else 0.0
    n = avg_abs.shape[0]

    if max_w <= 0:
        return spiral_layout(n)

    similarity = avg_abs / max_w
    distance = 1.0 - similarity
    np.fill_diagonal(distance, 0.0)
    try:
        coords = MDS(
            n_components=2,
            dissimilarity="precomputed",
            random_state=42,
            normalized_stress="auto",
        ).fit_transform(distance)
        coords = normalize_positions(coords)
        coords = repel_points(
            coords,
            min_dist=GRAPH_LAYOUT_MIN_DIST,
            step=GRAPH_LAYOUT_STEP,
            max_iter=GRAPH_LAYOUT_MAX_ITER,
        )
        coords = normalize_positions(coords)
    except Exception:
        coords = spiral_layout(n)
    return coords


def compute_laplacian_eigenmap_positions_from_correlation(corr: np.ndarray) -> np.ndarray:
    corr = np.asarray(corr, dtype=float)
    if corr.ndim != 2 or corr.shape[0] != corr.shape[1]:
        raise ValueError("Expected a square correlation-like matrix for Laplacian Eigenmaps.")

    if corr.shape[0] < 3:
        return spiral_layout(corr.shape[0])

    affinity = correlation_to_affinity(corr)
    degrees = affinity.sum(axis=1)
    positive_degree = degrees > 1e-12

    if int(np.sum(positive_degree)) < 3:
        return spiral_layout(corr.shape[0])

    d_inv_sqrt = np.zeros_like(degrees)
    d_inv_sqrt[positive_degree] = 1.0 / np.sqrt(degrees[positive_degree])
    laplacian = np.eye(affinity.shape[0]) - (d_inv_sqrt[:, None] * affinity * d_inv_sqrt[None, :])

    try:
        evals, evecs = linalg.eigh(laplacian)
        order = np.argsort(evals)
        evals = evals[order]
        evecs = evecs[:, order]

        nontrivial = np.where(evals > 1e-10)[0]
        if nontrivial.size < 2:
            return spiral_layout(corr.shape[0])

        coords = evecs[:, nontrivial[:2]]
        coords = normalize_positions(coords)
        coords = repel_points(
            coords,
            min_dist=GRAPH_LAYOUT_MIN_DIST,
            step=GRAPH_LAYOUT_STEP,
            max_iter=GRAPH_LAYOUT_MAX_ITER,
        )
        return normalize_positions(coords)
    except Exception:
        return spiral_layout(corr.shape[0])


def correlation_to_affinity(corr: np.ndarray) -> np.ndarray:
    corr = np.asarray(corr, dtype=float).copy()
    np.fill_diagonal(corr, 0.0)
    similarity = np.clip(np.abs(corr), 0.0, 1.0)
    distance = 1.0 - similarity
    np.fill_diagonal(distance, 0.0)

    tri = np.triu_indices(distance.shape[0], k=1)
    dvals = distance[tri]
    finite_nonzero = dvals[np.isfinite(dvals) & (dvals > 0)]
    if finite_nonzero.size == 0:
        affinity = np.eye(distance.shape[0], dtype=float)
        np.fill_diagonal(affinity, 0.0)
        return affinity

    sigma = float(np.quantile(finite_nonzero, EIGENMAP_SIGMA_QUANTILE))
    sigma = max(sigma, 1e-6)
    affinity = np.exp(-(distance ** 2) / (2.0 * sigma ** 2))
    np.fill_diagonal(affinity, 0.0)
    affinity[~np.isfinite(affinity)] = 0.0
    affinity = 0.5 * (affinity + affinity.T)
    return affinity


def spiral_layout(n: int, a: float = 0.10, b: float = 0.14) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 2), dtype=float)
    if n == 1:
        return np.array([[0.0, 0.0]], dtype=float)

    theta = np.linspace(0.0, 4.5 * math.pi, n)
    r = a + b * theta
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    coords = np.column_stack([x, y])
    return normalize_positions(coords)


def repel_points(
    coords: np.ndarray,
    *,
    min_dist: float = GRAPH_LAYOUT_MIN_DIST,
    step: float = GRAPH_LAYOUT_STEP,
    max_iter: int = GRAPH_LAYOUT_MAX_ITER,
) -> np.ndarray:
    coords = np.asarray(coords, dtype=float).copy()
    n = coords.shape[0]
    if n < 2:
        return coords

    for _ in range(max_iter):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                delta = coords[j] - coords[i]
                dist = float(np.linalg.norm(delta))

                if dist < 1e-12:
                    direction = np.array([1.0, 0.0]) if (i + j) % 2 == 0 else np.array([0.0, 1.0])
                    coords[i] -= 0.5 * step * direction
                    coords[j] += 0.5 * step * direction
                    moved = True
                    continue

                if dist < min_dist:
                    direction = delta / dist
                    shift = 0.5 * (min_dist - dist) * direction
                    coords[i] -= shift
                    coords[j] += shift
                    moved = True

        coords = normalize_positions(coords)
        if not moved:
            break

    return coords


def normalize_positions(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    coords = coords - coords.mean(axis=0, keepdims=True)
    scale = np.max(np.abs(coords))
    if scale > 0:
        coords = coords / scale
    return coords


def threshold_difference_matrix(diff: np.ndarray) -> np.ndarray:
    diff = np.asarray(diff, dtype=float).copy()
    np.fill_diagonal(diff, 0.0)
    tri = np.triu_indices(diff.shape[0], k=1)
    abs_vals = np.abs(diff[tri])
    nonzero = abs_vals[abs_vals > 0]
    if nonzero.size == 0:
        return diff * 0.0
    floor = max(0.05, float(np.quantile(nonzero, 0.90)))
    keep = abs_vals >= floor
    out = np.zeros_like(diff)
    out[tri] = np.where(keep, diff[tri], 0.0)
    out[(tri[1], tri[0])] = out[tri]
    return out


def save_matrix_csv(matrix: np.ndarray, feature_ids: Iterable[str], path: Path) -> None:
    feature_ids = list(feature_ids)
    df = pd.DataFrame(matrix, index=feature_ids, columns=feature_ids)
    df.to_csv(path)


def differential_summary(diff: np.ndarray) -> dict[str, float | int]:
    tri = np.triu_indices(diff.shape[0], k=1)
    vals = diff[tri]
    nonzero = vals[vals != 0]
    return {
        "n_nonzero_edges": int(nonzero.size),
        "max_abs_difference": float(np.max(np.abs(nonzero))) if nonzero.size else 0.0,
        "mean_abs_difference": float(np.mean(np.abs(nonzero))) if nonzero.size else 0.0,
    }


def threshold_summary_string(meta: dict[str, float | int | str | None]) -> str:
    parts = [f"strategy={meta.get('threshold_strategy')}", f"edges={meta.get('n_edges_retained')}"]
    if meta.get("fdr_q") is not None:
        parts.append(f"FDR q≤{meta['fdr_q']}")
    if meta.get("alpha") is not None:
        parts.append(f"alpha={meta['alpha']:.4g}")
    if meta.get("min_abs_weight") is not None:
        parts.append(f"|w|≥{meta['min_abs_weight']:.3f}")
    return "; ".join(parts)


def assay_color_map(feature_assays: list[str]) -> dict[str, tuple[float, float, float, float]]:
    unique_assays = list(dict.fromkeys(feature_assays))
    cmap = plt.cm.get_cmap("tab10", max(len(unique_assays), 1))
    return {assay: cmap(i) for i, assay in enumerate(unique_assays)}


def plot_weighted_graph(
    matrix: np.ndarray,
    *,
    feature_ids: list[str],
    feature_assays: list[str],
    positions: np.ndarray,
    title: str,
    output_path: Path,
    subtitle: str | None = None,
    signed: bool = True,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(matrix, dtype=float)
    tri = np.triu_indices(matrix.shape[0], k=1)
    edges = []
    weights = []
    for i, j in zip(*tri):
        w = matrix[i, j]
        if not np.isfinite(w) or abs(w) <= 0:
            continue
        edges.append([positions[i], positions[j]])
        weights.append(w)

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_aspect("equal")
    ax.axis("off")

    if edges:
        weights_arr = np.asarray(weights, dtype=float)
        widths = 1.0 + 5.0 * (np.abs(weights_arr) / np.max(np.abs(weights_arr)))
        if signed:
            vmax = float(np.max(np.abs(weights_arr)))
            norm = Normalize(vmin=-vmax, vmax=vmax)
            color_array = weights_arr
            cmap = "coolwarm"
        else:
            norm = None
            color_array = np.abs(weights_arr)
            cmap = "viridis"

        line_collection = LineCollection(
            edges,
            linewidths=widths,
            cmap=cmap,
            norm=norm,
            array=color_array,
            alpha=0.75,
        )
        ax.add_collection(line_collection)
        cbar = fig.colorbar(line_collection, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("edge weight")

    color_map = assay_color_map(feature_assays)
    node_colors = [color_map[a] for a in feature_assays]
    ax.scatter(positions[:, 0], positions[:, 1], s=180, c=node_colors, edgecolors="black", linewidths=1.0, zorder=3)
    annotate_points(ax, positions, feature_ids, fontsize=7)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=color_map[a], markeredgecolor="black", label=a)
        for a in color_map
    ]
    if handles:
        ax.legend(handles=handles, title="assay", loc="upper right", frameon=True)

    ax.set_title(title, fontsize=14, pad=16)
    if subtitle:
        ax.text(0.5, 1.01, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_embedding(
    *,
    positions: np.ndarray,
    feature_ids: list[str],
    feature_assays: list[str],
    title: str,
    output_path: Path,
    subtitle: str | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axhline(0.0, linewidth=0.5, alpha=0.3)
    ax.axvline(0.0, linewidth=0.5, alpha=0.3)

    color_map = assay_color_map(feature_assays)
    node_colors = [color_map[a] for a in feature_assays]
    ax.scatter(positions[:, 0], positions[:, 1], s=90, c=node_colors, edgecolors="black", linewidths=0.8)
    annotate_points(ax, positions, feature_ids, fontsize=7)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=color_map[a], markeredgecolor="black", label=a)
        for a in color_map
    ]
    if handles:
        ax.legend(handles=handles, title="assay", loc="best", frameon=True)

    ax.set_xlabel("Eigenmap 1")
    ax.set_ylabel("Eigenmap 2")
    ax.set_title(title, fontsize=14, pad=12)
    if subtitle:
        ax.text(0.5, 1.01, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def annotate_points(ax: plt.Axes, positions: np.ndarray, labels: list[str], *, fontsize: int = 7) -> None:
    center = positions.mean(axis=0)
    for idx, label in enumerate(labels):
        vec = positions[idx] - center
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            vec = np.array([1.0, 0.0])
            norm = 1.0
        direction = vec / norm

        label_offset = 0.035
        label_xy = positions[idx] + label_offset * direction
        ha = "left" if direction[0] >= 0 else "right"
        va = "bottom" if direction[1] >= 0 else "top"

        ax.text(
            label_xy[0],
            label_xy[1],
            str(label),
            fontsize=fontsize,
            ha=ha,
            va=va,
            zorder=4,
        )


_slug_pattern = __import__("re").compile(r"[^A-Za-z0-9_.-]+")


def slugify(text: str) -> str:
    text = str(text).strip().replace(" ", "_")
    text = _slug_pattern.sub("_", text)
    return text.strip("_") or "group"


if __name__ == "__main__":
    main()
