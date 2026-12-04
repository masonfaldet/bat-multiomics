"""Export the top-ranked network modules and their constituent features.

Reads the module outputs written by ``analysis/network_analysis.py`` and
produces two tidy CSVs for the requested association factor:

``top<N>_modules_<factor>_summary.csv``
    One row per module: rank, module identity, ANOVA statistics against the
    factor, and module composition.

``top<N>_modules_<factor>_features.csv``
    One row per constituent feature of each top module: the source SQL view,
    the network-wide feature id, and the assay-appropriate feature
    annotation, alongside the module-level ranking columns.

Note on multiple testing
------------------------
``network_analysis.py`` runs ``compute_module_associations`` once per network
group, so the ``q_value`` it stores is a Benjamini-Hochberg correction over the
modules of that group only. Those q-values are therefore not comparable across
network groups. This script recomputes a Benjamini-Hochberg q-value over every
module tested against the requested factor (``q_value_global``) and ranks on
that; the per-group value is retained as ``q_value_within_network_group``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.stats import benjamini_hochberg  # noqa: E402


VIEW_BY_ASSAY = {
    "LP": "v_lp_long",
    "LN": "v_ln_long",
    "MP": "v_mp_long",
    "MN": "v_mn_long",
    "P": "v_p_long",
    "T": "v_t_long",
}

# Feature-level annotation columns, per assay family, in report order.
ANNOTATION_COLS = [
    "accession",
    "gene_id",
    "description",
    "lipid_class",
    "tentative_id",
    "mz",
    "rt",
]

SUMMARY_COLS = [
    "module_rank",
    "module_id",
    "network_group",
    "module_size",
    "assays_present",
    "n_assays_present",
    "dominant_assay",
    "top_hub_feature",
    "edge_density",
    "mean_abs_weight",
    "fraction_positive_edges",
    "score_method",
    "score_explained_variance_ratio",
    "coherence_null_median",
    "p_coherence",
    "max_jaccard_with_higher_ranked",
    "factor_col",
    "n_samples",
    "n_groups_observed",
    "anova_F",
    "anova_df_between",
    "anova_df_within",
    "p_value",
    "p_permutation_fwer",
    "q_value_global",
    "q_value_within_network_group",
    "omega_sq",
    "eta_sq",
    "max_group_mean_diff",
]

FEATURE_COLS = [
    "module_rank",
    "module_id",
    "network_group",
    "module_size",
    "anova_F",
    "p_value",
    "p_permutation_fwer",
    "q_value_global",
    "omega_sq",
    "feature_rank_in_module",
    "view",
    "id",
    "feature_info",
    "assay",
    "feature_id",
    "external_feature_id",
    "feature_label",
    "accession",
    "gene_id",
    "description",
    "lipid_class",
    "tentative_id",
    "mz",
    "rt",
    "feature_loading",
    "feature_abs_degree",
    "feature_selected_rank",
    "feature_p_value",
    "feature_q_value",
    "feature_omega_sq",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rank network modules by their ANOVA association with a sample metadata factor "
            "and export the top modules together with their constituent features."
        )
    )
    parser.add_argument(
        "--network-dir",
        required=True,
        type=Path,
        help=(
            "A network_analysis.py output directory, e.g. "
            "out/analysis/<run>/stats/network_analysis/<assays>_<group_by>_<adjacency>_top<k>"
        ),
    )
    parser.add_argument(
        "--factor",
        default="group_label",
        help="Value of factor_col in module_score_associations.csv to rank on (default: group_label).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of modules to export (default: 10).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: <network-dir>/modules/top_modules).",
    )
    parser.add_argument(
        "--permutation-draws",
        type=Path,
        default=None,
        help=(
            "permutation_null_draws.csv from analysis/permutation_null.py. Defaults to the standard "
            "location under --network-dir when present. Adds a selection-calibrated p-value."
        ),
    )
    parser.add_argument(
        "--max-jaccard",
        type=float,
        default=None,
        help=(
            "Drop a module whose feature set has Jaccard overlap above this value with a better-ranked "
            "module that was kept. Each feature belongs to one module per network group, so without this "
            "the same signal is reported once per network. Default: no filtering."
        ),
    )
    parser.add_argument(
        "--one-module-per-network-group",
        action="store_true",
        help=(
            "Keep only the single best-ranked module from each network group. "
            "Useful when the ranking is dominated by one group's network."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    network_dir = args.network_dir.resolve()
    modules_dir = network_dir / "modules"

    assoc_path = modules_dir / "module_score_associations.csv"
    assign_path = modules_dir / "module_assignments_all_groups.csv"
    loadings_path = modules_dir / "module_feature_loadings.csv"
    for path in (assoc_path, assign_path, loadings_path):
        if not path.exists():
            raise FileNotFoundError(f"Expected module output not found: {path}")

    out_dir = args.output_dir or (modules_dir / "top_modules")
    out_dir.mkdir(parents=True, exist_ok=True)

    ranked = rank_modules(pd.read_csv(assoc_path), factor=args.factor)

    draws_path = args.permutation_draws or (modules_dir / "permutation_null" / "permutation_null_draws.csv")
    if draws_path.exists():
        ranked, n_draws = add_permutation_pvalues(ranked, draws_path)
        print(f"Calibrated against {n_draws} permutations from {draws_path}")
    else:
        ranked["p_permutation_fwer"] = np.nan
        print(
            f"No permutation draws at {draws_path}; p_permutation_fwer left empty. "
            "Run analysis/permutation_null.py to populate it.",
            file=sys.stderr,
        )

    assignments_all = pd.read_csv(assign_path, low_memory=False)
    ranked = annotate_redundancy(ranked, assignments_all, max_jaccard=args.max_jaccard)
    if args.max_jaccard is not None:
        n_before = len(ranked)
        ranked = ranked[ranked["kept_as_non_redundant"]].copy()
        print(f"Redundancy filter (Jaccard > {args.max_jaccard:g}): kept {len(ranked)} of {n_before} modules.")

    if args.one_module_per_network_group:
        ranked = ranked.drop_duplicates(subset=["network_group"], keep="first").copy()
    top = ranked.head(int(args.top_n)).copy()
    top["module_rank"] = np.arange(1, len(top) + 1)

    if top.empty:
        raise ValueError(f"No modules were associated with factor_col={args.factor!r}.")
    if len(top) < int(args.top_n):
        print(
            f"Warning: requested top {args.top_n} modules but only {len(top)} were available.",
            file=sys.stderr,
        )

    summary_df = build_summary(top, factor=args.factor)
    features_df = build_features(
        top,
        assignments_df=assignments_all,
        loadings_df=pd.read_csv(loadings_path),
    )

    stem = f"top{len(top)}_modules_{args.factor}"
    summary_path = out_dir / f"{stem}_summary.csv"
    features_path = out_dir / f"{stem}_features.csv"
    summary_df.to_csv(summary_path, index=False)
    features_df.to_csv(features_path, index=False)

    print(f"Ranked {len(ranked)} modules on factor_col={args.factor!r} (ANOVA on module scores).")
    print(f"Wrote module summary   -> {summary_path}")
    print(f"Wrote module features  -> {features_path}  ({len(features_df)} feature rows)")
    print()
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(
            summary_df[
                [
                    "module_rank",
                    "module_id",
                    "network_group",
                    "module_size",
                    "assays_present",
                    "anova_F",
                    "p_value",
                    "p_permutation_fwer",
                    "p_coherence",
                    "omega_sq",
                ]
            ].to_string(index=False)
        )


def rank_modules(assoc_df: pd.DataFrame, *, factor: str) -> pd.DataFrame:
    """Rank modules by their ANOVA association with ``factor``.

    Adds a Benjamini-Hochberg q-value computed over every module tested against
    ``factor``, which -- unlike the q-value stored by ``network_analysis.py`` --
    is comparable across network groups.
    """
    if "factor_col" not in assoc_df.columns:
        raise ValueError("module_score_associations.csv is missing a 'factor_col' column.")

    df = assoc_df[assoc_df["factor_col"].astype(str) == str(factor)].copy()
    if df.empty:
        available = sorted(assoc_df["factor_col"].astype(str).unique())
        raise ValueError(f"factor_col={factor!r} not found. Available: {available}")

    df = df.rename(
        columns={
            "statistic": "anova_F",
            "df_between": "anova_df_between",
            "df_within": "anova_df_within",
            "q_value": "q_value_within_network_group",
        }
    )
    df["p_value"] = pd.to_numeric(df["p_value"], errors="coerce")
    df["omega_sq"] = pd.to_numeric(df.get("omega_sq", np.nan), errors="coerce")
    df["q_value_global"] = benjamini_hochberg(df["p_value"].fillna(1.0).to_numpy())

    return df.sort_values(
        by=["q_value_global", "p_value", "omega_sq", "module_id"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)


def annotate_redundancy(
    ranked: pd.DataFrame,
    assignments_df: pd.DataFrame,
    *,
    max_jaccard: float | None,
) -> pd.DataFrame:
    """Greedy non-redundant pass over modules in rank order.

    Adds ``max_jaccard_with_higher_ranked`` (largest Jaccard overlap of the
    module's feature set with any better-ranked module that was kept) and
    ``kept_as_non_redundant``. With ``max_jaccard`` None every module is kept
    and the overlap is reported against all better-ranked modules.
    """
    assign = assignments_df.dropna(subset=["module_id"])
    members = {
        str(module_id): set(frame["network_feature_id"].astype(str))
        for module_id, frame in assign.groupby("module_id")
    }
    kept: list[set[str]] = []
    overlaps: list[float] = []
    flags: list[bool] = []
    for module_id in ranked["module_id"].astype(str):
        current = members.get(module_id, set())
        best = 0.0
        for other in kept:
            union = len(current | other)
            if union:
                best = max(best, len(current & other) / union)
        keep = max_jaccard is None or best <= float(max_jaccard)
        overlaps.append(best)
        flags.append(keep)
        if keep:
            kept.append(current)
    out = ranked.copy()
    out["max_jaccard_with_higher_ranked"] = overlaps
    out["kept_as_non_redundant"] = flags
    return out


def add_permutation_pvalues(ranked: pd.DataFrame, draws_path: Path) -> tuple[pd.DataFrame, int]:
    """Attach a selection-calibrated, family-wise p-value to every module.

    Each permutation contributes the largest module F found anywhere in that
    permuted run. Comparing an observed F against that distribution of maxima
    is a Westfall-Young style max-statistic test: it accounts both for the
    circularity of selecting features on the tested factor and for scanning
    hundreds of modules, so it needs no further multiplicity correction.
    """
    draws = pd.read_csv(draws_path)
    null_max = pd.to_numeric(draws["max_F"], errors="coerce").dropna().to_numpy()
    if null_max.size == 0:
        ranked["p_permutation_fwer"] = np.nan
        return ranked, 0

    observed = pd.to_numeric(ranked["anova_F"], errors="coerce").to_numpy()
    # Add-one estimator: a finite permutation set cannot support p = 0.
    n_ge = np.array([np.sum(null_max >= f) if np.isfinite(f) else np.nan for f in observed], dtype=float)
    ranked["p_permutation_fwer"] = (1.0 + n_ge) / (1.0 + null_max.size)
    return ranked, int(null_max.size)


def build_summary(top: pd.DataFrame, *, factor: str) -> pd.DataFrame:
    df = top.copy()
    df["factor_col"] = str(factor)
    for col in SUMMARY_COLS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[SUMMARY_COLS].copy()


def build_features(
    top: pd.DataFrame,
    *,
    assignments_df: pd.DataFrame,
    loadings_df: pd.DataFrame,
) -> pd.DataFrame:
    module_context = top[
        [
            "module_rank",
            "module_id",
            "network_group",
            "module_size",
            "anova_F",
            "p_value",
            "p_permutation_fwer",
            "q_value_global",
            "omega_sq",
        ]
    ].copy()

    assign = assignments_df.copy()
    assign["module_id"] = assign["module_id"].astype(str)
    assign["network_group"] = assign["network_group"].astype(str)
    assign = assign[assign["module_id"].isin(set(module_context["module_id"].astype(str)))].copy()

    loadings = loadings_df.copy()
    loadings["module_id"] = loadings["module_id"].astype(str)
    loadings["network_feature_id"] = loadings["network_feature_id"].astype(str)
    assign["network_feature_id"] = assign["network_feature_id"].astype(str)
    assign = assign.merge(
        loadings[["module_id", "network_feature_id", "feature_loading"]],
        on=["module_id", "network_feature_id"],
        how="left",
    )

    assign = assign.rename(
        columns={
            "network_feature_id": "id",
            "abs_degree": "feature_abs_degree",
            "selected_rank": "feature_selected_rank",
            "p_value": "feature_p_value",
            "q_value": "feature_q_value",
            "omega_sq": "feature_omega_sq",
        }
    )
    assign["assay"] = assign["assay"].astype(str)
    assign["view"] = assign["assay"].map(VIEW_BY_ASSAY)
    for col in ANNOTATION_COLS:
        if col not in assign.columns:
            assign[col] = pd.NA
    assign["feature_info"] = assign.apply(feature_info_string, axis=1)

    merged = module_context.merge(assign, on=["module_id", "network_group"], how="left")
    merged = merged.sort_values(
        by=["module_rank", "feature_loading", "id"],
        ascending=[True, False, True],
        key=lambda s: s.abs() if s.name == "feature_loading" else s,
    ).reset_index(drop=True)
    merged["feature_rank_in_module"] = merged.groupby("module_rank").cumcount() + 1

    for col in FEATURE_COLS:
        if col not in merged.columns:
            merged[col] = pd.NA
    return merged[FEATURE_COLS].copy()


def feature_info_string(row: pd.Series) -> str:
    """Human-readable identity for one feature, using assay-appropriate fields."""
    assay = str(row.get("assay", ""))

    if assay == "P":
        for col in ("description", "accession", "gene_id"):
            value = clean_text(row.get(col))
            if value:
                return value
        return clean_text(row.get("feature_label")) or ""

    if assay == "T":
        for col in ("gene_id", "description", "feature_label"):
            value = clean_text(row.get(col))
            if value:
                return value
        return ""

    parts: list[str] = []
    if assay in {"LP", "LN"}:
        lipid_class = clean_text(row.get("lipid_class"))
        if lipid_class:
            parts.append(lipid_class)
    tentative = clean_text(row.get("tentative_id"))
    if tentative:
        parts.append(tentative)

    mz = pd.to_numeric(row.get("mz"), errors="coerce")
    rt = pd.to_numeric(row.get("rt"), errors="coerce")
    if pd.notna(mz):
        parts.append(f"m/z {mz:.4f}")
    if pd.notna(rt):
        parts.append(f"RT {rt:.3f} min")

    if not parts:
        return clean_text(row.get("feature_label")) or ""
    if not tentative and not (assay in {"LP", "LN"} and clean_text(row.get("lipid_class"))):
        parts.insert(0, "unannotated")
    return ", ".join(parts)


def clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none"} else text


if __name__ == "__main__":
    main()
