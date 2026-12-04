"""Calibrate module-score association p-values against the selection procedure.

`network_analysis.py` selects features on a grouping factor, builds modules
from them, and tests the module scores against the same factor, so the
p-values it reports are not calibrated.

This script repeats the full procedure (per-feature ranking, top-k selection
per assay, within-group network construction, module detection, module
scoring, module-score test) on permuted group labels. The permutation precedes
feature selection, so the resulting distribution of F statistics is a null
that accounts for selection.

Two designs are supported, chosen from the run's manifest:

one-way (``group_by`` is a metadata column)
    labels are permuted across all samples and every F is a one-way ANOVA.

time-adjusted (``group_by`` is ``condition_adj_time``)
    condition labels are permuted within each time point and every F is the
    nested test of condition x time against time. Time effects are preserved;
    the null hypothesis is no condition effect at any time point.

The null is the complete null. A small ``p_permutation_fwer`` indicates signal
that survives selection; it does not establish that a module's membership is
specific, which is assessed by ``p_coherence`` in the module summary.

Two statistics are recorded per permutation:

``max_F``
    the largest module-score F in the run;
``F_at_rank_k``
    the F of the k-th ranked module.

Example
-------
    python analysis/permutation_null.py \\
      --network-dir out/analysis/P_pre5_p_release_v1/stats/network_analysis/\\
P__MP__MN__LP__LN_condition_adj_time_spearman_top30_deiso \\
      --n-permutations 1000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.network_analysis import (  # noqa: E402
    MIN_NETWORK_SAMPLES,
    collapse_isotopologues,
    compute_spearman_network,
    detect_modules_from_network,
    infer_analysis_root,
    module_score_vector,
    normalized_group_labels,
    ordered_groups,
)
from analysis.stats import CONDITION_ADJ_TIME  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Permutation null for module-score associations. Repeats feature selection, module "
            "detection and module testing on shuffled group labels so the observed F statistics "
            "can be read against a null that includes the selection step."
        )
    )
    parser.add_argument(
        "--network-dir",
        required=True,
        type=Path,
        help="A network_analysis.py output directory; its manifest supplies every setting.",
    )
    parser.add_argument("--n-permutations", type=int, default=200)
    parser.add_argument("--rank", type=int, default=10, help="Leaderboard depth to calibrate (default: 10).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: <network-dir>/modules/permutation_null.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    network_dir = args.network_dir.resolve()
    manifest = json.loads((network_dir / "network_manifest.json").read_text())

    group_by = manifest["group_by"]
    top_k = int(manifest["top_k_per_assay"])
    assays = list(manifest["assays"])
    module_settings = manifest["module_pipeline"]
    isotope_settings = manifest.get("isotopologue_collapsing", {"enabled": False})

    if manifest["adjacency"] != "spearman":
        raise ValueError("This null is implemented for --adjacency spearman only.")

    out_dir = args.output_dir or (network_dir / "modules" / "permutation_null")
    out_dir.mkdir(parents=True, exist_ok=True)

    nested = group_by == CONDITION_ADJ_TIME
    network_group_by = manifest.get("network_group_by", group_by)
    min_network_samples = int(manifest.get("min_network_samples", MIN_NETWORK_SAMPLES))
    if nested and network_group_by != "condition":
        raise ValueError(f"The time-adjusted null requires networks grouped by condition, not {network_group_by!r}.")
    if not nested and network_group_by != group_by:
        raise ValueError("The one-way null requires the networks to be grouped by the selection factor.")

    matrices, meta, feature_index = load_inputs(
        manifest=manifest, assays=assays, network_group_by=network_group_by, isotope_settings=isotope_settings
    )
    labels = meta[network_group_by].to_numpy()
    strata = meta["time_hours"].astype(str).to_numpy() if nested else None
    n_samples = len(labels)
    print(f"Loaded {n_samples} samples x {sum(m.shape[1] for m in matrices.values())} features "
          f"across {len(assays)} assays; selection factor {group_by!r}, networks by {network_group_by!r} "
          f"({len(set(labels))} levels)"
          + (f"; permuting within {len(set(strata))} time strata." if nested else "; permuting freely."))

    run_kwargs = dict(
        matrices=matrices,
        feature_index=feature_index,
        strata=strata,
        top_k=top_k,
        module_target_size=int(module_settings["module_target_size"]),
        module_min_size=int(module_settings["module_min_size"]),
        score_method=str(module_settings["module_score_method"]),
        min_network_samples=min_network_samples,
    )
    observed = one_run(labels=labels, **run_kwargs)
    check_against_pipeline(observed, network_dir=network_dir, factor=group_by)
    obs_max = float(np.max(observed)) if observed.size else np.nan
    obs_rank_k = f_at_rank(observed, args.rank)
    print(f"Observed: {observed.size} modules, max F = {obs_max:.2f}, "
          f"rank-{args.rank} F = {obs_rank_k:.2f}")

    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, float]] = []
    start = time.time()

    for i in range(int(args.n_permutations)):
        permuted = permute_labels(labels, strata, rng)
        stats = one_run(labels=permuted, **run_kwargs)
        rows.append({
            "permutation": i + 1,
            "n_modules": int(stats.size),
            "max_F": float(np.max(stats)) if stats.size else np.nan,
            f"F_at_rank_{args.rank}": f_at_rank(stats, args.rank),
        })
        if (i + 1) % 100 == 0 or i == 0:
            elapsed = time.time() - start
            rate = elapsed / (i + 1)
            print(f"  permutation {i + 1}/{args.n_permutations}  "
                  f"({elapsed:.0f}s elapsed, ~{rate * (args.n_permutations - i - 1):.0f}s left)")

    null_df = pd.DataFrame(rows)
    null_df.to_csv(out_dir / "permutation_null_draws.csv", index=False)

    null_max = null_df["max_F"].to_numpy(dtype=float)
    null_rank = null_df[f"F_at_rank_{args.rank}"].to_numpy(dtype=float)

    summary = pd.DataFrame([
        empirical_row("max_F", obs_max, null_max, args.n_permutations),
        empirical_row(f"F_at_rank_{args.rank}", obs_rank_k, null_rank, args.n_permutations),
    ])
    summary.to_csv(out_dir / "permutation_null_summary.csv", index=False)

    print()
    with pd.option_context("display.width", 200):
        print(summary.to_string(index=False))
    print()
    print(f"Wrote {out_dir / 'permutation_null_summary.csv'}")
    print(f"Wrote {out_dir / 'permutation_null_draws.csv'}")


def permute_labels(labels: np.ndarray, strata: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    """Shuffle labels, within each stratum when strata are given."""
    if strata is None:
        return rng.permutation(labels)
    permuted = labels.copy()
    for stratum in np.unique(strata):
        idx = np.flatnonzero(strata == stratum)
        permuted[idx] = labels[rng.permutation(idx)]
    return permuted


def check_against_pipeline(observed: np.ndarray, *, network_dir: Path, factor: str) -> None:
    """Fail loudly if this re-implementation does not reproduce the pipeline's own F statistics."""
    assoc_path = network_dir / "modules" / "module_score_associations.csv"
    if not assoc_path.exists() or observed.size == 0:
        return
    assoc = pd.read_csv(assoc_path)
    pipeline = np.sort(assoc.loc[assoc["factor_col"].astype(str) == factor, "statistic"].dropna().to_numpy())
    if pipeline.size == 0:
        print(f"Note: {assoc_path.name} holds no tests for factor {factor!r}; skipping the reproduction check.")
        return
    mine = np.sort(observed)
    if pipeline.size != mine.size or not np.allclose(pipeline, mine, rtol=1e-6, atol=1e-8):
        raise RuntimeError(
            "The permutation code does not reproduce network_analysis.py on the unpermuted labels "
            f"({mine.size} modules, max F {mine.max():.4f} here; {pipeline.size} modules, max F {pipeline.max():.4f} "
            "in module_score_associations.csv). The null would not describe the reported run."
        )
    print(f"Reproduction check passed: {mine.size} module F statistics match module_score_associations.csv.")


def empirical_row(name: str, observed: float, null: np.ndarray, n_perm: int) -> dict[str, object]:
    null = null[np.isfinite(null)]
    n_ge = int(np.sum(null >= observed))
    return {
        "statistic": name,
        "observed": observed,
        "null_median": float(np.median(null)) if null.size else np.nan,
        "null_p95": float(np.percentile(null, 95)) if null.size else np.nan,
        "null_max": float(np.max(null)) if null.size else np.nan,
        "n_null_ge_observed": n_ge,
        "n_permutations": int(null.size),
        # Add-one estimator: never reports p = 0, which a finite permutation set cannot support.
        "empirical_p": (1 + n_ge) / (1 + null.size),
    }


def f_at_rank(values: np.ndarray, rank: int) -> float:
    if values.size < rank:
        return np.nan
    return float(np.sort(values)[::-1][rank - 1])


def load_inputs(
    *,
    manifest: dict,
    assays: list[str],
    network_group_by: str,
    isotope_settings: dict,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load one transformed matrix per assay plus the shared, aligned sample metadata."""
    diff_paths = manifest["global_differential_analysis_by_assay"]
    matrices: dict[str, pd.DataFrame] = {}
    feature_index: dict[str, pd.DataFrame] = {}
    metadata: dict[str, pd.DataFrame] = {}

    for assay in assays:
        root = infer_analysis_root(Path(diff_paths[assay]))
        matrix = pd.read_csv(root / "data" / "transformed_matrix_log2_imputed.csv", index_col=0)
        matrix.index = matrix.index.astype(str)
        matrix.columns = matrix.columns.astype(str)

        global_df = pd.read_csv(Path(diff_paths[assay]))
        if isotope_settings.get("enabled"):
            global_df, _ = collapse_isotopologues(
                global_df,
                matrix,
                assay=assay,
                mz_tol=float(isotope_settings["mz_tol"]),
                rt_tol=float(isotope_settings["rt_tol"]),
                min_corr=float(isotope_settings["min_correlation"]),
                max_charge=int(isotope_settings["max_charge"]),
            )

        # Restrict to the candidate pool that selection would actually see.
        candidates = [f for f in global_df["feature_id"].astype(str) if f in matrix.columns]
        matrices[assay] = matrix.loc[:, candidates]
        feature_index[assay] = pd.DataFrame({"feature_id": candidates, "assay": assay})

        meta = pd.read_csv(root / "data" / "sample_metadata.csv")
        meta["sample_id"] = meta["sample_id"].astype(str)
        metadata[assay] = meta

    common = sorted(set.intersection(*(set(m.index) for m in matrices.values())))
    for assay in assays:
        matrices[assay] = matrices[assay].loc[common]

    base = metadata[assays[0]].set_index("sample_id").loc[common].copy()
    base[network_group_by] = normalized_group_labels(base[network_group_by], network_group_by).astype(str)
    return matrices, base, feature_index


def one_run(
    *,
    matrices: dict[str, pd.DataFrame],
    labels: np.ndarray,
    feature_index: dict[str, pd.DataFrame],
    strata: np.ndarray | None,
    top_k: int,
    module_target_size: int,
    module_min_size: int,
    score_method: str,
    min_network_samples: int = MIN_NETWORK_SAMPLES,
) -> np.ndarray:
    """Full select -> network -> module -> score -> test pipeline. Returns module F statistics.

    ``labels`` define the within-group networks. Without ``strata`` they are
    also the levels of a one-way ANOVA; with ``strata`` every F is the nested
    test of (stratum x label) cell means against stratum means.
    """
    selected_rows: list[pd.DataFrame] = []
    blocks: list[np.ndarray] = []

    if strata is None:
        def f_columns(values: np.ndarray) -> np.ndarray:
            return anova_f_columns(values, labels)
    else:
        cells = np.char.add(np.char.add(strata.astype(str), "|"), labels.astype(str))

        def f_columns(values: np.ndarray) -> np.ndarray:
            return nested_f_columns(values, cells, strata)

    for assay, matrix in matrices.items():
        values = matrix.to_numpy(dtype=float)
        f_stats = f_columns(values)
        # Ranking by F descending is equivalent to the pipeline's q/p ascending ordering,
        # since every feature within an assay shares the same degrees of freedom.
        order = np.argsort(-np.nan_to_num(f_stats, nan=-np.inf))[:top_k]
        ids = matrix.columns[order].tolist()
        blocks.append(values[:, order])
        selected_rows.append(pd.DataFrame({
            "assay": assay,
            "feature_id": ids,
            "network_feature_id": [f"{assay}:{fid}" for fid in ids],
        }))

    # Column order of `combined` matches selected_df row order, which is what
    # detect_modules_from_network's node_index refers to.
    selected_df = pd.concat(selected_rows, ignore_index=True)
    combined = np.hstack(blocks)
    scaled = standardize(combined)

    f_values: list[float] = []
    for group in ordered_groups(pd.Series(labels)):
        mask = labels == group
        if mask.sum() < max(3, int(min_network_samples)):
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, thresholded, _ = compute_spearman_network(combined[mask])
        except ValueError:
            continue

        assignments, _ = detect_modules_from_network(
            matrix=thresholded,
            selected_df=selected_df,
            group_value=str(group),
            module_min_size=module_min_size,
            module_target_size=module_target_size,
        )
        retained = assignments[assignments["module_retained"].fillna(False)]
        if retained.empty:
            continue

        for _, member in retained.groupby("module_id", dropna=True):
            idx = member["node_index"].to_numpy(dtype=int)
            scores, _, _, _ = module_score_vector(scaled[:, idx], preferred_method=score_method)
            f_values.append(f_columns(scores.reshape(-1, 1))[0])

    return np.asarray([v for v in f_values if np.isfinite(v)], dtype=float)


def anova_f_columns(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """One-way ANOVA F for every column of ``X`` at once.

    Matches analysis.stats._anova_one_feature for complete data, which is what
    the transformed (imputed) matrices always are.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    levels, codes = np.unique(labels, return_inverse=True)
    counts = np.bincount(codes)
    keep = counts >= 2
    if keep.sum() < 2:
        return np.full(X.shape[1], np.nan)

    if not keep.all():
        mask = keep[codes]
        X, codes = X[mask], np.unique(labels[mask], return_inverse=True)[1]
        counts = np.bincount(codes)

    n_total, k = X.shape[0], counts.size
    df_between, df_within = k - 1, n_total - k
    if df_within <= 0:
        return np.full(X.shape[1], np.nan)

    sums = np.zeros((k, X.shape[1]), dtype=float)
    np.add.at(sums, codes, X)
    means = sums / counts[:, None]
    grand = X.mean(axis=0)

    ss_between = (counts[:, None] * (means - grand) ** 2).sum(axis=0)
    ss_within = ((X - means[codes]) ** 2).sum(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        f_stats = (ss_between / df_between) / (ss_within / df_within)
    return np.where(np.isfinite(f_stats), f_stats, np.nan)


def nested_f_columns(X: np.ndarray, full_labels: np.ndarray, reduced_labels: np.ndarray) -> np.ndarray:
    """Nested-model F for every column of ``X`` at once.

    Matches analysis.stats.nested_anova for complete data: cell means indexed
    by ``full_labels`` against the coarser means indexed by ``reduced_labels``.
    """
    X = np.asarray(X, dtype=float)
    rss_full, k_full = residual_ss_columns(X, full_labels)
    rss_reduced, k_reduced = residual_ss_columns(X, reduced_labels)
    df_effect, df_resid = k_full - k_reduced, X.shape[0] - k_full
    if df_effect <= 0 or df_resid <= 0:
        return np.full(X.shape[1], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_stats = ((rss_reduced - rss_full) / df_effect) / (rss_full / df_resid)
    return np.where(np.isfinite(f_stats), f_stats, np.nan)


def residual_ss_columns(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Residual sum of squares of every column about its group means, and the number of groups."""
    _, codes = np.unique(np.asarray(labels), return_inverse=True)
    counts = np.bincount(codes)
    sums = np.zeros((counts.size, X.shape[1]), dtype=float)
    np.add.at(sums, codes, X)
    means = sums / counts[:, None]
    return ((X - means[codes]) ** 2).sum(axis=0), int(counts.size)


def standardize(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    # Same guard as sklearn's StandardScaler: a near-constant column is left at
    # unit scale rather than blown up to +/-1e10 by division through its noise.
    sd[sd < 10 * np.finfo(float).eps * np.maximum(np.abs(mean), 1.0)] = 1.0
    return (X - mean) / sd


if __name__ == "__main__":
    main()
