from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


@dataclass
class ClusterMetrics:
    n_clusters: int
    adjusted_rand_index: float
    normalized_mutual_info: float


_CONTROL_LABEL_MAP = {"C1": "C", "C6": "C", "C24": "C", "C48": "C"}


def merge_control_labels(labels: pd.Series | np.ndarray | list, *, label_col: str = "group_label") -> pd.Series:
    series = pd.Series(labels, copy=True)
    if label_col == "group_label":
        return series.replace(_CONTROL_LABEL_MAP)
    return series


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        value = min(prev, ranked[i] * n / rank)
        adjusted[i] = value
        prev = value
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def _anova_one_feature(values: np.ndarray, labels: np.ndarray) -> dict[str, float]:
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


# Name of the time-adjusted infection factor. It is not a metadata column: it
# denotes the nested-model test of condition within time (see nested_anova).
CONDITION_ADJ_TIME = "condition_adj_time"
_NESTED_FULL_COLS = ("condition", "time_hours")
_NESTED_REDUCED_COLS = ("time_hours",)


def cell_labels(frame: pd.DataFrame, columns: tuple[str, ...] | list[str]) -> np.ndarray:
    """One string label per row identifying its level combination of ``columns``."""
    return frame[list(columns)].astype(str).agg("|".join, axis=1).to_numpy()


def nested_anova(values: np.ndarray, full_labels: np.ndarray, reduced_labels: np.ndarray) -> dict[str, float]:
    """Extra-sum-of-squares F test of a cell-means model against a coarser one.

    ``full_labels`` index the cells of the full model (here condition x time)
    and ``reduced_labels`` the cells of the reduced model (here time alone);
    the reduced partition must be coarser than the full one. With k_f and k_r
    cells and n observations,

        F = [(RSS_r - RSS_f) / (k_f - k_r)] / [RSS_f / (n - k_f)]

    on (k_f - k_r, n - k_f) degrees of freedom. For condition x time versus
    time this tests "does condition change the mean at any time point?", so a
    feature that only drifts with time in culture is not called. The reported
    effect sizes are partial (the reduced model's variance is removed first).
    """
    nan_row = {"statistic": np.nan, "p_value": np.nan, "eta_sq": np.nan, "omega_sq": np.nan}
    values = np.asarray(values, dtype=float)
    full_labels = np.asarray(full_labels)
    reduced_labels = np.asarray(reduced_labels)
    valid = np.isfinite(values) & pd.notna(full_labels) & pd.notna(reduced_labels)
    values, full_labels, reduced_labels = values[valid], full_labels[valid], reduced_labels[valid]
    if values.size == 0:
        return nan_row

    frame = pd.DataFrame({"y": values, "full": full_labels, "reduced": reduced_labels})
    if (frame.groupby("full")["reduced"].nunique() > 1).any():
        raise ValueError("nested_anova requires the reduced partition to be coarser than the full partition.")
    k_full = int(frame["full"].nunique())
    k_reduced = int(frame["reduced"].nunique())
    n_total = int(frame.shape[0])
    df_effect = k_full - k_reduced
    df_resid = n_total - k_full
    if df_effect <= 0 or df_resid <= 0:
        return nan_row

    rss_full = float(((frame["y"] - frame.groupby("full")["y"].transform("mean")) ** 2).sum())
    rss_reduced = float(((frame["y"] - frame.groupby("reduced")["y"].transform("mean")) ** 2).sum())
    ss_effect = rss_reduced - rss_full
    ms_resid = rss_full / df_resid
    if not ms_resid > 0:
        return nan_row

    f_stat = (ss_effect / df_effect) / ms_resid
    return {
        "statistic": float(f_stat),
        "p_value": float(stats.f.sf(f_stat, df_effect, df_resid)),
        "eta_sq": float(ss_effect / rss_reduced) if rss_reduced > 0 else np.nan,
        "omega_sq": float(df_effect * (f_stat - 1.0) / (df_effect * (f_stat - 1.0) + n_total)),
        "df_between": float(df_effect),
        "df_within": float(df_resid),
    }


def _kruskal_one_feature(values: np.ndarray, labels: np.ndarray) -> dict[str, float]:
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


def global_differential_analysis(
    X_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    *,
    factor_col: str = "group_label",
    method: str = "anova",
) -> pd.DataFrame:
    sample_meta = samples_df.set_index("sample_id").loc[X_df.index]
    nested = factor_col == CONDITION_ADJ_TIME
    if nested:
        if method != "anova":
            raise ValueError(f"factor {CONDITION_ADJ_TIME!r} is a nested-model F test and requires method='anova'.")
        # Cells of the full model; the reduced model keeps time alone.
        labels = cell_labels(sample_meta, _NESTED_FULL_COLS)
        reduced_labels = cell_labels(sample_meta, _NESTED_REDUCED_COLS)
    else:
        labels = merge_control_labels(sample_meta[factor_col], label_col=factor_col).to_numpy()
        reduced_labels = None
    feature_meta = feature_df.set_index("feature_id")
    rows = []

    for feature_id in X_df.columns:
        values = X_df[feature_id].to_numpy(dtype=float)
        if nested:
            stats_row = nested_anova(values, labels, reduced_labels)
        elif method == "anova":
            stats_row = _anova_one_feature(values, labels)
        elif method == "kruskal":
            stats_row = _kruskal_one_feature(values, labels)
        else:
            raise ValueError("method must be 'anova' or 'kruskal'")

        value_frame = pd.DataFrame({"value": values, factor_col: labels})
        if nested:
            value_frame["_reduced"] = reduced_labels
        value_frame = value_frame.dropna()
        group_means = value_frame.groupby(factor_col, observed=True)["value"].mean()
        if group_means.empty:
            max_group_mean_diff = np.nan
        elif nested:
            # Largest gap between two conditions at the same time point.
            cell_means = value_frame.groupby(["_reduced", factor_col], observed=True)["value"].mean()
            spread = cell_means.groupby(level=0).max() - cell_means.groupby(level=0).min()
            max_group_mean_diff = float(spread.max())
        else:
            max_group_mean_diff = float(group_means.max() - group_means.min())
        observed_groups = int(group_means.shape[0])
        observed_n = int(np.isfinite(values).sum())
        missing_fraction = float(np.mean(~np.isfinite(values)))

        row = {
            "feature_id": feature_id,
            "feature_label": feature_meta.at[feature_id, "feature_label"],
            "n_observed": observed_n,
            "n_groups_observed": observed_groups,
            "missing_fraction": missing_fraction,
            "max_group_mean_diff": max_group_mean_diff,
            "factor_col": factor_col,
            "control_labels_merged": bool(factor_col == "group_label"),
            **stats_row,
        }
        for meta_col in feature_meta.columns:
            if meta_col != "feature_label":
                row[meta_col] = feature_meta.at[feature_id, meta_col]
        rows.append(row)

    result_df = pd.DataFrame(rows)
    result_df["q_value"] = benjamini_hochberg(result_df["p_value"].fillna(1.0).to_numpy())
    return result_df.sort_values(["q_value", "p_value", "feature_id"]).reset_index(drop=True)


def agglomerative_cluster_against_labels(
    X_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    *,
    label_col: str = "group_label",
) -> tuple[pd.DataFrame, ClusterMetrics, pd.DataFrame]:
    assignments = samples_df.set_index("sample_id").loc[X_df.index].copy()

    raw_labels = assignments[label_col].astype("object")
    merged_labels = merge_control_labels(raw_labels, label_col=label_col)
    assignments[f"{label_col}_original"] = raw_labels
    assignments[label_col] = merged_labels

    n_clusters = int(merged_labels.nunique())
    model = AgglomerativeClustering(n_clusters=n_clusters, metric="euclidean", linkage="ward")
    pred = model.fit_predict(X_df.to_numpy(dtype=float))

    assignments["cluster_id"] = pred
    assignments = assignments.reset_index()

    contingency = pd.crosstab(assignments["cluster_id"], assignments[label_col], dropna=False)
    metrics = ClusterMetrics(
        n_clusters=n_clusters,
        adjusted_rand_index=float(adjusted_rand_score(merged_labels, pred)),
        normalized_mutual_info=float(normalized_mutual_info_score(merged_labels, pred)),
    )
    return assignments, metrics, contingency
