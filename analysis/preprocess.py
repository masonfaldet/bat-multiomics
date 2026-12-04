from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class FilterSummary:
    n_samples: int
    n_features_initial: int
    n_features_after_protein_filter: int
    n_features_after_missingness: int
    n_features_after_preprocess: int


def filter_groupwise_missingness(
    X_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    group_cols: Sequence[str] = ("condition", "time_hours"),
    min_prop: float = 0.6,
    min_group_n: int = 3,
    require_all_groups: bool = True,
) -> pd.DataFrame:
    """Keep features with >= min_prop observed values in each sufficiently large group."""
    meta = samples_df.set_index("sample_id").loc[X_df.index, list(group_cols)]
    keep_mask = None
    groups = meta.groupby(list(group_cols), observed=True)

    for _, pos in groups.indices.items():
        if len(pos) < min_group_n:
            continue
        prop = X_df.iloc[pos].notna().mean(axis=0).to_numpy()
        g_keep = prop >= min_prop
        if keep_mask is None:
            keep_mask = g_keep
        else:
            keep_mask = (keep_mask & g_keep) if require_all_groups else (keep_mask | g_keep)

    if keep_mask is None:
        return X_df.copy()
    return X_df.loc[:, X_df.columns[keep_mask]]


# Assays whose abundances carry an arbitrary per-sample scale (injected
# amount, extraction yield, biomass) and are not normalised upstream.
SAMPLE_NORMALIZED_ASSAYS = ("LP", "LN", "MP", "MN")
# Assays in which an exact zero is a non-detect rather than a measurement.
ZERO_IS_MISSING_ASSAYS = ("LP", "LN", "MP", "MN", "P")


def zeros_to_missing(X_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Recode exact zeros as missing. Returns the matrix and the number recoded.

    Reporter-ion and peak-area tables write 0 for "no signal". Left as numbers
    they become log2(0 + eps), several log2 units below every real value, and
    dominate the variance of the feature.
    """
    values = X_df.to_numpy(dtype=float)
    n_zero = int(np.sum(values == 0))
    return X_df.mask(X_df == 0), n_zero


def pqn_normalize(X_df: pd.DataFrame, *, min_reference_features: int = 50) -> tuple[pd.DataFrame, pd.Series]:
    """Probabilistic quotient normalisation on the raw (linear) scale.

    Each sample i is divided by a dilution factor

        s_i = median_j ( x_ij / r_j ),    r_j = median_i x_ij,

    the median being taken over the features observed in sample i. A change
    shared by most features of a sample (less material, lower injection) is
    absorbed by s_i; changes in composition are kept. Factors are rescaled to
    geometric mean 1 so the overall intensity scale is unchanged.
    """
    values = X_df.to_numpy(dtype=float)
    reference = np.nanmedian(values, axis=0)
    usable = np.isfinite(reference) & (reference > 0)
    if int(usable.sum()) < min_reference_features:
        raise ValueError(
            f"PQN needs at least {min_reference_features} features with a positive reference; got {int(usable.sum())}."
        )
    quotients = values[:, usable] / reference[usable]
    factors = np.nanmedian(quotients, axis=1)
    if not np.all(np.isfinite(factors) & (factors > 0)):
        raise ValueError("PQN produced a non-positive or undefined dilution factor for at least one sample.")
    factors = factors / np.exp(np.mean(np.log(factors)))
    normalized = pd.DataFrame(values / factors[:, None], index=X_df.index, columns=X_df.columns)
    return normalized, pd.Series(factors, index=X_df.index, name="pqn_factor")


class Log2WithPseudocount(BaseEstimator, TransformerMixin):
    """Apply log2(x + eps) with per-feature eps = 0.5 * min_positive_j."""

    def __init__(self, fallback_eps: float = 1e-3):
        self.fallback_eps = float(fallback_eps)
        self.eps_: Optional[np.ndarray] = None

    def fit(self, X, y=None):
        X = np.asarray(X)
        mins = []
        for j in range(X.shape[1]):
            col = X[:, j]
            pos = col[col > 0]
            if pos.size:
                mins.append(0.5 * float(np.nanmin(pos)))
            else:
                mins.append(self.fallback_eps)
        eps = np.array(mins, dtype=np.float32)
        eps[~np.isfinite(eps)] = self.fallback_eps
        eps[eps <= 0] = self.fallback_eps
        self.eps_ = eps
        return self

    def transform(self, X):
        if self.eps_ is None:
            raise RuntimeError("Log2WithPseudocount must be fitted before transform.")
        X = np.asarray(X, dtype=np.float32)
        return np.log2(X + self.eps_)


class LabelAgnosticTwoStepImputer(BaseEstimator, TransformerMixin):
    """Two-step label-agnostic imputation compatible with scikit-learn."""

    def __init__(
        self,
        noise_scale: float = 0.01,
        nan_threshold: float = 0.5,
        k: int = 5,
        random_state: Optional[int] = 42,
        drop_all_nan_in_any_label: bool = False,
    ):
        self.noise_scale = float(noise_scale)
        self.nan_threshold = float(nan_threshold)
        self.k = int(k)
        self.random_state = random_state
        self.drop_all_nan_in_any_label = bool(drop_all_nan_in_any_label)
        self.min_impute_: Optional[dict[int, float]] = None
        self.step1_cols_: Optional[np.ndarray] = None
        self.keep_cols_mask_: Optional[np.ndarray] = None
        self.imputer_: Optional[KNNImputer] = None
        self.n_features_in_: Optional[int] = None

    def _rng(self):
        return np.random.default_rng(self.random_state)

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        _, p = X.shape
        self.n_features_in_ = p

        keep_mask = np.ones(p, dtype=bool)
        if self.drop_all_nan_in_any_label and y is not None:
            y_arr = np.asarray(y)
            for lab in np.unique(y_arr):
                grp = X[y_arr == lab]
                all_nan_cols = np.isnan(grp).all(axis=0)
                keep_mask &= ~all_nan_cols

        self.keep_cols_mask_ = keep_mask
        Xk = X[:, keep_mask]

        frac_nan = np.mean(np.isnan(Xk), axis=0)
        step1_cols = frac_nan >= self.nan_threshold
        self.step1_cols_ = step1_cols
        self.min_impute_ = {}

        X_step1 = Xk.copy()
        rng = self._rng()
        for j in np.where(step1_cols)[0]:
            col = X_step1[:, j]
            nan_mask = np.isnan(col)
            if nan_mask.all():
                continue
            min_val = float(np.nanmin(col))
            base = min_val / 5.0
            noise = rng.uniform(0.0, self.noise_scale * base, size=nan_mask.sum())
            col[nan_mask] = base + noise
            X_step1[:, j] = col
            self.min_impute_[int(j)] = min_val

        self.imputer_ = KNNImputer(n_neighbors=self.k, weights="distance")
        self.imputer_.fit(X_step1)
        return self

    def transform(self, X):
        if self.imputer_ is None or self.keep_cols_mask_ is None or self.step1_cols_ is None:
            raise RuntimeError("LabelAgnosticTwoStepImputer is not fitted.")
        X = np.asarray(X, dtype=np.float32)
        Xk = X[:, self.keep_cols_mask_]
        X_step1 = Xk.copy()
        rng = self._rng()
        for j, min_val in self.min_impute_.items():
            col = X_step1[:, j]
            nan_mask = np.isnan(col)
            if nan_mask.any():
                base = float(min_val) / 5.0
                noise = rng.uniform(0.0, self.noise_scale * base, size=nan_mask.sum())
                col[nan_mask] = base + noise
                X_step1[:, j] = col
        return self.imputer_.transform(X_step1)


def make_preprocess_pipeline(
    imputer: str = "median",
    scale: str = "standard",
    *,
    knn_k: int = 5,
    two_step_noise_scale: float = 0.01,
    two_step_nan_threshold: float = 0.5,
    two_step_k: int = 5,
    two_step_random_state: int = 42,
    two_step_drop_all_nan_in_any_label: bool = False,
) -> Pipeline:
    steps = []
    if imputer == "two_step_label_agnostic":
        steps.append(
            (
                "two_step",
                LabelAgnosticTwoStepImputer(
                    noise_scale=two_step_noise_scale,
                    nan_threshold=two_step_nan_threshold,
                    k=two_step_k,
                    random_state=two_step_random_state,
                    drop_all_nan_in_any_label=two_step_drop_all_nan_in_any_label,
                ),
            )
        )
        steps.append(("log2", Log2WithPseudocount(fallback_eps=1e-3)))
    else:
        steps.append(("log2", Log2WithPseudocount(fallback_eps=1e-3)))
        if imputer == "median":
            steps.append(("impute", SimpleImputer(strategy="median")))
        elif imputer == "knn":
            steps.append(("impute", KNNImputer(n_neighbors=knn_k, weights="distance")))
        else:
            raise ValueError("imputer must be 'median', 'knn', or 'two_step_label_agnostic'")

    if scale == "standard":
        steps.append(("scale", StandardScaler(with_mean=True, with_std=True)))
    elif scale == "none":
        pass
    else:
        raise ValueError("scale must be 'standard' or 'none'")
    return Pipeline(steps)


def filter_proteomics_features(
    feature_df: pd.DataFrame,
    min_n_pep: int | None = None,
    min_n_unique_pep: int | None = None,
    rule: str = "any",
) -> pd.Index:
    if {"n_pep", "n_unique_pep"}.difference(feature_df.columns):
        return feature_df["feature_id"]

    conditions = []
    if min_n_pep is not None:
        conditions.append(feature_df["n_pep"].fillna(-np.inf) >= min_n_pep)
    if min_n_unique_pep is not None:
        conditions.append(feature_df["n_unique_pep"].fillna(-np.inf) >= min_n_unique_pep)

    if not conditions:
        return feature_df["feature_id"]

    if rule == "all":
        keep = np.logical_and.reduce(conditions)
    elif rule == "any":
        keep = np.logical_or.reduce(conditions)
    else:
        raise ValueError("rule must be 'any' or 'all'")
    return feature_df.loc[keep, "feature_id"]


def align_feature_table(feature_df: pd.DataFrame, columns: Sequence[int]) -> pd.DataFrame:
    feature_df = feature_df.set_index("feature_id").loc[list(columns)].reset_index()
    return feature_df


def _feature_columns_after_pipeline(pipeline: Pipeline, feature_columns: Sequence[int]) -> list[int]:
    feature_columns = list(feature_columns)
    if "two_step" in pipeline.named_steps:
        keep_mask = pipeline.named_steps["two_step"].keep_cols_mask_
        if keep_mask is not None:
            feature_columns = [col for col, keep in zip(feature_columns, keep_mask) if keep]
    return feature_columns


def fit_transform_matrices(
    X_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    *,
    label_col_for_two_step: str = "group_label",
    imputer: str = "median",
    knn_k: int = 5,
    two_step_noise_scale: float = 0.01,
    two_step_nan_threshold: float = 0.5,
    two_step_k: int = 5,
    two_step_random_state: int = 42,
    two_step_drop_all_nan_in_any_label: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, Pipeline, Pipeline]:
    y = samples_df[label_col_for_two_step].to_numpy() if label_col_for_two_step in samples_df.columns else None

    inference_pipeline = make_preprocess_pipeline(
        imputer=imputer,
        scale="none",
        knn_k=knn_k,
        two_step_noise_scale=two_step_noise_scale,
        two_step_nan_threshold=two_step_nan_threshold,
        two_step_k=two_step_k,
        two_step_random_state=two_step_random_state,
        two_step_drop_all_nan_in_any_label=two_step_drop_all_nan_in_any_label,
    )
    X_infer = inference_pipeline.fit_transform(X_df.to_numpy(dtype=np.float32), y=y)
    infer_cols = _feature_columns_after_pipeline(inference_pipeline, X_df.columns)
    transformed_df = pd.DataFrame(X_infer, index=X_df.index, columns=infer_cols)

    pca_pipeline = make_preprocess_pipeline(
        imputer=imputer,
        scale="standard",
        knn_k=knn_k,
        two_step_noise_scale=two_step_noise_scale,
        two_step_nan_threshold=two_step_nan_threshold,
        two_step_k=two_step_k,
        two_step_random_state=two_step_random_state,
        two_step_drop_all_nan_in_any_label=two_step_drop_all_nan_in_any_label,
    )
    X_scaled = pca_pipeline.fit_transform(X_df.to_numpy(dtype=np.float32), y=y)
    scaled_cols = _feature_columns_after_pipeline(pca_pipeline, X_df.columns)
    scaled_df = pd.DataFrame(X_scaled, index=X_df.index, columns=scaled_cols)

    if list(transformed_df.columns) != list(scaled_df.columns):
        raise RuntimeError("Inference and PCA pipelines produced different feature sets.")

    return transformed_df, scaled_df, inference_pipeline, pca_pipeline
