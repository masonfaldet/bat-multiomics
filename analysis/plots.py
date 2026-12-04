from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage, leaves_list
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import SpectralEmbedding

from analysis.stats import merge_control_labels


_DISTINCT_12 = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#393b79",
    "#637939",
]


def _ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _metadata_aligned(samples_df: pd.DataFrame, X_df: pd.DataFrame) -> pd.DataFrame:
    aligned = samples_df.set_index("sample_id").loc[X_df.index].copy()
    if "group_label" in aligned.columns:
        aligned["group_label_original"] = aligned["group_label"]
        aligned["group_label"] = merge_control_labels(aligned["group_label"], label_col="group_label")
    return aligned


def _is_small_discrete(values: pd.Series, max_categories: int = 12) -> bool:
    return values.dropna().nunique() <= max_categories


def _plot_embedding(
    embed_df: pd.DataFrame,
    path: str | Path,
    *,
    x_col: str,
    y_col: str,
    color_col: str,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    values = embed_df[color_col]

    if (not pd.api.types.is_numeric_dtype(values)) or _is_small_discrete(values):
        categories = pd.Categorical(values)
        cats = list(categories.categories)
        color_map = {cat: _DISTINCT_12[i % len(_DISTINCT_12)] for i, cat in enumerate(cats)}
        for cat in cats:
            mask = values == cat
            ax.scatter(
                embed_df.loc[mask, x_col],
                embed_df.loc[mask, y_col],
                s=55,
                color=color_map[cat],
                label=str(cat),
                edgecolors="white",
                linewidths=0.5,
                alpha=0.9,
            )
        ax.legend(title=color_col, bbox_to_anchor=(1.02, 1), loc="upper left")
    else:
        scatter = ax.scatter(
            embed_df[x_col],
            embed_df[y_col],
            c=values.to_numpy(dtype=float),
            s=55,
            cmap="viridis",
            edgecolors="white",
            linewidths=0.5,
            alpha=0.9,
        )
        fig.colorbar(scatter, ax=ax, label=color_col)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(_ensure_parent(path), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_pca_plots(
    X_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    out_dir: str | Path,
    *,
    color_columns: Sequence[str] = ("condition", "time_hours", "group_label"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = Path(out_dir)
    n_components = min(5, X_df.shape[0], X_df.shape[1])
    if n_components < 2:
        raise ValueError("PCA requires at least two samples and two features after preprocessing.")
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X_df.to_numpy(dtype=float))

    score_cols = [f"PC{i + 1}" for i in range(scores.shape[1])]
    scores_df = _metadata_aligned(samples_df, X_df).copy()
    for i, col in enumerate(score_cols):
        scores_df[col] = scores[:, i]
    scores_df = scores_df.reset_index()

    explained_df = pd.DataFrame(
        {
            "component": score_cols,
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "explained_variance_percent": 100.0 * pca.explained_variance_ratio_,
        }
    )

    for color_col in color_columns:
        if color_col not in scores_df.columns:
            continue
        _plot_embedding(
            scores_df,
            out_dir / f"pca_by_{color_col}.png",
            x_col="PC1",
            y_col="PC2",
            color_col=color_col,
            title=f"PCA colored by {color_col}",
            xlabel=f"PC1 ({explained_df.loc[0, 'explained_variance_percent']:.1f}%)",
            ylabel=f"PC2 ({explained_df.loc[1, 'explained_variance_percent']:.1f}%)",
        )

    return scores_df, explained_df


def save_laplacian_eigenmap_plots(
    X_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    out_dir: str | Path,
    *,
    color_columns: Sequence[str] = ("condition", "time_hours", "group_label"),
    n_neighbors: int = 10,
) -> pd.DataFrame:
    out_dir = Path(out_dir)
    n_samples = X_df.shape[0]
    if n_samples < 3:
        raise ValueError("Laplacian Eigenmaps requires at least three samples.")
    use_neighbors = max(2, min(n_neighbors, n_samples - 1))
    embedding = SpectralEmbedding(n_components=2, n_neighbors=use_neighbors, affinity="nearest_neighbors", random_state=42)
    coords = embedding.fit_transform(X_df.to_numpy(dtype=float))

    embed_df = _metadata_aligned(samples_df, X_df).copy()
    embed_df["LE1"] = coords[:, 0]
    embed_df["LE2"] = coords[:, 1]
    embed_df = embed_df.reset_index()

    for color_col in color_columns:
        if color_col not in embed_df.columns:
            continue
        _plot_embedding(
            embed_df,
            out_dir / f"laplacian_eigenmap_by_{color_col}.png",
            x_col="LE1",
            y_col="LE2",
            color_col=color_col,
            title=f"Laplacian Eigenmap colored by {color_col}",
            xlabel="LE1",
            ylabel="LE2",
        )

    return embed_df


def save_lda_plots(
    X_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    out_dir: str | Path,
    *,
    color_columns: Sequence[str] = ("condition", "time_hours", "group_label"),
    label_col: str = "group_label",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = Path(out_dir)
    embed_df = _metadata_aligned(samples_df, X_df).copy()
    if label_col not in embed_df.columns:
        raise ValueError(f"{label_col!r} was not found in sample metadata.")

    y = embed_df[label_col].astype(str).to_numpy()
    n_classes = pd.Series(y).nunique()
    n_components = min(2, X_df.shape[1], n_classes - 1)
    if n_components < 2:
        raise ValueError("LDA requires at least three label classes and two retained components for a 2D plot.")

    lda = LinearDiscriminantAnalysis(n_components=n_components)
    coords = lda.fit_transform(X_df.to_numpy(dtype=float), y)

    lda_df = embed_df.copy()
    lda_df["LD1"] = coords[:, 0]
    lda_df["LD2"] = coords[:, 1]
    lda_df = lda_df.reset_index()

    explained_ratio = getattr(lda, "explained_variance_ratio_", None)
    explained_df = pd.DataFrame(
        {
            "component": ["LD1", "LD2"],
            "explained_variance_ratio": [np.nan, np.nan],
            "explained_variance_percent": [np.nan, np.nan],
        }
    )
    if explained_ratio is not None and len(explained_ratio) >= 2:
        explained_df.loc[0, "explained_variance_ratio"] = float(explained_ratio[0])
        explained_df.loc[1, "explained_variance_ratio"] = float(explained_ratio[1])
        explained_df.loc[0, "explained_variance_percent"] = 100.0 * float(explained_ratio[0])
        explained_df.loc[1, "explained_variance_percent"] = 100.0 * float(explained_ratio[1])

    for color_col in color_columns:
        if color_col not in lda_df.columns:
            continue
        xlab = "LD1"
        ylab = "LD2"
        if pd.notna(explained_df.loc[0, "explained_variance_percent"]):
            xlab = f"LD1 ({explained_df.loc[0, 'explained_variance_percent']:.1f}%)"
        if pd.notna(explained_df.loc[1, "explained_variance_percent"]):
            ylab = f"LD2 ({explained_df.loc[1, 'explained_variance_percent']:.1f}%)"
        _plot_embedding(
            lda_df,
            out_dir / f"lda_by_{color_col}.png",
            x_col="LD1",
            y_col="LD2",
            color_col=color_col,
            title=f"Linear Discriminant Analysis colored by {color_col}",
            xlabel=xlab,
            ylabel=ylab,
        )

    return lda_df, explained_df


def save_sample_correlation_heatmap(
    X_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    path: str | Path,
) -> pd.DataFrame:
    ordered = _metadata_aligned(samples_df, X_df)
    corr = np.corrcoef(X_df.to_numpy(dtype=float))
    corr_df = pd.DataFrame(corr, index=X_df.index, columns=X_df.index)
    corr_df = corr_df.loc[ordered.index, ordered.index]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr_df.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    fig.colorbar(im, ax=ax, label="Sample correlation")
    ax.set_xticks(range(len(corr_df.columns)))
    ax.set_xticklabels(corr_df.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(corr_df.index)))
    ax.set_yticklabels(corr_df.index, fontsize=6)
    ax.set_title("Sample-sample correlation heatmap")
    fig.tight_layout()
    fig.savefig(_ensure_parent(path), dpi=200, bbox_inches="tight")
    plt.close(fig)

    return corr_df


def save_sample_distance_heatmap(X_df: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    distances = squareform(pdist(X_df.to_numpy(dtype=float), metric="euclidean"))
    distance_df = pd.DataFrame(distances, index=X_df.index, columns=X_df.index)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(distance_df.to_numpy(), aspect="auto", cmap="viridis")
    fig.colorbar(im, ax=ax, label="Euclidean distance")
    ax.set_xticks(range(len(distance_df.columns)))
    ax.set_xticklabels(distance_df.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(distance_df.index)))
    ax.set_yticklabels(distance_df.index, fontsize=6)
    ax.set_title("Sample distance heatmap")
    fig.tight_layout()
    fig.savefig(_ensure_parent(path), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return distance_df


def save_hierarchical_clustering(
    X_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    path: str | Path,
) -> pd.DataFrame:
    Z = linkage(X_df.to_numpy(dtype=float), method="ward", metric="euclidean")
    aligned = _metadata_aligned(samples_df, X_df)
    label_to_color = {}
    if "group_label" in aligned.columns:
        categories = pd.Categorical(aligned["group_label"])
        label_to_color = {cat: _DISTINCT_12[i % len(_DISTINCT_12)] for i, cat in enumerate(categories.categories)}

    fig, ax = plt.subplots(figsize=(12, 6))
    dendrogram(Z, labels=X_df.index.to_list(), leaf_rotation=90, leaf_font_size=7, ax=ax)
    ax.set_title("Hierarchical clustering dendrogram")
    ax.set_ylabel("Ward linkage distance")
    if label_to_color:
        for tick in ax.get_xmajorticklabels():
            sample_id = tick.get_text()
            if sample_id in aligned.index:
                tick.set_color(label_to_color.get(aligned.loc[sample_id, "group_label"], "black"))
    fig.tight_layout()
    fig.savefig(_ensure_parent(path), dpi=200, bbox_inches="tight")
    plt.close(fig)

    order = leaves_list(Z)
    ordered_samples = aligned.iloc[order].reset_index()
    ordered_samples["leaf_order"] = np.arange(ordered_samples.shape[0])
    return ordered_samples


def save_contingency_heatmap(contingency_df: pd.DataFrame, path: str | Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(contingency_df.to_numpy(), aspect="auto", cmap="Blues")
    fig.colorbar(im, ax=ax, label="Count")
    ax.set_xticks(range(contingency_df.shape[1]))
    ax.set_xticklabels(contingency_df.columns, rotation=45, ha="right")
    ax.set_yticks(range(contingency_df.shape[0]))
    ax.set_yticklabels(contingency_df.index)
    ax.set_xlabel(contingency_df.columns.name or "label")
    ax.set_ylabel(contingency_df.index.name or "cluster")
    ax.set_title(title)
    for i in range(contingency_df.shape[0]):
        for j in range(contingency_df.shape[1]):
            ax.text(j, i, int(contingency_df.iat[i, j]), ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(_ensure_parent(path), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_top_variable_feature_heatmap(
    X_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    path: str | Path,
    *,
    top_n: int = 100,
) -> pd.DataFrame:
    ordered_samples = (
        _metadata_aligned(samples_df, X_df)
        .sort_values(["group_label", "condition", "time_hours", "replicate"])
    )
    X_ordered = X_df.loc[ordered_samples.index]
    variances = X_ordered.var(axis=0).sort_values(ascending=False)
    top_features = variances.head(min(top_n, X_ordered.shape[1])).index
    heatmap_df = X_ordered.loc[:, top_features]

    fig, ax = plt.subplots(figsize=(12, 8))
    vmax = float(np.nanmax(np.abs(heatmap_df.to_numpy()))) if heatmap_df.size else 1.0
    vmax = max(vmax, 1e-8)
    im = ax.imshow(heatmap_df.to_numpy().T, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax, label="Scaled abundance")
    ax.set_xticks(range(heatmap_df.shape[0]))
    ax.set_xticklabels(heatmap_df.index, rotation=90, fontsize=6)
    ax.set_yticks(range(heatmap_df.shape[1]))
    ax.set_yticklabels([str(col) for col in heatmap_df.columns], fontsize=6)
    ax.set_title(f"Top {heatmap_df.shape[1]} variable features")
    fig.tight_layout()
    fig.savefig(_ensure_parent(path), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return heatmap_df
