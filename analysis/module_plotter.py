

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# =========================
# Edit these paths
# =========================
IN_PATH = Path(
    "../out/analysis/P_pre5_p_release_v1/stats/network_analysis/P__MP__MN__LP__LN_group_label_spearman_top30/modules/scores/module_scores_wide.csv"
)
OUT_PATH = Path(
    "../out/analysis/P_pre5_p_release_v1/stats/network_analysis/P__MP__MN__LP__LN_group_label_spearman_top30/modules/scores/module_scores_pca_condition_time.png"
)



def main() -> None:
    df = pd.read_csv(IN_PATH)

    required_cols = ["condition", "time_hours"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    metadata_cols = {
        "sample_id",
        "condition",
        "time_hours",
        "group_label",
        "time_point",
        "replicate",
    }

    feature_cols = [
        c
        for c in df.columns
        if c not in metadata_cols and pd.api.types.is_numeric_dtype(df[c])
    ]

    if len(feature_cols) < 2:
        raise ValueError(
            f"Need at least 2 numeric module-score columns for PCA, found {len(feature_cols)}."
        )

    X = df[feature_cols].copy()
    X = X.fillna(X.mean())

    X_scaled = StandardScaler().fit_transform(X)

    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_scaled)

    plot_df = df.copy()
    plot_df["PC1"] = coords[:, 0]
    plot_df["PC2"] = coords[:, 1]

    unique_conditions = sorted(plot_df["condition"].dropna().astype(str).unique())
    unique_times = sorted(plot_df["time_hours"].dropna().unique())

    # Same color for same condition
    cmap = plt.cm.get_cmap("tab10", max(len(unique_conditions), 1))
    condition_to_color = {
        condition: cmap(i) for i, condition in enumerate(unique_conditions)
    }

    # Same marker for same time_hours
    marker_cycle = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "*"]
    time_to_marker = {
        time_val: marker_cycle[i % len(marker_cycle)]
        for i, time_val in enumerate(unique_times)
    }

    fig, ax = plt.subplots(figsize=(10, 8))

    for _, row in plot_df.iterrows():
        condition = str(row["condition"])
        time_val = row["time_hours"]

        if pd.isna(condition) or pd.isna(time_val):
            continue

        ax.scatter(
            row["PC1"],
            row["PC2"],
            c=[condition_to_color[condition]],
            marker=time_to_marker[time_val],
            s=90,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.6,
        )

    ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}% var)")
    ax.set_title("PCA of Module Scores")
    ax.grid(True, alpha=0.25)

    # Condition legend (colors)
    condition_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=condition_to_color[condition],
            markeredgecolor="black",
            markersize=8,
            label=condition,
        )
        for condition in unique_conditions
    ]
    legend1 = ax.legend(
        handles=condition_handles,
        title="Condition",
        loc="upper right",
        frameon=True,
    )
    ax.add_artist(legend1)

    # Time legend (shapes)
    time_handles = [
        Line2D(
            [0],
            [0],
            marker=time_to_marker[time_val],
            color="gray",
            linestyle="None",
            markerfacecolor="gray",
            markeredgecolor="black",
            markersize=8,
            label=str(time_val),
        )
        for time_val in unique_times
    ]
    ax.legend(
        handles=time_handles,
        title="Time (hours)",
        loc="lower right",
        frameon=True,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()