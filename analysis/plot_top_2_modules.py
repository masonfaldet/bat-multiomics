"""Publication figure for the two top-ranked network modules.

Ranks the modules written by ``analysis/network_analysis.py`` on their ANOVA
association with a sample metadata factor (``group_label`` by default), then
draws a three-panel figure of the sample-level module scores:

    a) joint scatter of the two module scores, coloured by condition and
       shaped by time point, with per-condition 95% confidence ellipses;
    b) module 1 scores across the levels of the ranking factor;
    c) module 2 scores across the levels of the ranking factor.

Module ranking is delegated to ``analysis.export_top_modules.rank_modules`` so
the figure and the exported top-module tables always agree.

Example
-------
    python analysis/plot_top_2_modules.py \
      --network-dir out/analysis/P_pre5_p_release_v1/stats/network_analysis/\
P__MP__MN__LP__LN_group_label_spearman_top30 \
      --factor group_label
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy import stats as scipy_stats

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.export_top_modules import rank_modules  # noqa: E402
from analysis.stats import merge_control_labels  # noqa: E402


# Paper theme palette, keyed by condition-by-time group. Hex values are the
# R colour names used in the manuscript figures:
#   lavenderblush1 gray75 lavenderblush4 gray1
#   goldenrod1 sienna2 orangered3 darkred
#   lightblue dodgerblue steelblue royalblue4
GROUP_COLORS = {
    "C1": "#FFF0F5", "C6": "#BFBFBF", "C24": "#8B8386", "C48": "#030303",
    "S1": "#FFC125", "S6": "#EE7942", "S24": "#CD3700", "S48": "#8B0000",
    "B1": "#ADD8E6", "B6": "#1E90FF", "B24": "#4682B4", "B48": "#27408B",
}

# One colour per condition: the 6 h group stands in for its whole condition.
CONDITION_COLORS = {
    "Control": GROUP_COLORS["C6"],
    "SARS": GROUP_COLORS["S6"],
    "Banal": GROUP_COLORS["B6"],
}

# Manuscript order: control, then SARS-CoV-2, then B52-CoV.
CONDITION_ORDER = ["Control", "SARS", "Banal"]

# Virus names for display. The stored condition codes stay untouched so the
# figures keep matching the CSVs and the module ids (S6__M20, B1__M14, ...).
CONDITION_DISPLAY = {
    "SARS": "SARS-CoV-2",
    "Banal": "B52-CoV",
}

FALLBACK_COLORS = ["#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442"]
TIME_MARKERS = ["o", "s", "^", "D", "P", "X", "v", "<"]

# Markers carry a dark outline rather than the usual white one: it holds up for
# the pale control fill and keeps the three conditions outlined identically.
MARKER_EDGE = "#2E2E2E"

PANEL_LETTER_KW = dict(fontsize=11, fontweight="bold", va="bottom", ha="left")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Draw a publication-quality figure of the sample scores for the two modules most "
            "strongly associated with a metadata factor (ANOVA on module scores)."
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
        help="Metadata factor to rank modules on and to stratify panels b/c by (default: group_label).",
    )
    parser.add_argument(
        "--color-by",
        default="condition",
        help="Sample metadata column mapped to point colour in panel a (default: condition).",
    )
    parser.add_argument(
        "--marker-by",
        default="time_hours",
        help="Sample metadata column mapped to marker shape in panel a (default: time_hours).",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=None,
        help=(
            "Output path without extension "
            "(default: <network-dir>/modules/plots/module_top_2_<factor>)."
        ),
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf"],
        help="Output formats to write (default: png pdf).",
    )
    parser.add_argument("--dpi", type=int, default=600, help="Raster output resolution (default: 600).")
    parser.add_argument(
        "--figsize",
        nargs=2,
        type=float,
        default=[7.2, 5.6],
        help="Figure width and height in inches (default: 7.2 5.6, i.e. 183 mm double-column).",
    )
    parser.add_argument(
        "--legend-loc",
        default="upper left",
        help=(
            "Matplotlib loc for the condition legend in panel a (default: 'upper left'). "
            "Set per figure so the legends miss the data, e.g. 'upper right'."
        ),
    )
    parser.add_argument(
        "--marker-legend-loc",
        default="lower right",
        help="Matplotlib loc for the time-point legend in panel a (default: 'lower right').",
    )
    parser.add_argument(
        "--annotate-provenance",
        action="store_true",
        help="Add a small footer recording the source directory and ranking rule.",
    )
    parser.add_argument(
        "--ellipses",
        action="store_true",
        help=(
            "Overlay per-condition 95%% confidence ellipses in panel a. Off by default: the "
            "ellipse assumes an approximately Gaussian cloud, which is misleading when a "
            "condition splits across time points."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    network_dir = args.network_dir.resolve()
    modules_dir = network_dir / "modules"

    assoc_path = modules_dir / "module_score_associations.csv"
    scores_path = modules_dir / "scores" / "module_scores_long.csv"
    for path in (assoc_path, scores_path):
        if not path.exists():
            raise FileNotFoundError(f"Expected module output not found: {path}")

    ranked = rank_modules(pd.read_csv(assoc_path), factor=args.factor)
    if ranked.shape[0] < 2:
        raise ValueError(f"Fewer than two modules are available for factor_col={args.factor!r}.")
    top2 = ranked.head(2).reset_index(drop=True)

    scores_long = pd.read_csv(scores_path)
    required = {"sample_id", "module_id", "module_score", args.factor, args.color_by, args.marker_by}
    missing = required - set(scores_long.columns)
    if missing:
        raise ValueError(f"module_scores_long.csv is missing required columns: {sorted(missing)}")
    scores_long["module_id"] = scores_long["module_id"].astype(str)

    module_ids = top2["module_id"].astype(str).tolist()
    plot_df = build_plot_frame(scores_long, module_ids=module_ids, factor=args.factor)

    output_stem = args.output_stem or (modules_dir / "plots" / f"module_top_2_{args.factor}")
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    fig = draw_figure(
        plot_df,
        top2=top2,
        factor=args.factor,
        color_by=args.color_by,
        marker_by=args.marker_by,
        figsize=tuple(args.figsize),
        draw_ellipses=args.ellipses,
        legend_loc=args.legend_loc,
        marker_legend_loc=args.marker_legend_loc,
        provenance=(
            f"Source: {network_dir}  |  modules ranked by ANOVA of module scores on "
            f"{args.factor} (Benjamini-Hochberg across all {len(ranked)} modules)"
            if args.annotate_provenance
            else None
        ),
    )

    written: list[Path] = []
    for fmt in args.formats:
        path = output_stem.with_suffix(f".{fmt}")
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
        written.append(path)
    plt.close(fig)

    data_path = output_stem.with_name(output_stem.name + "_plotdata.csv")
    plot_df.to_csv(data_path, index=False)

    print(f"Top 2 modules by ANOVA on module scores vs {args.factor}:")
    with pd.option_context("display.width", 200):
        print(
            top2[
                ["module_id", "network_group", "module_size", "assays_present",
                 "anova_F", "p_value", "q_value_global", "omega_sq"]
            ].to_string(index=False)
        )
    print()
    for path in written:
        print(f"Wrote figure -> {path}")
    print(f"Wrote plotted data -> {data_path}")


def build_plot_frame(scores_long: pd.DataFrame, *, module_ids: list[str], factor: str) -> pd.DataFrame:
    """One row per sample, with a score column per selected module."""
    subset = scores_long[scores_long["module_id"].isin(module_ids)].copy()
    if subset.empty:
        raise ValueError("No rows in module_scores_long.csv matched the selected modules.")

    meta_cols = [c for c in subset.columns if c not in {
        "module_id", "module_score", "module_size", "assays_present",
        "score_method", "score_explained_variance_ratio", "network_group",
    }]
    metadata = subset[meta_cols].drop_duplicates(subset=["sample_id"]).set_index("sample_id")

    wide = subset.pivot_table(index="sample_id", columns="module_id", values="module_score", aggfunc="first")
    missing = [m for m in module_ids if m not in wide.columns]
    if missing:
        raise ValueError(f"Module scores are missing for: {missing}")

    out = metadata.join(wide[module_ids]).reset_index()
    # The ANOVA merges C1/C6/C24/C48 into a single control level; mirror that here
    # so the panels show exactly the groups that were tested.
    out[factor] = merge_control_labels(out[factor], label_col=factor).astype(str)
    return out.dropna(subset=module_ids).reset_index(drop=True)


def draw_figure(
    plot_df: pd.DataFrame,
    *,
    top2: pd.DataFrame,
    factor: str,
    color_by: str,
    marker_by: str,
    figsize: tuple[float, float],
    draw_ellipses: bool,
    provenance: str | None,
    legend_loc: str = "upper left",
    marker_legend_loc: str = "lower right",
) -> plt.Figure:
    apply_style()

    color_levels = order_by_reference(ordered_levels(plot_df[color_by]), CONDITION_ORDER)
    marker_levels = ordered_levels(plot_df[marker_by])
    color_map = build_color_map(color_levels)
    marker_map = {level: TIME_MARKERS[i % len(TIME_MARKERS)] for i, level in enumerate(marker_levels)}
    factor_levels = ordered_factor_levels(plot_df, factor=factor, color_by=color_by, marker_by=marker_by)

    fig = plt.figure(figsize=figsize)
    grid = fig.add_gridspec(
        2, 2, width_ratios=[1.32, 1.0], height_ratios=[1.0, 1.0], wspace=0.30, hspace=0.22
    )
    ax_scatter = fig.add_subplot(grid[:, 0])
    ax_top = fig.add_subplot(grid[0, 1])
    ax_bottom = fig.add_subplot(grid[1, 1], sharex=ax_top)

    draw_scatter_panel(
        ax_scatter,
        plot_df,
        top2=top2,
        color_by=color_by,
        marker_by=marker_by,
        color_map=color_map,
        marker_map=marker_map,
        color_levels=color_levels,
        marker_levels=marker_levels,
        draw_ellipses=draw_ellipses,
        legend_loc=legend_loc,
        marker_legend_loc=marker_legend_loc,
    )

    for ax, position in zip((ax_top, ax_bottom), range(2)):
        draw_group_panel(
            ax,
            plot_df,
            module_row=top2.iloc[position],
            factor=factor,
            factor_levels=factor_levels,
            color_by=color_by,
            color_map=color_map,
            show_xticklabels=(position == 1),
        )

    for ax, letter, dx in ((ax_scatter, "a", -0.13), (ax_top, "b", -0.19), (ax_bottom, "c", -0.19)):
        ax.text(dx, 1.03, letter, transform=ax.transAxes, **PANEL_LETTER_KW)

    if provenance:
        fig.text(0.005, -0.02, provenance, fontsize=5.5, color="#777777", ha="left", va="top")

    fig.align_ylabels([ax_top, ax_bottom])
    return fig


def draw_scatter_panel(
    ax: plt.Axes,
    plot_df: pd.DataFrame,
    *,
    top2: pd.DataFrame,
    color_by: str,
    marker_by: str,
    color_map: dict[str, str],
    marker_map: dict[str, str],
    color_levels: list[str],
    marker_levels: list[str],
    draw_ellipses: bool,
    legend_loc: str = "upper left",
    marker_legend_loc: str = "lower right",
) -> None:
    x_id, y_id = top2["module_id"].astype(str).tolist()

    ax.axhline(0.0, color="#CCCCCC", linewidth=0.6, zorder=0)
    ax.axvline(0.0, color="#CCCCCC", linewidth=0.6, zorder=0)

    if draw_ellipses:
        for level in color_levels:
            sub = plot_df[plot_df[color_by].astype(str) == level]
            add_confidence_ellipse(ax, sub[x_id].to_numpy(), sub[y_id].to_numpy(), color=color_map[level])

    for color_level in color_levels:
        for marker_level in marker_levels:
            sub = plot_df[
                (plot_df[color_by].astype(str) == color_level)
                & (plot_df[marker_by].astype(str) == marker_level)
            ]
            if sub.empty:
                continue
            ax.scatter(
                sub[x_id],
                sub[y_id],
                facecolor=color_map[color_level],
                marker=marker_map[marker_level],
                s=40,
                alpha=0.95,
                linewidths=0.55,
                edgecolors=MARKER_EDGE,
                zorder=3,
            )

    ax.set_xlabel(module_axis_label(top2.iloc[0]))
    ax.set_ylabel(module_axis_label(top2.iloc[1]))
    ax.set_title("Sample scores in the two top-ranked modules", pad=6, fontsize=9)
    ax.grid(True, color="#EDEDED", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    # Extra room for the in-axes legends.
    ax.margins(x=0.06, y=0.09)

    color_handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=color_map[level],
               markeredgecolor=MARKER_EDGE, markeredgewidth=0.55, markersize=5.5,
               label=display_level(level, color_by))
        for level in color_levels
    ]
    # Unfilled glyphs, so the shape legend cannot be misread as encoding a colour level.
    marker_handles = [
        Line2D([], [], marker=marker_map[level], linestyle="none", markerfacecolor="white",
               markeredgecolor="#444444", markeredgewidth=0.9, markersize=5.5,
               label=format_level(level, marker_by))
        for level in marker_levels
    ]
    legend_color = style_legend(
        ax.legend(
            handles=color_handles, title=pretty_name(color_by), loc=legend_loc,
            handletextpad=0.4, labelspacing=0.3, borderpad=0.3,
        )
    )
    ax.add_artist(legend_color)

    style_legend(
        ax.legend(
            handles=marker_handles, title=pretty_name(marker_by), loc=marker_legend_loc,
            handletextpad=0.4, labelspacing=0.3, borderpad=0.3, ncol=2, columnspacing=0.8,
        )
    )


def style_legend(legend: mpl.legend.Legend) -> mpl.legend.Legend:
    """Bold the legend title and give it an opaque backing so data cannot bleed through."""
    legend.get_title().set_fontsize(7.5)
    legend.get_title().set_fontweight("bold")
    legend.set_frame_on(True)
    frame = legend.get_frame()
    frame.set_facecolor("white")
    frame.set_edgecolor("none")
    frame.set_alpha(1.0)
    legend.set_zorder(5)
    return legend


def draw_group_panel(
    ax: plt.Axes,
    plot_df: pd.DataFrame,
    *,
    module_row: pd.Series,
    factor: str,
    factor_levels: list[str],
    color_by: str,
    color_map: dict[str, str],
    show_xticklabels: bool,
) -> None:
    module_id = str(module_row["module_id"])
    values_by_level = [
        plot_df.loc[plot_df[factor].astype(str) == level, module_id].dropna().to_numpy()
        for level in factor_levels
    ]
    positions = np.arange(1, len(factor_levels) + 1)

    ax.axhline(0.0, color="#CCCCCC", linewidth=0.6, zorder=0)
    boxes = ax.boxplot(
        values_by_level,
        positions=positions,
        widths=0.62,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#222222", linewidth=1.0),
        whiskerprops=dict(color="#9A9A9A", linewidth=0.7),
        capprops=dict(color="#9A9A9A", linewidth=0.7),
        boxprops=dict(linewidth=0.7),
        zorder=1,
    )
    for patch, level in zip(boxes["boxes"], factor_levels):
        patch.set_facecolor(lighten(level_color(plot_df, level, factor, color_by, color_map), 0.78))
        patch.set_edgecolor("#9A9A9A")

    rng = np.random.default_rng(0)
    for position, level, values in zip(positions, factor_levels, values_by_level):
        if values.size == 0:
            continue
        jitter = rng.uniform(-0.16, 0.16, size=values.size)
        ax.scatter(
            position + jitter,
            values,
            facecolor=level_color(plot_df, level, factor, color_by, color_map),
            s=13,
            alpha=0.95,
            linewidths=0.4,
            edgecolors=MARKER_EDGE,
            zorder=3,
        )

    # Reserve headroom so the three-line ANOVA annotation never overlaps a data point.
    finite = np.concatenate([v for v in values_by_level if v.size]) if any(v.size for v in values_by_level) else None
    if finite is not None and finite.size:
        low, high = float(np.min(finite)), float(np.max(finite))
        span = high - low if high > low else max(abs(high), 1.0)
        ax.set_ylim(low - 0.10 * span, high + 0.38 * span)

    ax.set_xticks(positions)
    ax.set_xlim(0.4, len(factor_levels) + 0.6)
    if show_xticklabels:
        ax.set_xticklabels([display_level(lv, factor) for lv in factor_levels], rotation=0)
        ax.set_xlabel(pretty_name(factor))
    else:
        ax.set_xticklabels([])
    ax.set_ylabel("Module score (a.u.)")
    ax.set_title(module_title(module_row), pad=4, loc="left", fontsize=8)
    ax.grid(True, axis="y", color="#EDEDED", linewidth=0.5)
    ax.set_axisbelow(True)

    ax.text(
        0.985,
        0.965,
        anova_annotation(module_row),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color="#333333",
    )


def add_confidence_ellipse(ax: plt.Axes, x: np.ndarray, y: np.ndarray, *, color: str, n_std_p: float = 0.95) -> None:
    """Draw the ``n_std_p`` confidence ellipse of a bivariate sample."""
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 3:
        return

    cov = np.cov(x, y)
    if not np.all(np.isfinite(cov)):
        return
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    if np.any(eigenvalues <= 0):
        return

    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    scale = float(np.sqrt(scipy_stats.chi2.ppf(n_std_p, df=2)))
    width, height = 2.0 * scale * np.sqrt(eigenvalues)
    angle = float(np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])))

    ax.add_patch(
        Ellipse(
            (float(np.mean(x)), float(np.mean(y))),
            width=width,
            height=height,
            angle=angle,
            facecolor=color,
            edgecolor=color,
            alpha=0.09,
            linewidth=0.8,
            linestyle=(0, (4, 2)),
            zorder=1,
        )
    )


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#444444",
        "axes.labelcolor": "#222222",
        "text.color": "#222222",
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        # Keep text as text so the figure stays editable in Illustrator/Inkscape.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def build_color_map(levels: list[str]) -> dict[str, str]:
    color_map: dict[str, str] = {}
    spare = list(FALLBACK_COLORS)
    for level in levels:
        if level in CONDITION_COLORS:
            color_map[level] = CONDITION_COLORS[level]
        else:
            color_map[level] = spare.pop(0) if spare else "#7F7F7F"
    return color_map


def level_color(
    plot_df: pd.DataFrame,
    level: str,
    factor: str,
    color_by: str,
    color_map: dict[str, str],
) -> str:
    """Colour a factor level by the condition its samples belong to."""
    if factor == color_by:
        return color_map.get(level, "#7F7F7F")
    sub = plot_df.loc[plot_df[factor].astype(str) == level, color_by].astype(str)
    if sub.empty:
        return "#7F7F7F"
    return color_map.get(sub.mode().iat[0], "#7F7F7F")


def order_by_reference(levels: list[str], reference: list[str]) -> list[str]:
    """Order ``levels`` by their position in ``reference``; unknown levels keep their order, last."""
    known = [level for level in reference if level in levels]
    return known + [level for level in levels if level not in known]


def ordered_levels(series: pd.Series) -> list[str]:
    values = pd.Series(series).dropna().unique().tolist()
    try:
        return [format_numeric(v) for v in sorted(values, key=float)]
    except (TypeError, ValueError):
        return sorted({str(v) for v in values})


def ordered_factor_levels(plot_df: pd.DataFrame, *, factor: str, color_by: str, marker_by: str) -> list[str]:
    """Order factor levels by condition, then by time point, so panels read left to right."""
    levels = sorted(plot_df[factor].dropna().astype(str).unique())
    if factor == color_by or color_by not in plot_df.columns:
        return order_by_reference(levels, CONDITION_ORDER)

    def sort_key(level: str) -> tuple[int, str, float]:
        sub = plot_df[plot_df[factor].astype(str) == level]
        condition = str(sub[color_by].mode().iat[0]) if not sub.empty else ""
        if marker_by in sub.columns and not sub.empty:
            time_value = pd.to_numeric(sub[marker_by], errors="coerce").min()
            time_value = float(time_value) if pd.notna(time_value) else np.inf
        else:
            time_value = np.inf
        # Manuscript order: control, SARS-CoV-2, B52-CoV; then by time within each.
        rank = CONDITION_ORDER.index(condition) if condition in CONDITION_ORDER else len(CONDITION_ORDER)
        return (rank, condition, time_value)

    return sorted(levels, key=sort_key)


def module_axis_label(row: pd.Series) -> str:
    module_id = str(row["module_id"])
    method = str(row.get("score_method", "pc1"))
    explained = pd.to_numeric(row.get("score_explained_variance_ratio"), errors="coerce")
    if method == "pc1" and pd.notna(explained):
        return f"{module_id} score (PC1, {explained * 100:.0f}% var.)"
    return f"{module_id} score ({method})"


def module_title(row: pd.Series) -> str:
    module_id = str(row["module_id"])
    size = int(row["module_size"]) if pd.notna(row.get("module_size")) else 0
    assays = str(row.get("assays_present", "")).replace("|", ", ")
    return f"{module_id}  ($n$ = {size} features; {assays})"


def anova_annotation(row: pd.Series) -> str:
    f_stat = pd.to_numeric(row.get("anova_F"), errors="coerce")
    df_b = pd.to_numeric(row.get("anova_df_between"), errors="coerce")
    df_w = pd.to_numeric(row.get("anova_df_within"), errors="coerce")
    p_value = pd.to_numeric(row.get("p_value"), errors="coerce")
    omega_sq = pd.to_numeric(row.get("omega_sq"), errors="coerce")

    parts = []
    if pd.notna(f_stat) and pd.notna(df_b) and pd.notna(df_w):
        parts.append(f"$F$({df_b:.0f}, {df_w:.0f}) = {f_stat:.1f}")
    elif pd.notna(f_stat):
        parts.append(f"$F$ = {f_stat:.1f}")
    if pd.notna(p_value):
        parts.append(f"$P$ = {format_p(p_value)}")
    if pd.notna(omega_sq):
        parts.append(f"$\\omega^2$ = {omega_sq:.2f}")
    return "\n".join(parts)


def format_p(p_value: float) -> str:
    if p_value <= 0:
        return "< 1e-300"
    if p_value < 1e-4:
        mantissa, exponent = f"{p_value:.1e}".split("e")
        return f"{mantissa} × 10$^{{{int(exponent)}}}$"
    return f"{p_value:.4f}".rstrip("0").rstrip(".")


def format_numeric(value: object) -> str:
    number = float(value)
    return str(int(number)) if number.is_integer() else str(number)


def display_level(level: str, column: str) -> str:
    """Render a level for the reader: virus names spelled out, codes left alone."""
    if column == "condition":
        return CONDITION_DISPLAY.get(level, level)
    return level


def format_level(level: str, column: str) -> str:
    return f"{level} h" if column == "time_hours" else display_level(level, column)


def pretty_name(column: str) -> str:
    return {
        "time_hours": "Time (h)",
        "group_label": "Group",
        "condition": "Condition",
    }.get(column, column.replace("_", " ").capitalize())


def lighten(color: str, amount: float) -> tuple[float, float, float]:
    """Blend ``color`` toward white by ``amount`` in [0, 1]."""
    r, g, b = mpl.colors.to_rgb(color)
    return (r + (1.0 - r) * amount, g + (1.0 - g) * amount, b + (1.0 - b) * amount)


if __name__ == "__main__":
    main()
