"""Publication figure for the module-association permutation null.

Draws the null distribution produced by ``analysis/permutation_null.py`` against
the observed statistic, one panel per calibrated statistic. Because the null and
the observation are separated by a wide empty range, each panel uses a broken
x-axis: the left segment resolves the null histogram, the right segment carries
the observation, and the gap between them is the result.

Example
-------
    python analysis/plot_permutation_null.py \\
      --network-dir out/analysis/P_pre5_p_release_v1/stats/network_analysis/\\
P__MP__MN__LP__LN_group_label_spearman_top30_deiso
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.plot_top_2_modules import PANEL_LETTER_KW, apply_style, format_p  # noqa: E402


NULL_FILL = "#9FB2BA"
NULL_EDGE = "#6C818A"
OBSERVED = "#C4560B"
REFERENCE = "#4D5D66"

PANEL_TITLES = {
    "max_F": "Best module in each run",
    "F_at_rank_10": "10th-ranked module in each run",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the permutation null distribution against the observed module statistics."
    )
    parser.add_argument(
        "--network-dir",
        required=True,
        type=Path,
        help="A network_analysis.py output directory that has been run through permutation_null.py.",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=None,
        help="Output path without extension (default: <network-dir>/modules/plots/permutation_null).",
    )
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--figsize",
        nargs=2,
        type=float,
        default=[7.2, 4.6],
        help="Figure width and height in inches (default: 7.2 4.6).",
    )
    parser.add_argument("--bin-width", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    network_dir = args.network_dir.resolve()
    null_dir = network_dir / "modules" / "permutation_null"

    draws_path = null_dir / "permutation_null_draws.csv"
    summary_path = null_dir / "permutation_null_summary.csv"
    for path in (draws_path, summary_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Expected permutation output not found: {path}. Run analysis/permutation_null.py first."
            )

    draws = pd.read_csv(draws_path)
    summary = pd.read_csv(summary_path)

    statistics = [s for s in summary["statistic"].astype(str) if s in draws.columns]
    if not statistics:
        raise ValueError("No statistic in the summary matched a column in the draws file.")

    output_stem = args.output_stem or (network_dir / "modules" / "plots" / "permutation_null")
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    fig = draw_figure(draws, summary=summary, statistics=statistics, figsize=tuple(args.figsize), bin_width=args.bin_width)

    written: list[Path] = []
    for fmt in args.formats:
        path = output_stem.with_suffix(f".{fmt}")
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
        written.append(path)
    plt.close(fig)

    for path in written:
        print(f"Wrote figure -> {path}")


def draw_figure(
    draws: pd.DataFrame,
    *,
    summary: pd.DataFrame,
    statistics: list[str],
    figsize: tuple[float, float],
    bin_width: float,
) -> plt.Figure:
    apply_style()

    n_rows = len(statistics)
    fig = plt.figure(figsize=figsize)
    grid = fig.add_gridspec(n_rows, 2, width_ratios=[4.0, 1.0], wspace=0.06, hspace=0.55)

    for row, statistic in enumerate(statistics):
        stats_row = summary.loc[summary["statistic"].astype(str) == statistic].iloc[0]
        values = pd.to_numeric(draws[statistic], errors="coerce").dropna().to_numpy()
        ax_null = fig.add_subplot(grid[row, 0])
        ax_obs = fig.add_subplot(grid[row, 1], sharey=ax_null)

        draw_panel(
            ax_null,
            ax_obs,
            values=values,
            observed=float(stats_row["observed"]),
            null_p95=float(stats_row["null_p95"]),
            null_median=float(stats_row["null_median"]),
            n_ge=int(stats_row["n_null_ge_observed"]),
            n_perm=int(stats_row["n_permutations"]),
            empirical_p=float(stats_row["empirical_p"]),
            title=PANEL_TITLES.get(statistic, statistic),
            bin_width=bin_width,
            show_xlabel=(row == n_rows - 1),
        )

        ax_null.text(-0.075, 1.06, "ab"[row], transform=ax_null.transAxes, **PANEL_LETTER_KW)

    return fig


def draw_panel(
    ax_null: plt.Axes,
    ax_obs: plt.Axes,
    *,
    values: np.ndarray,
    observed: float,
    null_p95: float,
    null_median: float,
    n_ge: int,
    n_perm: int,
    empirical_p: float,
    title: str,
    bin_width: float,
    show_xlabel: bool,
) -> None:
    null_max = float(np.max(values))
    right_edge = (np.floor(null_max / bin_width) + 2) * bin_width
    bins = np.arange(0.0, right_edge + bin_width, bin_width)

    counts, _ = np.histogram(values, bins=bins)
    ax_null.hist(values, bins=bins, color=NULL_FILL, edgecolor=NULL_EDGE, linewidth=0.5, zorder=2)

    # Headroom for the in-panel labels, which would otherwise sit on the tallest bar.
    ax_null.set_ylim(0.0, float(counts.max()) * 1.22)

    ax_null.axvline(null_median, color=REFERENCE, linewidth=0.9, linestyle=(0, (5, 2)), zorder=3)
    ax_null.axvline(null_p95, color=REFERENCE, linewidth=0.9, linestyle=(0, (1.5, 1.5)), zorder=3)

    top = ax_null.get_ylim()[1]
    ax_null.text(null_median, top * 0.985, " median", fontsize=6.5, color=REFERENCE, ha="left", va="top")
    ax_null.text(null_p95, top * 0.985, " 95th", fontsize=6.5, color=REFERENCE, ha="left", va="top")

    # Right segment: the observation, on its own scale.
    pad = max(bin_width * 2.0, observed * 0.035)
    ax_obs.axvline(observed, color=OBSERVED, linewidth=2.0, zorder=3)
    ax_obs.set_xlim(observed - pad, observed + pad)
    ax_obs.set_xticks([observed])
    ax_obs.set_xticklabels([f"{observed:.1f}"])
    ax_obs.tick_params(axis="y", length=0, labelleft=False)
    ax_obs.spines["left"].set_visible(False)
    ax_obs.text(
        observed,
        ax_null.get_ylim()[1] * 0.88,
        "observed",
        fontsize=7,
        color=OBSERVED,
        ha="center",
        va="top",
        fontweight="600",
    )

    ax_null.set_xlim(0.0, right_edge)
    ax_null.set_ylabel("Permutations")
    ax_null.set_title(title, loc="left", pad=5, fontsize=8.5)
    ax_null.grid(True, axis="y", color="#EDEDED", linewidth=0.5)
    ax_null.set_axisbelow(True)

    if show_xlabel:
        ax_null.set_xlabel("ANOVA $F$ of module score on condition×time group", loc="left")

    # The null is right-skewed and F is bounded below by 0, so the left of the
    # panel is reliably empty - put the summary there rather than over the tail.
    ax_null.text(
        0.015,
        0.96,
        f"{n_ge} / {n_perm} permutations $\\geq$ observed\n$P$ = {format_p(empirical_p)}",
        transform=ax_null.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        color="#333333",
    )

    add_axis_break(ax_null, ax_obs)


def add_axis_break(ax_left: plt.Axes, ax_right: plt.Axes) -> None:
    """Diagonal marks showing the x-axis is discontinuous between the two panels."""
    kwargs = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=5, linestyle="none",
                  color="#444444", mec="#444444", mew=0.9, clip_on=False)
    ax_left.plot([1, 1], [0, 1], transform=ax_left.transAxes, **kwargs)
    ax_right.plot([0, 0], [0, 1], transform=ax_right.transAxes, **kwargs)


if __name__ == "__main__":
    main()
