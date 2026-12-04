"""Standalone publication panels, one figure per file.

Produces the individually-sized panels used in the manuscript, rather than the
faceted overview drawn by ``analysis/plot_top_2_modules.py``:

Multi-omic module analysis (from a network_analysis.py run)
    fig_module_pc_scatter          scores of the top two modules against each other
    fig_module_<id>_box            each module's scores across the condition x time groups

Six-hour-window signals (the three recurring shapes, A / B / C)
    fig_signal_<key>_<module>      representative module's time course per condition

Also writes ``fig_legend``, a standalone key for assembling the panels into a
multi-panel figure without repeating the legend on every one.

Palette, condition display names and marker shapes are imported from
``analysis.plot_top_2_modules`` so these panels cannot drift from the faceted
figure.

Example
-------
    python analysis/plot_paper_figures.py \
      --network-dir out/analysis/P_pre5_p_release_v1/stats/network_analysis/\
P__MP__MN__LP__LN_group_label_spearman_top30_deiso \
      --out-dir out/figures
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

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.export_top_modules import rank_modules  # noqa: E402
from analysis.plot_top_2_modules import (  # noqa: E402
    CONDITION_COLORS,
    CONDITION_DISPLAY,
    CONDITION_ORDER,
    MARKER_EDGE,
    TIME_MARKERS,
)
from analysis.stats import merge_control_labels  # noqa: E402


# The three recurring shapes named in the six-hour-window brief, with the
# representative module each one was illustrated by.
SIGNALS = [
    ("A", "S6__M20", "Both viruses swing at 6 h"),
    ("B", "B6__M30", "B52-CoV spikes early, SARS-CoV-2 does not"),
    ("C", "S48__M25", "SARS-CoV-2 collapses at 6 h alone"),
]

TIME_ORDER = [1, 6, 24, 48]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw individually-sized publication panels for the module and signal analyses."
    )
    parser.add_argument(
        "--network-dir",
        required=True,
        type=Path,
        help="A network_analysis.py output directory holding modules/scores/module_scores_long.csv.",
    )
    parser.add_argument(
        "--factor",
        default="group_label",
        help="Factor the modules were ranked on (default: group_label).",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("out/figures"))
    parser.add_argument(
        "--base-font",
        type=float,
        default=20.0,
        help=(
            "Base font size in points (default: 20). Axis titles use this; tick labels and "
            "legend entries are scaled to 0.8x, as ggplot's base_size does."
        ),
    )
    parser.add_argument("--scatter-size", nargs=2, type=float, default=[4.0, 4.0])
    parser.add_argument("--box-size", nargs=2, type=float, default=[4.0, 2.0])
    parser.add_argument("--signal-size", nargs=2, type=float, default=[8.0, 4.0])
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"])
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--rotate-group-labels",
        type=float,
        default=45.0,
        help="Degrees to rotate the group tick labels on the boxplots (default: 0).",
    )
    parser.add_argument(
        "--scatter-legend",
        action="store_true",
        help="Draw the condition/time key inside the scatter panel as well as standalone.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    network_dir = args.network_dir.resolve()
    modules_dir = network_dir / "modules"
    scores_path = modules_dir / "scores" / "module_scores_long.csv"
    assoc_path = modules_dir / "module_score_associations.csv"
    for path in (scores_path, assoc_path):
        if not path.exists():
            raise FileNotFoundError(f"Expected module output not found: {path}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_style(args.base_font)

    scores_long = pd.read_csv(scores_path)
    scores_long["module_id"] = scores_long["module_id"].astype(str)
    ranked = rank_modules(pd.read_csv(assoc_path), factor=args.factor)
    top2 = ranked.head(2).reset_index(drop=True)

    written: list[Path] = []

    # --- module analysis -------------------------------------------------
    wide = module_score_frame(scores_long, top2["module_id"].astype(str).tolist(), factor=args.factor)

    fig = draw_scatter(wide, top2=top2, figsize=tuple(args.scatter_size),
                       base=args.base_font, show_legend=args.scatter_legend)
    written += save(fig, out_dir / "fig_module_pc_scatter", args)

    group_levels = ordered_group_levels(wide, factor=args.factor)
    for _, row in top2.iterrows():
        fig = draw_box(wide, module_row=row, factor=args.factor, group_levels=group_levels,
                       figsize=tuple(args.box_size), base=args.base_font,
                       rotate=args.rotate_group_labels)
        written += save(fig, out_dir / f"fig_module_{row['module_id']}_box", args)

    # --- six-hour-window signals -----------------------------------------
    for key, module_id, title in SIGNALS:
        if module_id not in set(scores_long["module_id"]):
            print(f"Warning: signal {key} module {module_id} not in this run; skipped.", file=sys.stderr)
            continue
        fig = draw_signal(scores_long, module_id=module_id, key=key, title=title,
                          figsize=tuple(args.signal_size), base=args.base_font)
        written += save(fig, out_dir / f"fig_signal_{key}_{module_id}", args)

    # --- shared key -------------------------------------------------------
    fig = draw_legend(scores_long, base=args.base_font)
    written += save(fig, out_dir / "fig_legend", args)

    print(f"Wrote {len(written)} files to {out_dir}:")
    for path in written:
        print(f"  {path.name}")


# ---------------------------------------------------------------- data prep


def module_score_frame(scores_long: pd.DataFrame, module_ids: list[str], *, factor: str) -> pd.DataFrame:
    """One row per sample, one column per requested module."""
    subset = scores_long[scores_long["module_id"].isin(module_ids)].copy()
    meta_cols = [c for c in subset.columns if c not in {
        "module_id", "module_score", "module_size", "assays_present",
        "score_method", "score_explained_variance_ratio", "network_group",
    }]
    metadata = subset[meta_cols].drop_duplicates(subset=["sample_id"]).set_index("sample_id")
    wide = subset.pivot_table(index="sample_id", columns="module_id", values="module_score", aggfunc="first")
    out = metadata.join(wide[module_ids]).reset_index()
    # Mirror the ANOVA, which merges C1/C6/C24/C48 into one control level.
    out[factor] = merge_control_labels(out[factor], label_col=factor).astype(str)
    return out.dropna(subset=module_ids).reset_index(drop=True)


def ordered_group_levels(df: pd.DataFrame, *, factor: str) -> list[str]:
    """Manuscript order: control, then SARS-CoV-2, then B52-CoV; by time within each."""
    levels = df[factor].astype(str).unique().tolist()

    def key(level: str) -> tuple[int, float]:
        sub = df[df[factor].astype(str) == level]
        condition = str(sub["condition"].mode().iat[0]) if not sub.empty else ""
        rank = CONDITION_ORDER.index(condition) if condition in CONDITION_ORDER else len(CONDITION_ORDER)
        time = pd.to_numeric(sub["time_hours"], errors="coerce").min()
        return (rank, float(time) if pd.notna(time) else np.inf)

    return sorted(levels, key=key)


def condition_levels(df: pd.DataFrame) -> list[str]:
    present = set(df["condition"].astype(str))
    return [c for c in CONDITION_ORDER if c in present]


# ------------------------------------------------------------------ panels


def draw_scatter(
    wide: pd.DataFrame,
    *,
    top2: pd.DataFrame,
    figsize: tuple[float, float],
    base: float,
    show_legend: bool,
) -> plt.Figure:
    x_id, y_id = top2["module_id"].astype(str).tolist()
    times = sorted(pd.to_numeric(wide["time_hours"], errors="coerce").dropna().unique())
    marker_map = {t: TIME_MARKERS[i % len(TIME_MARKERS)] for i, t in enumerate(times)}

    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(0.0, color="#CCCCCC", linewidth=0.8, zorder=0)
    ax.axvline(0.0, color="#CCCCCC", linewidth=0.8, zorder=0)

    for condition in condition_levels(wide):
        for time in times:
            sub = wide[(wide["condition"].astype(str) == condition) & (wide["time_hours"] == time)]
            if sub.empty:
                continue
            ax.scatter(sub[x_id], sub[y_id], facecolor=CONDITION_COLORS[condition],
                       marker=marker_map[time], s=70, alpha=0.95, linewidths=0.7,
                       edgecolors=MARKER_EDGE, zorder=3)

    ax.set_xlabel(axis_label(top2.iloc[0]), fontsize=base)
    ax.set_ylabel(axis_label(top2.iloc[1]), fontsize=base)
    ax.grid(True, color="#EDEDED", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.margins(0.10)

    if show_legend:
        handles = condition_handles() + time_handles(times, marker_map)
        ax.legend(handles=handles, fontsize=base * 0.6, loc="best",
                  frameon=True, framealpha=1.0, edgecolor="none",
                  handletextpad=0.4, labelspacing=0.25, borderpad=0.3)

    fig.tight_layout()
    return fig


def draw_box(
    wide: pd.DataFrame,
    *,
    module_row: pd.Series,
    factor: str,
    group_levels: list[str],
    figsize: tuple[float, float],
    base: float,
    rotate: float,
) -> plt.Figure:
    module_id = str(module_row["module_id"])
    values = [wide.loc[wide[factor].astype(str) == lv, module_id].dropna().to_numpy() for lv in group_levels]
    positions = np.arange(1, len(group_levels) + 1)

    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(0.0, color="#CCCCCC", linewidth=0.8, zorder=0)

    boxes = ax.boxplot(values, positions=positions, widths=0.66, patch_artist=True,
                       showfliers=False,
                       medianprops=dict(color="#1A1A1A", linewidth=1.2),
                       whiskerprops=dict(color="#8A8A8A", linewidth=0.9),
                       capprops=dict(color="#8A8A8A", linewidth=0.9),
                       boxprops=dict(linewidth=0.9), zorder=1)
    for patch, level in zip(boxes["boxes"], group_levels):
        patch.set_facecolor(lighten(group_condition_color(wide, level, factor), 0.72))
        patch.set_edgecolor("#8A8A8A")

    rng = np.random.default_rng(0)
    for pos, level, vals in zip(positions, group_levels, values):
        if vals.size == 0:
            continue
        ax.scatter(pos + rng.uniform(-0.17, 0.17, vals.size), vals,
                   facecolor=group_condition_color(wide, level, factor), s=15,
                   alpha=0.95, linewidths=0.45, edgecolors=MARKER_EDGE, zorder=3)

    ax.set_xticks(positions)
    ax.set_xticklabels(group_levels, rotation=rotate,
                       ha="right" if rotate else "center", fontsize=base * 0.8)
    ax.set_xlim(0.4, len(group_levels) + 0.6)
    # The module id doubles as the y label: at 2 in tall a separate title would
    # cost about a fifth of the panel to say the same thing.
    ax.set_ylabel(module_id, fontsize=base)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
    ax.grid(True, axis="y", color="#EDEDED", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def draw_signal(
    scores_long: pd.DataFrame,
    *,
    module_id: str,
    key: str,
    title: str,
    figsize: tuple[float, float],
    base: float,
) -> plt.Figure:
    sub = scores_long[scores_long["module_id"] == module_id].copy()
    sub["time_hours"] = pd.to_numeric(sub["time_hours"], errors="coerce")

    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(0.0, color="#B8B8B8", linewidth=1.0, linestyle=(0, (4, 3)), zorder=0)

    x = np.arange(len(TIME_ORDER))
    for condition in condition_levels(sub):
        means, sems = [], []
        for time in TIME_ORDER:
            vals = sub.loc[(sub["condition"].astype(str) == condition) & (sub["time_hours"] == time),
                           "module_score"].dropna().to_numpy()
            means.append(vals.mean() if vals.size else np.nan)
            sems.append(vals.std(ddof=1) / np.sqrt(vals.size) if vals.size > 1 else 0.0)
        color = CONDITION_COLORS[condition]
        ax.errorbar(x, means, yerr=sems, color=color, linewidth=2.4, marker="o",
                    markersize=9, markerfacecolor=color, markeredgecolor=MARKER_EDGE,
                    markeredgewidth=0.8, capsize=4, capthick=1.4, elinewidth=1.4,
                    label=CONDITION_DISPLAY.get(condition, condition), zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in TIME_ORDER], fontsize=base * 0.8)
    ax.set_xlim(-0.25, len(TIME_ORDER) - 0.75)
    ax.set_xlabel("Time (h)", fontsize=base)
    ax.set_ylabel("Module score", fontsize=base)
    ax.set_title(f"Signal {key} — {title}   ({module_id})", fontsize=base * 0.9, pad=8)
    ax.grid(True, axis="y", color="#EDEDED", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=base * 0.75, loc="best", frameon=True, framealpha=1.0,
              edgecolor="none", handletextpad=0.6, labelspacing=0.3)
    fig.tight_layout()
    return fig


def draw_legend(scores_long: pd.DataFrame, *, base: float) -> plt.Figure:
    """A standalone key, for multi-panel assemblies that show it once."""
    times = sorted(pd.to_numeric(scores_long["time_hours"], errors="coerce").dropna().unique())
    marker_map = {t: TIME_MARKERS[i % len(TIME_MARKERS)] for i, t in enumerate(times)}

    conditions = condition_handles()
    times_h = time_handles(times, marker_map)

    # Matplotlib fills legend columns top-to-bottom, so an uneven split would run
    # the first time point on under the conditions. Pad the shorter block with a
    # blank entry to keep one concept per column.
    rows = max(len(conditions), len(times_h))
    blank = lambda: Line2D([], [], linestyle="none", marker="none", label=" ")
    conditions += [blank() for _ in range(rows - len(conditions))]
    times_h += [blank() for _ in range(rows - len(times_h))]

    fig, ax = plt.subplots(figsize=(4.4, 1.8))
    ax.axis("off")
    ax.legend(handles=conditions + times_h, loc="center", ncol=2, fontsize=base * 0.8,
              frameon=False, handletextpad=0.5, labelspacing=0.4, columnspacing=1.2)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------- helpers


def condition_handles() -> list[Line2D]:
    return [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=CONDITION_COLORS[c],
               markeredgecolor=MARKER_EDGE, markeredgewidth=0.7, markersize=9,
               label=CONDITION_DISPLAY.get(c, c))
        for c in CONDITION_ORDER
    ]


def time_handles(times: list[float], marker_map: dict) -> list[Line2D]:
    return [
        Line2D([], [], marker=marker_map[t], linestyle="none", markerfacecolor="white",
               markeredgecolor="#444444", markeredgewidth=1.1, markersize=9,
               label=f"{format_time(t)} h")
        for t in times
    ]


def group_condition_color(wide: pd.DataFrame, level: str, factor: str) -> str:
    sub = wide.loc[wide[factor].astype(str) == level, "condition"].astype(str)
    if sub.empty:
        return "#7F7F7F"
    return CONDITION_COLORS.get(sub.mode().iat[0], "#7F7F7F")


def axis_label(row: pd.Series) -> str:
    return str(row["module_id"])


def format_time(value: float) -> str:
    number = float(value)
    return str(int(number)) if number.is_integer() else str(number)


def lighten(color: str, amount: float) -> tuple[float, float, float]:
    r, g, b = mpl.colors.to_rgb(color)
    return (r + (1.0 - r) * amount, g + (1.0 - g) * amount, b + (1.0 - b) * amount)


def apply_style(base: float) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": base * 0.8,
        "axes.labelsize": base,
        "axes.titlesize": base,
        "xtick.labelsize": base * 0.8,
        "ytick.labelsize": base * 0.8,
        "legend.fontsize": base * 0.8,
        "axes.linewidth": 1.0,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#111111",
        "text.color": "#111111",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        # Keep text editable in Illustrator / Inkscape.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def save(fig: plt.Figure, stem: Path, args: argparse.Namespace) -> list[Path]:
    paths = []
    for fmt in args.formats:
        path = stem.with_suffix(f".{fmt}")
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


if __name__ == "__main__":
    main()
