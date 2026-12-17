"""Figures for the notebook, kept here so the notebook stays readable."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

# Colors: two validated categorical slots and neutral text inks.
TREATED_COLOR = "#257de0"
CONTROL_COLOR = "#f47230"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e5e5e5"


def _tidy(ax):
    """Light grid, no top or right frame, muted tick labels."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_MUTED)
    ax.tick_params(colors=TEXT_MUTED, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_outcome_by_treatment(data, outcome="Y", treatment="Z"):
    """Distribution of the outcome for treated and control students."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bins = np.linspace(data[outcome].min(), data[outcome].max(), 50)
    groups = [(0, "Control", CONTROL_COLOR), (1, "Treated", TREATED_COLOR)]
    for value, label, color in groups:
        values = data.loc[data[treatment] == value, outcome]
        ax.hist(values, bins=bins, density=True, histtype="step", lw=2, color=color)
        ax.axvline(values.mean(), color=color, lw=1.2, ls="--")
        ax.plot([], [], color=color, lw=2, label=f"{label} (mean {values.mean():.2f})")
    ax.set_xlabel("Achievement after the intervention (Y)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, labelcolor=TEXT)
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_by_level(table, xlabel):
    """Two panels: share treated and mean outcome at each level of a variable.

    ``table`` is the output of ``describe.gap_within_levels`` without the
    ``All`` row.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
    levels = table.index.astype(str)

    left.bar(levels, table["share_treated"], color=TREATED_COLOR, width=0.6)
    left.set_ylabel("Share treated")
    left.set_ylim(0, 0.45)
    left.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    left.set_title("Who is treated", loc="left", color=TEXT)

    right.plot(levels, table["mean_outcome"], color=TEXT_MUTED, lw=2, marker="o")
    right.set_ylabel("Mean of Y")
    right.set_title("Outcome", loc="left", color=TEXT)

    for ax in (left, right):
        ax.set_xlabel(xlabel)
        _tidy(ax)
    # Student counts under each bar, so small groups are not over-read.
    for x, (share, n) in enumerate(zip(table["share_treated"], table["students"])):
        left.annotate(
            f"n={n:,}",
            (x, share),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color=TEXT_MUTED,
        )
    fig.tight_layout()
    return fig


def plot_standardized_differences(table, threshold=0.1):
    """Dot plot of standardized differences, one row per covariate."""
    ordered = table.sort_values("std_diff")
    fig, ax = plt.subplots(figsize=(6, 7))
    y = np.arange(len(ordered))
    for edge in (-threshold, threshold):
        ax.axvline(edge, color=TEXT_MUTED, lw=1, ls="--")
    ax.axvline(0, color=TEXT_MUTED, lw=0.8)
    limit = max(1.5 * threshold, ordered["std_diff"].abs().max() * 1.15)
    ax.set_xlim(-limit, limit)
    ax.hlines(y, 0, ordered["std_diff"], color=TREATED_COLOR, lw=1)
    ax.plot(ordered["std_diff"], y, "o", color=TREATED_COLOR, ms=5)
    ax.set_yticks(y, ordered.index)
    ax.set_xlabel("Standardized difference (treated minus control)")
    ax.text(
        threshold,
        len(ordered) - 0.3,
        f" ±{threshold}",
        color=TEXT_MUTED,
        fontsize=8,
        va="bottom",
    )
    _tidy(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    return fig


def plot_school_gaps(schools):
    """Raw treated-minus-control gap in each school against school size."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.scatter(
        schools["students"],
        schools["gap"],
        s=36,
        color=TREATED_COLOR,
        edgecolor="white",
        linewidth=1,
    )
    ax.axhline(0, color=TEXT_MUTED, lw=0.8)
    average = schools["gap"].mean()
    ax.axhline(
        average,
        color=TEXT_MUTED,
        lw=1,
        ls="--",
        label=f"Average across schools, equal weight ({average:.2f})",
    )
    ax.legend(frameon=False, labelcolor=TEXT, loc="upper right")
    ax.set_xlabel("Students in the school")
    ax.set_ylabel("Raw gap in Y (treated minus control)")
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_propensity_by_level(propensity, levels, xlabel):
    """Figure 1: estimated propensity scores at each level of a variable."""
    frame = pd.DataFrame({"p": np.asarray(propensity), "level": np.asarray(levels)})
    order = sorted(frame["level"].unique())
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.boxplot(
        [frame.loc[frame["level"] == k, "p"] for k in order],
        positions=range(len(order)),
        widths=0.5,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "white", "edgecolor": TREATED_COLOR, "linewidth": 1.5},
        medianprops={"color": TREATED_COLOR, "linewidth": 2},
        whiskerprops={"color": TEXT_MUTED},
        capprops={"color": TEXT_MUTED},
    )
    ax.set_xticks(range(len(order)), [str(k) for k in order])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Estimated propensity score")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_effect_histogram(tau_hat, average):
    """Figure 2: histogram of the out-of-bag effect predictions."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(tau_hat, bins=50, color=TREATED_COLOR, edgecolor="white", linewidth=0.5)
    ax.axvline(average, color=TEXT, lw=1.2, ls="--")
    ax.annotate(
        f"average effect {average:.3f}",
        (average, ax.get_ylim()[1]),
        xytext=(4, -12),
        textcoords="offset points",
        fontsize=8,
        color=TEXT,
    )
    ax.set_xlabel("Predicted treatment effect (out of bag)")
    ax.set_ylabel("Students")
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_effect_against(tau_hat, variable, xlabel, threshold=None):
    """Figure 3a: each student's predicted effect against a school variable.

    ``threshold`` marks where the true effect steps, if given.
    """
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.scatter(variable, tau_hat, s=6, color=TREATED_COLOR, alpha=0.25, linewidth=0)
    if threshold is not None:
        ax.axvline(threshold, color=TEXT_MUTED, lw=1, ls="--")
        ax.annotate(
            "true effect steps here",
            (threshold, ax.get_ylim()[1]),
            xytext=(4, -12),
            textcoords="offset points",
            fontsize=8,
            color=TEXT_MUTED,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Predicted treatment effect")
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_school_predictions(forest_prediction, school_mean_tau_hat):
    """Figure 3b: school-level forest predictions vs school mean predictions."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(
        school_mean_tau_hat,
        forest_prediction,
        s=36,
        color=TREATED_COLOR,
        edgecolor="white",
        linewidth=1,
    )
    low = min(np.min(forest_prediction), np.min(school_mean_tau_hat))
    high = max(np.max(forest_prediction), np.max(school_mean_tau_hat))
    ax.plot([low, high], [low, high], color=TEXT_MUTED, lw=1, ls="--")
    ax.annotate(
        "equal",
        (high, high),
        xytext=(-4, -12),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=TEXT_MUTED,
    )
    ax.set_xlabel("School average of the causal forest predictions")
    ax.set_ylabel("School-level regression forest prediction")
    _tidy(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    return fig


def plot_effect_histograms(main, alternative, main_label, alternative_label):
    """Figure 4a: two distributions of predicted effects on the same axes."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    low = min(np.min(main), np.min(alternative))
    high = max(np.max(main), np.max(alternative))
    bins = np.linspace(low, high, 60)
    for values, label, color in [
        (alternative, alternative_label, CONTROL_COLOR),
        (main, main_label, TREATED_COLOR),
    ]:
        ax.hist(values, bins=bins, histtype="step", lw=2, color=color)
        ax.plot([], [], color=color, lw=2, label=f"{label} (SD {np.std(values):.3f})")
    ax.set_xlabel("Predicted treatment effect (out of bag)")
    ax.set_ylabel("Students")
    ax.legend(frameon=False, labelcolor=TEXT)
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_student_vs_school(student_prediction, school_prediction):
    """Figure 4b: per-student predictions against their school's prediction.

    Each vertical stripe is one school: the spread within a stripe is how much
    the student-level forest's predictions vary inside that school.
    """
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(
        school_prediction,
        student_prediction,
        s=5,
        color=CONTROL_COLOR,
        alpha=0.2,
        linewidth=0,
    )
    # Keep the x-axis to the school predictions' own range, so the schools
    # are not squeezed together; the dashed line marks where the two agree.
    pad = 0.1 * (np.max(school_prediction) - np.min(school_prediction))
    low, high = np.min(school_prediction) - pad, np.max(school_prediction) + pad
    ax.set_xlim(low, high)
    ax.plot([low, high], [low, high], color=TEXT_MUTED, lw=1, ls="--")
    ax.set_xlabel("School-level regression forest prediction (Section 4.5)")
    ax.set_ylabel("Student prediction, forest without clustering")
    _tidy(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    return fig


def plot_prediction_comparison(x, y, xlabel, ylabel, size=36, alpha=1.0):
    """Scatter of two sets of predictions with a dashed line where they agree."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(
        x, y, s=size, color=TREATED_COLOR, edgecolor="white", linewidth=1, alpha=alpha
    )
    low = min(np.min(x), np.min(y))
    high = max(np.max(x), np.max(y))
    ax.plot([low, high], [low, high], color=TEXT_MUTED, lw=1, ls="--")
    ax.annotate(
        "equal",
        (high, high),
        xytext=(-4, -12),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=TEXT_MUTED,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _tidy(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    return fig


def plot_category_effects(table, current, forced):
    """Section 6 figure: effect by C1 category under two codings and the truth.

    ``table`` is the output of ``extend.category_table``; ``current`` and
    ``forced`` name its columns for the two codings shown. The grey bars are
    the 95% intervals from the doubly robust scores; for the rarest categories
    they run past the edge of the plot, which is cut at -0.05 and 0.55 so the
    dots stay readable.
    """
    ordered = table.sort_values("share of students")
    y = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.hlines(
        y,
        ordered["scores: estimate"] - ordered["scores: 95% CI ±"],
        ordered["scores: estimate"] + ordered["scores: 95% CI ±"],
        color=GRID,
        lw=4,
        label="95% interval from the scores",
    )
    ax.scatter(ordered[current], y, s=40, color=CONTROL_COLOR, zorder=3, label=current)
    ax.scatter(ordered[forced], y, s=40, color=TREATED_COLOR, zorder=3, label=forced)
    ax.scatter(
        ordered["truth"],
        y,
        s=60,
        marker="D",
        facecolor="white",
        edgecolor=TEXT,
        linewidth=1.5,
        zorder=4,
        label="true effect",
    )
    labels = [
        f"C1 = {int(c)} ({share:.1%})"
        for c, share in ordered["share of students"].items()
    ]
    ax.set_yticks(y, labels)
    ax.set_xlabel("Average treatment effect in the category")
    ax.set_xlim(-0.05, 0.55)
    fig.legend(
        frameon=False,
        labelcolor=TEXT,
        loc="upper center",
        ncol=2,
        fontsize=8,
        bbox_to_anchor=(0.55, 1.0),
    )
    _tidy(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig
