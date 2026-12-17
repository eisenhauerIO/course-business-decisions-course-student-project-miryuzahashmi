"""Descriptive tables for Section 2: the treatment, the outcome and the schools.

Nothing here estimates a causal effect. These are raw comparisons, used to
show what the causal forest later has to deal with.
"""

import numpy as np
import pandas as pd

from auxiliary.data import CLUSTER, OUTCOME, TREATMENT


def outcome_by_treatment(data):
    """Mean, standard deviation and count of the outcome in each group.

    Returns
    -------
    pandas.DataFrame
        One row for control, one for treated, and one for the difference
        (treated minus control) in the ``mean`` column.
    """
    table = data.groupby(TREATMENT)[OUTCOME].agg(["mean", "std", "count"])
    table.index = table.index.map({0: "Control", 1: "Treated"})
    table.loc["Difference"] = [
        table.loc["Treated", "mean"] - table.loc["Control", "mean"],
        np.nan,
        np.nan,
    ]
    table["count"] = table["count"].astype("Int64")
    return table


def standardized_differences(covariates, treatment):
    """Covariate means by group and the standardized mean difference.

    The standardized difference is the gap in means divided by the square root
    of the average of the two group variances (Imbens and Rubin, 2015, Ch. 14). It is
    unit-free, so covariates on different scales can be compared. Values above
    0.1 in absolute size are commonly read as a noticeable imbalance.

    Parameters
    ----------
    covariates : pandas.DataFrame
        One row per student, as returned by ``make_covariates``.
    treatment : pandas.Series
        The 0/1 treatment, aligned with ``covariates``.

    Returns
    -------
    pandas.DataFrame
        One row per covariate, sorted by the absolute standardized difference.
    """
    treated = covariates[treatment == 1]
    control = covariates[treatment == 0]
    pooled_sd = np.sqrt((treated.var() + control.var()) / 2)
    table = pd.DataFrame(
        {
            "mean_treated": treated.mean(),
            "mean_control": control.mean(),
            "std_diff": (treated.mean() - control.mean()) / pooled_sd,
        }
    )
    return table.sort_values("std_diff", key=abs, ascending=False)


def gap_within_levels(data, by):
    """Treated-minus-control outcome gap within each level of one variable.

    The overall row averages the level-specific gaps, weighting each level by
    its share of students. If treated students are concentrated in levels with
    higher outcomes, this weighted gap is smaller than the raw gap.

    Returns
    -------
    pandas.DataFrame
        One row per level with the number of students, the share treated, the
        mean outcome and the outcome gap; plus an ``All`` row.
    """
    grouped = data.groupby(by)
    means = data.groupby([by, TREATMENT])[OUTCOME].mean().unstack(TREATMENT)
    table = pd.DataFrame(
        {
            "students": grouped.size(),
            "share_treated": grouped[TREATMENT].mean(),
            "mean_outcome": grouped[OUTCOME].mean(),
            "gap": means[1] - means[0],
        }
    )
    weights = table["students"] / table["students"].sum()
    table.loc["All"] = [
        table["students"].sum(),
        data[TREATMENT].mean(),
        data[OUTCOME].mean(),
        (table["gap"] * weights).sum(),
    ]
    table["students"] = table["students"].astype(int)
    return table


def school_summary(data):
    """One row per school: size, share treated and the raw outcome gap."""
    grouped = data.groupby(CLUSTER)
    treated_mean = data[data[TREATMENT] == 1].groupby(CLUSTER)[OUTCOME].mean()
    control_mean = data[data[TREATMENT] == 0].groupby(CLUSTER)[OUTCOME].mean()
    return pd.DataFrame(
        {
            "students": grouped.size(),
            "share_treated": grouped[TREATMENT].mean(),
            "gap": treated_mean - control_mean,
        }
    )


def between_school_share(data):
    """Share of the outcome's variance that lies between school averages.

    Computed as the variance of each student's school mean divided by the
    total variance. Small schools' averages are noisy, so this slightly
    overstates the true between-school share; it is a rough guide only.
    """
    school_mean = data.groupby(CLUSTER)[OUTCOME].transform("mean")
    return school_mean.var() / data[OUTCOME].var()
