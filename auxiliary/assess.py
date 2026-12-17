"""Tools for Section 5: robustness checks and sensitivity analyses."""

import numpy as np
import pandas as pd

from auxiliary.forest import (
    average_effect,
    calibration_test,
    causal_forest_with_selection,
    refit_final_forest,
)
from auxiliary.simulate import simulate_orthogonalization_example


def summarize_variant(result, y, w, clusters, tau_true, cluster_inference=True):
    """The main numbers from one version of the analysis.

    Parameters
    ----------
    result : CausalForestResult
    y, w, clusters : array-like
        Outcome, treatment and school of each student.
    tau_true : array-like
        Each student's true effect, to measure how well the predictions track it.
    cluster_inference : bool
        ``True`` computes the standard error and the calibration test by school,
        as in the paper. ``False`` treats students as independent, as an analysis
        that ignores schools would.

    Returns
    -------
    pandas.Series
    """
    groups = np.asarray(clusters) if cluster_inference else np.arange(len(y))
    estimate, se = average_effect(result.scores, groups)
    calibration = calibration_test(
        y, w, result.y_hat, result.w_hat, result.tau_hat, groups
    )
    differential = calibration.loc["differential prediction"]
    return pd.Series(
        {
            "average effect": estimate,
            "95% CI ±": 1.96 * se,
            "SD of predictions": np.std(result.tau_hat),
            "calibration: mean": calibration.loc["mean prediction", "estimate"],
            "calibration: differential": differential["estimate"],
            "differential t": differential["t"],
            "differential p": differential["p_two_sided"],
            "correlation with truth": np.corrcoef(result.tau_hat, tau_true)[0, 1],
            "covariates": len(result.selected),
        }
    )


def holm(p_values):
    """Holm's step-down adjustment for multiple tests.

    Sort the m p-values from smallest to largest; multiply the k-th smallest
    by (m - k + 1); then make the adjusted values non-decreasing and cap at 1.
    It controls the chance of any false rejection, like Bonferroni, but
    rejects at least as often.

    Parameters
    ----------
    p_values : pandas.Series
        Unadjusted p-values, indexed by test name.

    Returns
    -------
    pandas.Series
        Adjusted p-values in the original order.
    """
    p = p_values.sort_values()
    m = len(p)
    adjusted = np.minimum(1, np.maximum.accumulate(p.to_numpy() * (m - np.arange(m))))
    return pd.Series(adjusted, index=p.index).reindex(p_values.index)


def orthogonalization_experiment(n_reps=10, n_trees=500, seed=0):
    """Repeat the zero-effect example with and without orthogonalization.

    For each replication, simulate data with ``simulate_orthogonalization_example``,
    run the full procedure, then refit the final forest with the propensity
    replaced by the treated share. Returns one row per replication with both
    average-effect estimates and whether each 95% interval contains the true
    value, zero.
    """
    rows = []
    for rep in range(n_reps):
        X, y, w = simulate_orthogonalization_example(seed=seed + rep)
        students = np.arange(len(y))
        full = causal_forest_with_selection(X, y, w, students, n_trees=n_trees)
        constant = refit_final_forest(
            X,
            y,
            w,
            students,
            full.y_hat,
            np.full(len(y), w.mean()),
            full.selected,
            n_trees=n_trees,
        )
        row = {}
        for label, result in [
            ("orthogonalized", full),
            ("constant propensity", constant),
        ]:
            estimate, se = average_effect(result.scores, students)
            row[f"{label}: estimate"] = estimate
            row[f"{label}: covers 0"] = abs(estimate) < 1.96 * se
        rows.append(row)
    return pd.DataFrame(rows)
