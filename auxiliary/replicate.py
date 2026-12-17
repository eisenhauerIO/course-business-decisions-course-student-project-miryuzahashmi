"""Analyses for Section 4: the paper's tests and the comparison with the truth.

All school-level analyses follow Athey and Wager (2019, Sections 2.3-2.4):
the doubly robust scores are averaged within each school, and the 76 school
averages are compared across school characteristics.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from auxiliary.data import CLUSTER
from auxiliary.forest import ClusterForest

SCHOOL_VARIABLES = ["X1", "X2", "X3", "X4", "X5", "XC"]

# Carvalho et al. (2019), equation 2: the effect used to simulate the data.
TRUE_EFFECT_PATTERNS = {
    "X1 < 0.07 (weaker fixed-mindset norms)": ("X1", lambda x: x < 0.07, +0.05),
    "X2 < -0.69 (lower-achieving school)": ("X2", lambda x: x < -0.69, -0.05),
    "C1 in {1, 13, 14}": ("C1", lambda x: x.isin([1, 13, 14]), -0.08),
}


def true_effect(data):
    """Each student's true treatment effect from Carvalho et al. (2019, eq. 2).

    tau = 0.228 + 0.05 * 1(X1 < 0.07) - 0.05 * 1(X2 < -0.69)
                - 0.08 * 1(C1 in {1, 13, 14})

    This leaves out each school's random treatment slope (standard deviation
    0.105), which was also part of the simulation but is not observed.
    """
    effect = pd.Series(0.228, index=data.index)
    for variable, condition, size in TRUE_EFFECT_PATTERNS.values():
        effect += size * condition(data[variable])
    return effect


def truth_comparison(data, tau_hat, scores, tau_true):
    """How well the forest recovers each pattern built into the true effect.

    For each pattern, the difference in mean between students who have it and
    students who do not, in: the forest's predictions, the true effect, and
    the doubly robust scores (a noisy but unbiased view of the data).
    """
    frame = pd.DataFrame(
        {
            "forest": np.asarray(tau_hat),
            "truth": np.asarray(tau_true),
            "scores": np.asarray(scores),
        },
        index=data.index,
    )
    rows = {}
    for label, (variable, condition, _) in TRUE_EFFECT_PATTERNS.items():
        has = condition(data[variable]).to_numpy()
        gap = frame[has].mean() - frame[~has].mean()
        rows[label] = {"share_of_students": has.mean(), **gap.to_dict()}
    return pd.DataFrame(rows).T


def school_table(data, scores, tau_hat, tau_true=None):
    """One row per school: mean score, mean prediction and school variables."""
    frame = data[[CLUSTER, *SCHOOL_VARIABLES]].assign(
        score=np.asarray(scores), tau_hat=np.asarray(tau_hat)
    )
    if tau_true is not None:
        frame["tau_true"] = np.asarray(tau_true)
    columns = {
        "students": (CLUSTER, "size"),
        "score": ("score", "mean"),
        "tau_hat": ("tau_hat", "mean"),
    }
    if tau_true is not None:
        columns["tau_true"] = ("tau_true", "mean")
    columns.update({v: (v, "first") for v in SCHOOL_VARIABLES})
    return frame.groupby(CLUSTER).agg(**columns)


def compare_halves(schools, variable, outcome="score"):
    """Welch t-test of ``outcome`` in schools above vs at or below the median.

    Returns a Series with the difference (above minus below), t statistic,
    degrees of freedom, two-sided p-value and 95% confidence interval.
    """
    above = schools[variable] > schools[variable].median()
    test = stats.ttest_ind(
        schools.loc[above, outcome], schools.loc[~above, outcome], equal_var=False
    )
    interval = test.confidence_interval()
    return pd.Series(
        {
            "difference": schools.loc[above, outcome].mean()
            - schools.loc[~above, outcome].mean(),
            "t": test.statistic,
            "df": test.df,
            "p": test.pvalue,
            "ci_low": interval.low,
            "ci_high": interval.high,
        },
        name=variable,
    )


def tertile_anova(schools, variable, outcome="score"):
    """One-way ANOVA of ``outcome`` across tertiles of ``variable``."""
    tertile = pd.qcut(schools[variable], 3, labels=False)
    test = stats.f_oneway(*(schools.loc[tertile == k, outcome] for k in range(3)))
    return pd.Series({"F": test.statistic, "p": test.pvalue}, name=variable)


def school_design(schools):
    """School variables with urbanicity ``XC`` as indicator columns."""
    return pd.get_dummies(schools[SCHOOL_VARIABLES], columns=["XC"], dtype=float)


def school_forest(schools, n_trees=2000, random_state=0):
    """Regression forest of school mean scores on school variables.

    Each school is its own cluster, so out-of-bag predictions use only trees
    that did not see the school.
    """
    design = school_design(schools)
    forest = ClusterForest("regression", n_trees=n_trees, random_state=random_state)
    forest.fit(design, schools["score"], clusters=schools.index)
    return forest.oob_predict()


def regression_calibration_test(y, predictions):
    """grf's calibration test for a regression forest.

    Regress y on mean(predictions) and predictions - mean(predictions), with no
    intercept and heteroskedasticity-robust (HC3) standard errors.
    """
    predictions = np.asarray(predictions)
    design = pd.DataFrame(
        {
            "mean prediction": np.full(len(predictions), predictions.mean()),
            "differential prediction": predictions - predictions.mean(),
        }
    )
    fit = sm.OLS(np.asarray(y), design).fit(cov_type="HC3")
    return _coefficient_table(fit)


def school_ols(schools):
    """OLS of school mean scores on school variables, HC3 standard errors."""
    design = sm.add_constant(school_design(schools).drop(columns="XC_0"))
    fit = sm.OLS(schools["score"], design).fit(cov_type="HC3")
    return _coefficient_table(fit)


def _coefficient_table(fit):
    return pd.DataFrame(
        {
            "estimate": fit.params,
            "std_error": fit.bse,
            "t": fit.tvalues,
            "p": fit.pvalues,
        }
    )
