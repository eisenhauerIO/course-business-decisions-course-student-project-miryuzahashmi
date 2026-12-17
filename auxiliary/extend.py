"""Section 6 extension: alternative codings of race/ethnicity (C1).

Section 4.6 found that the causal forest misses the C1 pattern built into the
true effect. The likely reason is the coding: ``make_covariates`` turns C1 into
15 indicator columns, most of them rare, so none is split on often enough to
pass the variable selection. This module offers other codings.

None of these functions uses the true effect. They only use the covariates,
the school of each student and, for the effect ordering, the doubly robust
scores from the main analysis. The truth is used only afterwards, to grade
the codings (``grade_coding``).
"""

import numpy as np
import pandas as pd
from scipy import stats

from auxiliary.data import CLUSTER, make_covariates
from auxiliary.forest import average_effect, calibration_test
from auxiliary.replicate import TRUE_EFFECT_PATTERNS, truth_comparison

C1_PREFIX = "C1_"
MIN_SHARE = 0.05  # categories below this share of students are pooled


def c1_columns(covariates):
    """Names of the columns that code C1."""
    return [c for c in covariates.columns if c.startswith(C1_PREFIX)]


def covariates_c1_grouped(data, min_share=MIN_SHARE):
    """Covariates with rare C1 categories pooled into one "other" group.

    Categories with at least ``min_share`` of students keep their own
    indicator column; the rest share a single ``C1_other`` column. The rule
    uses only how common each category is, not any outcome.
    """
    shares = data["C1"].value_counts(normalize=True)
    common = set(shares[shares >= min_share].index)
    grouped = data["C1"].where(data["C1"].isin(common), "other")
    covariates = make_covariates(data).drop(columns=c1_columns(make_covariates(data)))
    indicators = pd.get_dummies(grouped, prefix="C1", dtype=int)
    # Order the new columns like the originals, with "other" last.
    ordered = [f"C1_{k}" for k in sorted(common)] + ["C1_other"]
    return pd.concat([indicators[ordered], covariates], axis=1)


def school_folds(clusters, n_folds=5, seed=0):
    """Assign each school at random to one of ``n_folds`` folds."""
    clusters = np.asarray(clusters)
    schools = np.unique(clusters)
    rng = np.random.default_rng(seed)
    fold_of_school = dict(
        zip(rng.permutation(schools), np.arange(len(schools)) % n_folds)
    )
    return np.array([fold_of_school[c] for c in clusters])


def c1_effect_ranking(data, scores, n_folds=5, seed=0):
    """Each student's C1 category, replaced by its estimated treatment effect.

    The estimate for a category is the mean doubly robust score of students in
    that category. It is cross-fitted by school: schools are split into
    ``n_folds`` folds, and the value given to students in one fold uses only
    students from the other folds. So no school's own outcomes decide how its
    students' category is ranked. A category with no students in the other
    folds gets the overall mean of those folds.

    Like R's ``ranger`` with ordered factors, this turns a category with no
    natural order into one number that a tree can split on in a single cut.

    Returns
    -------
    numpy.ndarray
        One value per student.
    """
    category = data["C1"].to_numpy()
    scores = np.asarray(scores, dtype=float)
    fold = school_folds(data[CLUSTER], n_folds=n_folds, seed=seed)
    value = np.empty(len(data))
    for k in range(n_folds):
        train, test = fold != k, fold == k
        means = pd.Series(scores[train]).groupby(category[train]).mean()
        value[test] = pd.Series(category[test]).map(means).fillna(scores[train].mean())
    return value


def covariates_c1_ranked(data, scores, n_folds=5, seed=0):
    """Covariates with C1 as a single column: its cross-fitted effect ranking."""
    covariates = make_covariates(data)
    covariates = covariates.drop(columns=c1_columns(covariates))
    covariates.insert(0, "C1_ranked", c1_effect_ranking(data, scores, n_folds, seed))
    return covariates


def category_table(data, tau_hat_by_coding, scores, tau_true):
    """Per C1 category: size, mean prediction under each coding, and the truth.

    Also gives the average effect estimated from the doubly robust scores in
    each category (schools weighted equally) with its 95% interval.
    """
    rows = {}
    for category in sorted(data["C1"].unique()):
        mask = (data["C1"] == category).to_numpy()
        estimate, se = average_effect(scores, data[CLUSTER], subset=mask)
        row = {"share of students": mask.mean()}
        for name, tau_hat in tau_hat_by_coding.items():
            row[name] = np.asarray(tau_hat)[mask].mean()
        row["scores: estimate"] = estimate
        row["scores: 95% CI ±"] = 1.96 * se
        row["truth"] = np.asarray(tau_true)[mask].mean()
        rows[category] = row
    return pd.DataFrame(rows).T.rename_axis("C1")


def grade_coding(result, data, tau_true):
    """Grade one coding against the true effect and the paper's checks.

    Returns
    -------
    pandas.Series
        Whether C1 reached the final forest, the gap in predictions for each
        pattern built into the truth, the correlation and root mean squared
        error against the truth, the average effect, and the calibration test.
    """
    gaps = truth_comparison(data, result.tau_hat, result.scores, tau_true)
    labels = list(TRUE_EFFECT_PATTERNS)
    estimate, se = average_effect(result.scores, data[CLUSTER])
    calibration = calibration_test(
        data["Y"], data["Z"], result.y_hat, result.w_hat, result.tau_hat, data[CLUSTER]
    ).loc["differential prediction"]
    tau_hat, tau_true = np.asarray(result.tau_hat), np.asarray(tau_true)
    return pd.Series(
        {
            "covariates": len(result.selected),
            "C1 in final forest": any(c.startswith(C1_PREFIX) for c in result.selected),
            "C1 gap": gaps.loc[labels[2], "forest"],
            "X1 gap": gaps.loc[labels[0], "forest"],
            "X2 gap": gaps.loc[labels[1], "forest"],
            "correlation with truth": np.corrcoef(tau_hat, tau_true)[0, 1],
            "RMSE vs truth": np.sqrt(np.mean((tau_hat - tau_true) ** 2)),
            "average effect": estimate,
            "95% CI ±": 1.96 * se,
            "calibration: differential": calibration["estimate"],
            "differential p": calibration["p_two_sided"],
        }
    )


def truth_gaps(data, tau_true):
    """The gaps ``grade_coding`` reports, computed from the true effect itself.

    Gives the row a perfect forest would reach, for comparison.
    """
    gaps = truth_comparison(data, tau_true, tau_true, tau_true)["truth"]
    labels = list(TRUE_EFFECT_PATTERNS)
    return pd.Series(
        {
            "C1 gap": gaps[labels[2]],
            "X1 gap": gaps[labels[0]],
            "X2 gap": gaps[labels[1]],
            "correlation with truth": 1.0,
            "RMSE vs truth": 0.0,
        }
    )


def category_signal(scores, categories):
    """Is there any detectable difference in effects across categories?

    One-way analysis of variance of the doubly robust scores across the
    categories. Returns the F statistic and p-value for "all categories have
    the same average effect", and the standard random-effects estimate of the
    variance of true category effects,

        (MSB - MSW) / n0,   n0 = (N - sum(n_c^2) / N) / (C - 1),

    set to 0 when negative. Students in the same school are treated as
    independent, which makes a difference *easier* to find, so a null result
    here is conservative.
    """
    scores = np.asarray(scores, dtype=float)
    categories = np.asarray(categories)
    groups = pd.Series(scores).groupby(categories)
    n, means = groups.size(), groups.mean()
    n_total, n_categories = len(scores), len(n)
    msb = (n * (means - scores.mean()) ** 2).sum() / (n_categories - 1)
    msw = ((groups.var(ddof=1) * (n - 1)).sum()) / (n_total - n_categories)
    n0 = (n_total - (n**2).sum() / n_total) / (n_categories - 1)
    test = stats.f_oneway(*(scores[categories == c] for c in n.index))
    return pd.Series(
        {
            "F": test.statistic,
            "p": test.pvalue,
            "SD of category effects (estimated)": np.sqrt(max(0.0, (msb - msw) / n0)),
            "SD of a single score": np.sqrt(msw),
        }
    )
