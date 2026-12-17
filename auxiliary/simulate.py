"""A small simulated dataset with a known treatment effect.

Used to check that the causal forest code recovers the truth before it is
applied to the study data. The design copies the features that matter in the
mindset data: students grouped in schools with their own outcome levels, a
covariate that raises both the chance of treatment and the outcome, and an
effect that differs with one covariate.
"""

import numpy as np
import pandas as pd

SIM_COVARIATES = ["x0", "x1", "x2", "x3", "x4", "x5"]


def simulate_clustered_data(n_schools=40, students_per_school=80, seed=0):
    """Simulate students in schools with a known treatment effect.

    * ``x1`` raises both the chance of treatment and the outcome, so the raw
      treated-minus-control gap is biased upward (like ``S3``).
    * The effect is 0.2, plus 0.3 for students with ``x0 > 0``; the average
      effect is about 0.35. The other covariates do nothing.
    * Each school shifts every student's outcome by its own random amount.

    Returns
    -------
    pandas.DataFrame
        One row per student: ``school``, the covariates, the propensity score
        ``e``, the true effect ``tau``, the treatment ``W`` and outcome ``Y``.
    """
    rng = np.random.default_rng(seed)
    school = np.repeat(np.arange(n_schools), students_per_school)
    n = len(school)
    data = pd.DataFrame(
        rng.normal(size=(n, len(SIM_COVARIATES))), columns=SIM_COVARIATES
    )
    data.insert(0, "school", school)
    data["e"] = 1 / (1 + np.exp(-0.5 * data["x1"]))
    data["tau"] = 0.2 + 0.3 * (data["x0"] > 0)
    data["W"] = rng.binomial(1, data["e"])
    school_shift = rng.normal(0, 0.3, n_schools)[school]
    noise = rng.normal(0, 0.5, n)
    data["Y"] = data["x1"] + school_shift + data["tau"] * data["W"] + noise
    return data


def simulate_orthogonalization_example(n=1000, n_covariates=10, seed=0):
    """A dataset where skipping orthogonalization goes wrong.

    Modeled on Athey and Wager's (2019, Section 3.2) synthetic example: the
    chance of treatment depends on ``x1`` through a logistic curve, the outcome
    depends on ``x1`` to ``x6``, and the true treatment effect is **zero** for
    everyone. Students are not grouped in schools.

    Returns
    -------
    (pandas.DataFrame, numpy.ndarray, numpy.ndarray)
        Covariates ``x1`` .. ``x{n_covariates}``, outcome ``Y``, treatment ``W``.
    """
    rng = np.random.default_rng(seed)
    names = [f"x{i + 1}" for i in range(n_covariates)]
    X = pd.DataFrame(rng.normal(size=(n, n_covariates)), columns=names)
    w = rng.binomial(1, 1 / (1 + np.exp(-X["x1"])))
    y = X[names[:6]].sum(axis=1) + rng.normal(size=n)
    return X, y.to_numpy(), w
