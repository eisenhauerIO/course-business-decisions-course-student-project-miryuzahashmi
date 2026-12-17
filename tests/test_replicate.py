"""Tests for the Section 4 analyses."""

import numpy as np
import pandas as pd
import pytest

from auxiliary.data import load_data
from auxiliary.forest import calibration_test
from auxiliary.replicate import (
    compare_halves,
    regression_calibration_test,
    school_ols,
    school_table,
    tertile_anova,
    true_effect,
    truth_comparison,
)


@pytest.fixture(scope="module")
def data():
    return load_data()


def test_true_effect_by_hand():
    students = pd.DataFrame(
        {
            "X1": [0.0, 1.0, 0.0, 1.0],
            "X2": [0.0, 0.0, -1.0, 0.0],
            "C1": [5, 5, 5, 13],
        }
    )
    expected = [0.228 + 0.05, 0.228, 0.228 + 0.05 - 0.05, 0.228 - 0.08]
    np.testing.assert_allclose(true_effect(students), expected)


def test_true_effect_on_the_data(data):
    effect = true_effect(data)
    assert effect.min() >= 0.228 - 0.13 - 1e-12
    assert effect.max() <= 0.228 + 0.05 + 1e-12
    # Carvalho et al. (2019) report a true average effect of about 0.24
    # including school random slopes; without them it is a little lower.
    assert 0.2 < effect.mean() < 0.25


def test_truth_comparison_recovers_built_in_steps(data):
    truth = true_effect(data)
    table = truth_comparison(data, tau_hat=truth, scores=truth, tau_true=truth)
    # Using the truth as the "forest", every column matches the truth column.
    np.testing.assert_allclose(table["forest"], table["truth"])
    assert table.loc["X1 < 0.07 (weaker fixed-mindset norms)", "truth"] > 0
    assert table.loc["C1 in {1, 13, 14}", "truth"] < 0


def test_school_table(data):
    zeros = np.zeros(len(data))
    schools = school_table(data, scores=data["Y"], tau_hat=zeros)
    assert len(schools) == data["schoolid"].nunique()
    assert schools["students"].sum() == len(data)
    first = schools.index[0]
    assert schools.loc[first, "score"] == pytest.approx(
        data.loc[data["schoolid"] == first, "Y"].mean()
    )


def test_compare_halves_by_hand():
    schools = pd.DataFrame(
        {"X1": [1, 2, 3, 4, 5, 6], "score": [0.0, 1.0, 2.0, 4.0, 5.0, 6.0]}
    )
    result = compare_halves(schools, "X1")
    assert result["difference"] == pytest.approx(5.0 - 1.0)
    assert result["ci_low"] < result["difference"] < result["ci_high"]


def test_tertile_anova_no_difference():
    schools = pd.DataFrame({"X2": np.arange(9.0), "score": [1.0, 2.0, 3.0] * 3})
    result = tertile_anova(schools, "X2")
    assert result["F"] == pytest.approx(0.0)
    assert result["p"] == pytest.approx(1.0)


def test_regression_calibration_with_perfect_predictions():
    rng = np.random.default_rng(0)
    truth = 1 + rng.normal(size=200)  # mean away from zero, so both terms vary
    y = truth + rng.normal(scale=0.1, size=200)
    table = regression_calibration_test(y, truth)
    assert table.loc["mean prediction", "estimate"] == pytest.approx(1, abs=0.1)
    assert table.loc["differential prediction", "estimate"] == pytest.approx(1, abs=0.1)


def test_school_ols_uses_school_variables(data):
    zeros = np.zeros(len(data))
    schools = school_table(data, scores=data["Y"], tau_hat=zeros)
    table = school_ols(schools)
    assert list(table.index) == [
        "const",
        "X1",
        "X2",
        "X3",
        "X4",
        "X5",
        "XC_1",
        "XC_2",
        "XC_3",
        "XC_4",
    ]


def test_calibration_weighting_option():
    rng = np.random.default_rng(1)
    clusters = np.repeat([0, 1, 2, 3, 4, 5], [5, 5, 5, 5, 5, 200])
    n = len(clusters)
    w = rng.binomial(1, 0.5, n)
    tau_hat = rng.normal(0.3, 0.1, n)
    y = tau_hat * w + rng.normal(size=n)
    args = (y, w, np.zeros(n), np.full(n, 0.5), tau_hat, clusters)
    weighted = calibration_test(*args)
    unweighted = calibration_test(*args, weight_schools_equally=False)
    assert not np.allclose(weighted["estimate"], unweighted["estimate"])
