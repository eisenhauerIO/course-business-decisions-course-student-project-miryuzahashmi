"""Tests for the school-clustered forest and the estimates built on it."""

import numpy as np
import pandas as pd
import pytest

from auxiliary.forest import (
    ClusterForest,
    average_effect,
    calibration_test,
    causal_forest_with_selection,
    doubly_robust_scores,
    draw_sample,
    grf_mtry,
    group_rows,
    high_low_difference,
    select_variables,
)
from auxiliary.simulate import SIM_COVARIATES, simulate_clustered_data


@pytest.fixture(scope="module")
def simulated():
    """40 schools; x1 drives both treatment and outcome; x0 changes the effect."""
    data = simulate_clustered_data(n_schools=40, students_per_school=60, seed=1)
    X = data[SIM_COVARIATES]
    return (
        X,
        data["Y"].to_numpy(),
        data["W"].to_numpy(),
        data["tau"].to_numpy(),
        data["school"].to_numpy(),
    )


@pytest.fixture(scope="module")
def fitted(simulated):
    X, y, w, _, school = simulated
    settings = {"n_trees": 200, "random_state": 0}
    y_hat = ClusterForest("regression", **settings).fit(X, y, school).oob_predict()
    w_hat = ClusterForest("regression", **settings).fit(X, w, school).oob_predict()
    forest = ClusterForest("causal", **settings).fit(
        X, y - y_hat, school, treatment=w - w_hat
    )
    return y_hat, w_hat, forest, forest.oob_predict()


# ------------------------------------------------------------------ sampling
def test_draw_takes_half_the_schools_and_caps_students():
    order, bounds = group_rows(np.repeat(np.arange(10), 10))
    rows, in_bag = draw_sample(np.random.default_rng(0), order, bounds, 0.5, 3)
    assert in_bag.sum() == 5
    assert len(rows) == 5 * 3
    # Every row drawn belongs to a drawn school, and no row is drawn twice.
    assert set(rows // 10) == set(np.flatnonzero(in_bag))
    assert len(set(rows)) == len(rows)


def test_small_schools_contribute_everyone():
    order, bounds = group_rows(np.repeat([0, 1], [2, 100]))
    rows, _ = draw_sample(np.random.default_rng(0), order, bounds, 1.0, 50)
    assert len(rows) == 2 + 50


def test_group_rows_lists_each_schools_rows():
    order, bounds = group_rows(np.array([1, 0, 1, 2, 0]))
    assert list(order[bounds[0] : bounds[1]]) == [1, 4]
    assert list(order[bounds[1] : bounds[2]]) == [0, 2]
    assert list(order[bounds[2] : bounds[3]]) == [3]


def test_one_student_per_group_draws_half_the_students():
    order, bounds = group_rows(np.arange(100))
    rows, in_bag = draw_sample(np.random.default_rng(0), order, bounds, 0.5, 50)
    assert len(rows) == 50
    assert set(rows) == set(np.flatnonzero(in_bag))


def test_out_of_bag_never_uses_own_school():
    """Only school 0 has y = 1, and X identifies the school exactly.

    A tree that drew school 0 can learn its value; a tree that did not has
    only seen y = 0. So the out-of-bag prediction for school 0 is exactly 0,
    while predictions that may use every tree are not.
    """
    school = np.repeat(np.arange(10), 30)
    X = pd.get_dummies(pd.Series(school), dtype=float)
    y = (school == 0).astype(float)
    forest = ClusterForest("regression", n_trees=100, samples_per_school=None)
    forest.fit(X, y, school)
    oob = forest.oob_predict()
    assert np.all(oob[school == 0] == 0)
    assert forest.predict(X)[school == 0].mean() > 0.1


def test_same_seed_same_forest(simulated):
    X, y, _, _, school = simulated
    first = ClusterForest("regression", n_trees=20, random_state=3).fit(X, y, school)
    second = ClusterForest("regression", n_trees=20, random_state=3).fit(X, y, school)
    np.testing.assert_array_equal(first.oob_predict(), second.oob_predict())


def test_causal_forest_needs_treatment(simulated):
    X, y, _, _, school = simulated
    with pytest.raises(ValueError):
        ClusterForest("causal", n_trees=4).fit(X, y, school)


def test_grf_mtry():
    assert grf_mtry(28) == 26
    assert grf_mtry(9) == 9


# --------------------------------------------------------------- the forest
def test_forest_finds_the_effect_modifier(simulated, fitted):
    _, _, _, tau, _ = simulated
    _, _, forest, tau_hat = fitted
    assert np.corrcoef(tau_hat, tau)[0, 1] > 0.7
    importance = forest.variable_importance()
    assert importance.sum() == pytest.approx(1.0)
    assert importance.index[0] == "x0"
    assert select_variables(importance) == ["x0"]


def test_full_procedure_runs_and_selects(simulated):
    X, y, w, _, school = simulated
    result = causal_forest_with_selection(X, y, w, school, n_trees=100)
    assert result.selected == ["x0"]
    assert not np.isnan(result.tau_hat).any()
    assert len(result.scores) == len(y)


def test_average_effect_recovers_truth(simulated, fitted):
    X, y, w, tau, school = simulated
    y_hat, w_hat, _, tau_hat = fitted
    scores = doubly_robust_scores(y, w, y_hat, w_hat, tau_hat)
    estimate, se = average_effect(scores, school)
    truth = pd.Series(tau).groupby(school).mean().mean()
    assert abs(estimate - truth) < 3 * se
    naive = y[w == 1].mean() - y[w == 0].mean()
    assert abs(naive - truth) > 3 * se  # the confounding is real


def test_calibration_with_true_effects(simulated, fitted):
    _, y, w, tau, school = simulated
    y_hat, w_hat, _, _ = fitted
    table = calibration_test(y, w, y_hat, w_hat, tau, school)
    assert table.loc["mean prediction", "estimate"] == pytest.approx(1, abs=0.25)
    assert table.loc["differential prediction", "estimate"] == pytest.approx(1, abs=0.5)


# ------------------------------------------------------- formulas by hand
def test_doubly_robust_score_by_hand():
    # tau 0.5, e 0.25, treated, Y - m = 1: 0.5 + 0.75 / 0.1875 * (1 - 0.75 * 0.5)
    score = doubly_robust_scores([1.0], [1], [0.0], [0.25], [0.5])
    assert score[0] == pytest.approx(0.5 + 4 * 0.625)


def test_average_effect_weights_schools_equally():
    scores = [1.0, 3.0, 5.0]
    schools = ["a", "a", "b"]
    estimate, se = average_effect(scores, schools)
    # School means 2 and 5; their SD is 3 / sqrt(2), divided by sqrt(2).
    assert estimate == pytest.approx(3.5)
    assert se == pytest.approx(1.5)


def test_average_effect_subset_drops_empty_schools():
    estimate, _ = average_effect(
        [1.0, 3.0, 5.0, 7.0], ["a", "a", "b", "c"], subset=[True, True, False, True]
    )
    assert estimate == pytest.approx((2 + 7) / 2)


def test_high_low_difference_is_consistent():
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    tau_hat = np.arange(8.0)
    schools = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    table = high_low_difference(scores, tau_hat, schools)
    assert table.loc["difference", "estimate"] == pytest.approx(
        table.loc["above median", "estimate"] - table.loc["below median", "estimate"]
    )
    assert table.loc["difference", "estimate"] == pytest.approx(4.0)


def test_select_variables_above_mean():
    importance = pd.Series({"a": 0.5, "b": 0.3, "c": 0.1, "d": 0.1})
    assert select_variables(importance) == ["a", "b"]
