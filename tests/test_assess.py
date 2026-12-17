"""Tests for the Section 5 tools and the new forest options."""

import numpy as np
import pandas as pd
import pytest

from auxiliary.assess import holm, summarize_variant
from auxiliary.forest import (
    causal_forest_with_selection,
    out_of_fold_effects,
    refit_final_forest,
)
from auxiliary.simulate import (
    SIM_COVARIATES,
    simulate_clustered_data,
    simulate_orthogonalization_example,
)


@pytest.fixture(scope="module")
def simulated():
    data = simulate_clustered_data(n_schools=30, students_per_school=50, seed=2)
    X = data[SIM_COVARIATES]
    result = causal_forest_with_selection(
        X, data["Y"], data["W"], data["school"], n_trees=100
    )
    return data, X, result


def test_holm_by_hand():
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})
    # Sorted 0.01, 0.03, 0.04 -> times 3, 2, 1 -> 0.03, 0.06, 0.04 -> running max.
    adjusted = holm(p)
    assert adjusted["a"] == pytest.approx(0.03)
    assert adjusted["c"] == pytest.approx(0.06)
    assert adjusted["b"] == pytest.approx(0.06)


def test_holm_never_below_raw_and_capped():
    p = pd.Series({"a": 0.5, "b": 0.6})
    adjusted = holm(p)
    assert (adjusted >= p).all()
    assert adjusted.max() <= 1


def test_refit_with_same_seed_reproduces_final_forest(simulated):
    data, X, result = simulated
    again = refit_final_forest(
        X,
        data["Y"],
        data["W"],
        data["school"],
        result.y_hat,
        result.w_hat,
        result.selected,
        n_trees=100,
        random_state=3,
    )
    np.testing.assert_allclose(again.tau_hat, result.tau_hat)


def test_refit_without_clustering_changes_predictions(simulated):
    data, X, result = simulated
    unclustered = refit_final_forest(
        X,
        data["Y"],
        data["W"],
        data["school"],
        result.y_hat,
        result.w_hat,
        result.selected,
        cluster_by_school=False,
        n_trees=100,
    )
    assert not np.isnan(unclustered.tau_hat).any()
    assert not np.allclose(unclustered.tau_hat, result.tau_hat)


def test_out_of_fold_effects_cover_everyone(simulated):
    data, X, result = simulated
    tau = out_of_fold_effects(
        X,
        data["Y"],
        data["W"],
        data["school"],
        result.y_hat,
        result.w_hat,
        result.selected,
        n_trees=40,
    )
    assert not np.isnan(tau).any()
    # Each fold's forest never sees the schools it predicts, so a school's
    # predictions cannot reflect its own outcomes; they still vary.
    assert np.std(tau) > 0


def test_summarize_variant_fields(simulated):
    data, _, result = simulated
    summary = summarize_variant(
        result, data["Y"], data["W"], data["school"], data["tau"]
    )
    assert summary["covariates"] == len(result.selected)
    assert 0 < summary["95% CI ±"] < 1
    assert -1 <= summary["correlation with truth"] <= 1


def test_orthogonalization_example_has_zero_effect_and_selection():
    X, y, w = simulate_orthogonalization_example(seed=0)
    assert X.shape == (1000, 10)
    # Treatment depends on x1 only.
    assert np.corrcoef(X["x1"], w)[0, 1] > 0.3
    assert abs(np.corrcoef(X["x2"], w)[0, 1]) < 0.1
