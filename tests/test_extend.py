"""Tests for the Section 6 recodings of C1."""

import inspect

import numpy as np
import pandas as pd
import pytest

import auxiliary.extend as extend
from auxiliary.data import load_data, make_covariates
from auxiliary.extend import (
    c1_columns,
    c1_effect_ranking,
    category_signal,
    covariates_c1_grouped,
    covariates_c1_ranked,
    school_folds,
    truth_gaps,
)
from auxiliary.replicate import true_effect


@pytest.fixture(scope="module")
def data():
    return load_data()


def test_grouped_keeps_common_categories_and_pools_the_rest(data):
    grouped = covariates_c1_grouped(data, min_share=0.05)
    columns = c1_columns(grouped)
    assert columns == ["C1_1", "C1_2", "C1_4", "C1_14", "C1_other"]
    # Every student is in exactly one C1 group.
    assert (grouped[columns].sum(axis=1) == 1).all()
    shares = data["C1"].value_counts(normalize=True)
    assert grouped["C1_other"].mean() == pytest.approx(shares[shares < 0.05].sum())
    # The other covariates are untouched.
    original = make_covariates(data)
    others = [c for c in original.columns if not c.startswith("C1_")]
    pd.testing.assert_frame_equal(grouped[others], original[others])


def test_school_folds_keep_schools_together(data):
    fold = school_folds(data["schoolid"], n_folds=5, seed=0)
    assert pd.Series(fold).groupby(data["schoolid"].to_numpy()).nunique().max() == 1
    assert set(fold) == set(range(5))


def test_ranking_never_uses_a_schools_own_scores(data):
    rng = np.random.default_rng(0)
    scores = rng.normal(size=len(data))
    before = c1_effect_ranking(data, scores)
    school = data["schoolid"].iloc[0]
    own = (data["schoolid"] == school).to_numpy()
    changed = scores.copy()
    changed[own] += 100  # a huge change to one school's scores only
    after = c1_effect_ranking(data, changed)
    np.testing.assert_allclose(after[own], before[own])
    assert not np.allclose(after[~own], before[~own])


def test_ranking_falls_back_for_unseen_category():
    data = pd.DataFrame(
        {"schoolid": [1, 1, 2, 2], "C1": [1, 2, 1, 9]}  # category 9 only in school 2
    )
    scores = np.array([1.0, 3.0, 5.0, 7.0])
    value = c1_effect_ranking(data, scores, n_folds=2, seed=0)
    fold = school_folds(data["schoolid"], n_folds=2, seed=0)
    school_two = fold[2]
    train = fold != school_two
    # Category 9 never appears in the other fold, so it gets that fold's mean.
    assert value[3] == pytest.approx(scores[train].mean())


def test_ranked_covariates_replace_c1_with_one_column(data):
    ranked = covariates_c1_ranked(data, np.zeros(len(data)))
    assert c1_columns(ranked) == ["C1_ranked"]
    assert ranked.shape[1] == make_covariates(data).shape[1] - 15 + 1


def test_category_signal_detects_real_differences():
    rng = np.random.default_rng(1)
    categories = np.repeat([0, 1, 2], 500)
    flat = rng.normal(size=1500)
    stepped = flat + np.repeat([0.0, 0.5, 1.0], 500)
    assert category_signal(stepped, categories)["p"] < 0.001
    assert (
        category_signal(stepped, categories)["SD of category effects (estimated)"] > 0.3
    )
    assert category_signal(flat, categories)["SD of category effects (estimated)"] < 0.1


def test_truth_gaps_match_built_in_directions(data):
    gaps = truth_gaps(data, true_effect(data))
    assert gaps["C1 gap"] < 0
    assert gaps["X1 gap"] > 0
    assert gaps["X2 gap"] < 0


def test_recodings_never_read_the_truth():
    """The ground rule: the true effect is only used to grade codings."""
    for function in [covariates_c1_grouped, c1_effect_ranking, covariates_c1_ranked]:
        source = inspect.getsource(function)
        assert "true_effect" not in source and "tau_true" not in source
    assert "true_effect" not in inspect.getsource(extend)
