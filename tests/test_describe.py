"""Tests for the descriptive tables in Section 2."""

import numpy as np
import pandas as pd
import pytest

from auxiliary.data import load_data, make_covariates
from auxiliary.describe import (
    between_school_share,
    gap_within_levels,
    outcome_by_treatment,
    school_summary,
    standardized_differences,
)


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture
def toy():
    """Two schools and two S3 levels, small enough to check by hand."""
    return pd.DataFrame(
        {
            "schoolid": [1, 1, 1, 1, 2, 2, 2, 2],
            "Z": [0, 0, 1, 1, 0, 0, 1, 1],
            "S3": [1, 2, 2, 2, 1, 1, 2, 1],
            "Y": [0.0, 1.0, 2.0, 2.0, 0.0, 0.0, 2.0, 1.0],
        }
    )


def test_outcome_difference_matches_group_means(data):
    table = outcome_by_treatment(data)
    expected = (
        data.loc[data["Z"] == 1, "Y"].mean() - data.loc[data["Z"] == 0, "Y"].mean()
    )
    assert table.loc["Difference", "mean"] == pytest.approx(expected)
    assert table.loc["Treated", "count"] + table.loc["Control", "count"] == len(data)


def test_standardized_difference_by_hand():
    covariates = pd.DataFrame({"x": [0.0, 2.0, 2.0, 4.0]})
    treatment = pd.Series([0, 0, 1, 1])
    table = standardized_differences(covariates, treatment)
    # Means 1 and 3, each group has variance 2, so (3 - 1) / sqrt(2).
    assert table.loc["x", "std_diff"] == pytest.approx(2 / np.sqrt(2))


def test_standardized_differences_cover_all_covariates(data):
    covariates = make_covariates(data)
    table = standardized_differences(covariates, data["Z"])
    assert set(table.index) == set(covariates.columns)


def test_gap_within_levels_weights_by_students(toy):
    table = gap_within_levels(toy, by="S3")
    # S3 = 1: control mean 0, treated mean 1 -> gap 1, 4 students.
    # S3 = 2: control mean 1, treated mean 2 -> gap 1, 4 students.
    assert table.loc[1, "gap"] == pytest.approx(1.0)
    assert table.loc[2, "gap"] == pytest.approx(1.0)
    assert table.loc["All", "gap"] == pytest.approx(1.0)
    assert table.loc["All", "students"] == len(toy)


def test_school_summary(toy):
    schools = school_summary(toy)
    assert list(schools["students"]) == [4, 4]
    assert schools.loc[1, "gap"] == pytest.approx(1.5)
    assert schools.loc[2, "gap"] == pytest.approx(1.5)


def test_between_school_share_bounds(data):
    share = between_school_share(data)
    assert 0 < share < 1
