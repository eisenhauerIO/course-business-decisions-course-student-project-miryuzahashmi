"""Tests for loading and preparing the data."""

import csv

import pytest

from auxiliary.data import (
    DATA_FILE,
    DECIMAL_VARS,
    check_data,
    load_data,
    make_covariates,
)


@pytest.fixture(scope="module")
def data():
    return load_data()


def test_load_data_shape(data):
    assert data.shape == (10_391, 13)


def test_covariates_match_paper(data):
    covariates = make_covariates(data)
    assert covariates.shape == (10_391, 28)
    # Each student falls in exactly one category of C1 and one of XC.
    c1_columns = [c for c in covariates.columns if c.startswith("C1_")]
    xc_columns = [c for c in covariates.columns if c.startswith("XC_")]
    assert (covariates[c1_columns].sum(axis=1) == 1).all()
    assert (covariates[xc_columns].sum(axis=1) == 1).all()


def test_check_catches_missing_school(data):
    one_school_dropped = data[data["schoolid"] != data["schoolid"].iloc[0]]
    with pytest.raises(ValueError):
        check_data(one_school_dropped)


def test_decimals_are_parsed_exactly(data):
    """Every decimal value equals Python's correctly rounded float of the text.

    Older pandas parsers could differ in the last binary digit, which changes
    the forests; this pins the values down whatever pandas version is used.
    """
    with open(DATA_FILE, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for column in DECIMAL_VARS:
        exact = [float(row[column]) for row in rows]
        assert data[column].tolist() == exact
