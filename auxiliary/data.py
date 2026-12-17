"""Load, check and prepare the National Study of Learning Mindsets data."""

from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "synthetic_data.csv"

# Column roles, as described in Athey and Wager (2019), Section 1.
OUTCOME = "Y"
TREATMENT = "Z"
CLUSTER = "schoolid"
STUDENT_VARS = ["S3", "C1", "C2", "C3"]
SCHOOL_VARS = ["XC", "X1", "X2", "X3", "X4", "X5"]
CATEGORICAL_VARS = ["C1", "XC"]
# Columns stored with many decimal places.
DECIMAL_VARS = [OUTCOME, "X1", "X2", "X3", "X4", "X5"]

# What the paper reports, used to check the file is the right one.
EXPECTED_STUDENTS = 10_391
EXPECTED_SCHOOLS = 76
EXPECTED_COVARIATES = 28


def load_data(path=DATA_FILE):
    """Read the data file and run the basic checks on it.

    Parameters
    ----------
    path : str or Path
        Location of ``synthetic_data.csv``.

    Returns
    -------
    pandas.DataFrame
        One row per student.

    Notes
    -----
    The decimal columns are converted with Python's ``float``, which always
    gives the nearest floating-point number. pandas' own fast parser did not
    before version 3.1: it could be off in the last binary digit (about
    1e-17), and those tiny differences are enough to change which splits a
    forest chooses. Converting with ``float`` gives identical values, and so
    identical results, whichever version of pandas is installed.
    """
    data = pd.read_csv(path, converters={column: float for column in DECIMAL_VARS})
    check_data(data)
    return data


def check_data(data):
    """Stop with a clear message if the data is not what the paper describes."""
    expected_columns = [CLUSTER, TREATMENT, OUTCOME, *STUDENT_VARS, *SCHOOL_VARS]
    missing_columns = set(expected_columns) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Columns missing from the data: {sorted(missing_columns)}")

    if len(data) != EXPECTED_STUDENTS:
        raise ValueError(f"Expected {EXPECTED_STUDENTS} students, found {len(data)}.")

    n_schools = data[CLUSTER].nunique()
    if n_schools != EXPECTED_SCHOOLS:
        raise ValueError(f"Expected {EXPECTED_SCHOOLS} schools, found {n_schools}.")

    if data[expected_columns].isna().any().any():
        raise ValueError("The data has missing values.")

    if not data[TREATMENT].isin([0, 1]).all():
        raise ValueError("The treatment column should only contain 0 and 1.")

    # School characteristics must be the same for every student in a school.
    varies_within_school = data.groupby(CLUSTER)[SCHOOL_VARS].nunique().max() > 1
    if varies_within_school.any():
        bad = list(varies_within_school[varies_within_school].index)
        raise ValueError(f"These school variables vary within a school: {bad}")


def make_covariates(data):
    """Build the 28 covariates the paper uses.

    C1 (race/ethnicity) and XC (urbanicity) are categories with no natural
    order, so each category becomes its own 0/1 column, as in the authors'
    R script. C2 and C3 have only two values each, so they stay as single
    columns, and the rest are numbers.

    Returns
    -------
    pandas.DataFrame
        One row per student, one column per covariate.
    """
    covariates = data[STUDENT_VARS + SCHOOL_VARS]
    covariates = pd.get_dummies(
        covariates, columns=CATEGORICAL_VARS, prefix=CATEGORICAL_VARS, dtype=int
    )
    if covariates.shape[1] != EXPECTED_COVARIATES:
        raise ValueError(
            f"Expected {EXPECTED_COVARIATES} covariates, found {covariates.shape[1]}."
        )
    return covariates
