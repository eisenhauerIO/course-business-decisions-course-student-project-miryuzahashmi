"""Smoke tests that check the project is set up correctly."""

from pathlib import Path

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "synthetic_data.csv"


def test_import_auxiliary():
    """The auxiliary package can be imported."""
    import auxiliary  # noqa: F401


def test_data_file_exists():
    """The replication data is in the data folder."""
    assert DATA_FILE.exists()
