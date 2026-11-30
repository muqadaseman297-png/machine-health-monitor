import pytest
from core.loader import DataLoader


def test_wrong_file_type():
    # .txt file should be rejected
    with pytest.raises(ValueError):
        DataLoader().load("data.txt")


def test_missing_file():
    # file that does not exist should give an error
    with pytest.raises(FileNotFoundError):
        DataLoader().load("data/not_here.csv")


def test_empty_file(tmp_path):
    # an empty csv file should be rejected
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("")
    with pytest.raises(ValueError):
        DataLoader().load(str(empty_file))


def test_loads_default_dataset():
    # the real dataset should load with 10000 rows
    df = DataLoader().load("data/ai4i2020.csv")
    assert df.shape[0] == 10000