from core.loader import DataLoader
from core.cleaning import Cleaner


def load_data():
    return DataLoader().load("data/ai4i2020.csv")


def test_leakage_and_id_columns_removed():
    clean = Cleaner(load_data()).run()
    for col in ["TWF", "HDF", "PWF", "OSF", "RNF", "UDI", "Product ID"]:
        assert col not in clean.columns


def test_missing_values_are_filled():
    df = load_data()
    df.loc[0, "Torque [Nm]"] = None  # we create a missing value on purpose
    clean = Cleaner(df).run()
    assert clean.isnull().sum().sum() == 0


def test_type_is_encoded_as_numbers():
    clean = Cleaner(load_data()).run()
    assert set(clean["Type"].unique()) <= {0, 1, 2}