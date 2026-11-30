import logging
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Columns that give away the answer (data leakage) or are only IDs
LEAKAGE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
ID_COLUMNS = ["UDI", "Product ID"]

NUMERIC_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


class Cleaner:
    """Cleans the raw data step by step."""

    def __init__(self, df):
        self.df = df.copy()

    def drop_unused_columns(self):
        cols = [c for c in LEAKAGE_COLUMNS + ID_COLUMNS if c in self.df.columns]
        self.df = self.df.drop(columns=cols)
        logger.info("Dropped columns: %s", cols)
        return self

    def convert_types(self):
        for col in NUMERIC_COLUMNS:
            self.df[col] = pd.to_numeric(self.df[col], errors="coerce")
        return self

    def remove_duplicates(self):
        before = len(self.df)
        self.df = self.df.drop_duplicates()
        logger.info("Removed %d duplicate rows", before - len(self.df))
        return self

    def fill_missing(self):
        for col in NUMERIC_COLUMNS:
            self.df[col] = self.df[col].fillna(self.df[col].median())
        self.df["Type"] = self.df["Type"].fillna(self.df["Type"].mode()[0])
        self.df = self.df.dropna(subset=["Machine failure"])
        return self

    def encode_type(self):
        # L (low), M (medium), H (high) quality: they have a natural order
        self.df["Type"] = self.df["Type"].map({"L": 0, "M": 1, "H": 2})
        return self

    def run(self):
        self.drop_unused_columns()
        self.convert_types()
        self.remove_duplicates()
        self.fill_missing()
        self.encode_type()
        return self.df


def scale_features(X_train, X_test):
    """Scale numbers. The scaler learns ONLY from training data (no leakage)."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler