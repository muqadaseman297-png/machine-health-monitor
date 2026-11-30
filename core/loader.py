import logging
import os
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
]


class DataLoader:
    """Loads the CSV file and checks that it is valid."""

    def __init__(self, required_columns=None):
        self.required_columns = required_columns or REQUIRED_COLUMNS

    def load(self, path):
        # 1. File type check
        if not str(path).lower().endswith(".csv"):
            raise ValueError("Only .csv files are allowed.")

        # 2. File exists check
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

        # 3. Read the file (empty file check)
        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            raise ValueError("The file is empty.")

        # 4. Check rows and columns
        self.validate(df)

        logger.info("Loaded %d rows and %d columns", df.shape[0], df.shape[1])
        return df

    def validate(self, df):
        if df.empty:
            raise ValueError("The dataset has no rows.")

        missing = [c for c in self.required_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")