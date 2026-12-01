import logging
import pandas as pd

logger = logging.getLogger(__name__)


class Analyzer:
    """Analyses the cleaned data: statistics, correlation and outliers."""

    def __init__(self, df):
        self.df = df

    def describe(self):
        """Mean, std, min, max etc. for every column."""
        return self.df.describe()

    def correlation(self):
        """How strongly each column is related to the others (-1 to 1)."""
        return self.df.corr(numeric_only=True)

    def find_outliers(self, column):
        """Rows whose value is very far from the rest (IQR method)."""
        q1 = self.df[column].quantile(0.25)
        q3 = self.df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (self.df[column] < lower) | (self.df[column] > upper)
        logger.info("%s: %d outliers", column, mask.sum())
        return self.df[mask]

    def outlier_summary(self):
        """Number of outliers in every column except the target."""
        summary = {}
        for col in self.df.columns:
            if col == "Machine failure":
                continue
            summary[col] = len(self.find_outliers(col))
        return pd.Series(summary, name="outliers")