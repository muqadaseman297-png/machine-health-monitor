import logging
import os
from sklearn.model_selection import train_test_split
from core.loader import DataLoader
from core.cleaning import Cleaner, scale_features

logger = logging.getLogger(__name__)

TARGET = "Machine failure"


def load_data(path):
    return DataLoader().load(path)


def clean_data(df):
    return Cleaner(df).run()


def split_data(df, test_size=0.2, random_state=42):
    """Split into train and test. stratify keeps the same failure % in both."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def save_clean_data(df, path="reports/cleaned_data.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved cleaned data to %s", path)


def run_pipeline(path, test_size=0.2):
    """Runs all steps one after another and returns the results."""
    df = load_data(path)
    clean_df = clean_data(df)
    save_clean_data(clean_df)

    X_train, X_test, y_train, y_test = split_data(clean_df, test_size)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

    return {
        "clean_df": clean_df,
        "X_train": X_train_s,
        "X_test": X_test_s,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
    }