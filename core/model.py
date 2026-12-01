import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


class FailurePredictor:
    """Trains a model and predicts if a machine will fail."""

    def __init__(self, n_estimators=100, random_state=42):
        # class_weight="balanced": failures are rare (3.4%), so give them more weight
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight="balanced",
        )
        self.is_trained = False

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        self.is_trained = True
        logger.info("Model trained on %d rows", len(X_train))

    def _check_trained(self):
        if not self.is_trained:
            raise RuntimeError("Model is not trained yet. Call train() first.")

    def predict(self, X):
        """Returns 0 (healthy) or 1 (will fail) for each row."""
        self._check_trained()
        return self.model.predict(X)

    def predict_risk(self, X):
        """Returns failure probability (0 to 1) for each row."""
        self._check_trained()
        return self.model.predict_proba(X)[:, 1]

    def evaluate(self, X_test, y_test):
        """Returns the metrics on the test data."""
        y_pred = self.predict(X_test)
        return {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }