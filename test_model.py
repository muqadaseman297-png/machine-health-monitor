import pytest
from core.pipeline import run_pipeline
from core.model import FailurePredictor


def test_model_metrics_are_valid():
    r = run_pipeline("data/ai4i2020.csv")
    model = FailurePredictor()
    model.train(r["X_train"], r["y_train"])
    metrics = model.evaluate(r["X_test"], r["y_test"])
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["recall"] <= 1


def test_predict_before_training_raises_error():
    model = FailurePredictor()
    with pytest.raises(RuntimeError):
        model.predict([[0, 300, 310, 1500, 40, 100]])