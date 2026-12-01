from core.pipeline import load_data, clean_data
from core.analysis import Analyzer


def get_analyzer():
    return Analyzer(clean_data(load_data("data/ai4i2020.csv")))


def test_correlation_values_between_minus1_and_1():
    corr = get_analyzer().correlation()
    assert corr.abs().max().max() <= 1.0001


def test_outlier_summary_has_one_value_per_feature():
    summary = get_analyzer().outlier_summary()
    assert len(summary) == 6
    assert (summary >= 0).all()