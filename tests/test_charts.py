from core.pipeline import load_data, clean_data
from core import charts


def test_all_charts_return_figures():
    df = clean_data(load_data("data/ai4i2020.csv"))
    assert charts.histogram(df, "Torque [Nm]") is not None
    assert charts.failure_by_type_bar(df) is not None
    assert charts.scatter(df, "Torque [Nm]", "Tool wear [min]") is not None
    assert charts.correlation_heatmap(df.corr()) is not None