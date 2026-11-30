from core.pipeline import run_pipeline


def test_pipeline_split_sizes():
    r = run_pipeline("data/ai4i2020.csv")
    assert len(r["X_train"]) == 8000
    assert len(r["X_test"]) == 2000


def test_pipeline_has_no_missing_values():
    r = run_pipeline("data/ai4i2020.csv")
    assert r["clean_df"].isnull().sum().sum() == 0