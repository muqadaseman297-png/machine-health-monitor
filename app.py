import os
import tempfile

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core.analysis import Analyzer
from core.model import FailurePredictor
from core.pipeline import run_pipeline
from core import charts

DEFAULT_PATH = "data/ai4i2020.csv"
TARGET = "Machine failure"

st.set_page_config(page_title="Machine Health Monitor", layout="wide")
st.title("Machine Health Monitor")
st.write("Predictive maintenance: find out which machines are likely to fail.")

# ---------- Sidebar controls ----------
st.sidebar.header("Settings")
uploaded = st.sidebar.file_uploader("Upload your own CSV (optional)", type=["csv"])
test_size = st.sidebar.slider("Test data size", 0.1, 0.4, 0.2, 0.05)
n_trees = st.sidebar.slider("Number of trees in the model", 50, 300, 100, 50)


@st.cache_resource
def run_all(file_bytes, test_size, n_trees):
    """Calls the backend: load, clean, split, scale, train and evaluate."""
    if file_bytes is None:
        results = run_pipeline(DEFAULT_PATH, test_size)
    else:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        tmp.write(file_bytes)
        tmp.close()
        try:
            results = run_pipeline(tmp.name, test_size)
        finally:
            os.remove(tmp.name)
    model = FailurePredictor(n_estimators=n_trees)
    model.train(results["X_train"], results["y_train"])
    metrics = model.evaluate(results["X_test"], results["y_test"])
    return results, model, metrics


try:
    file_bytes = uploaded.getvalue() if uploaded is not None else None
    results, model, metrics = run_all(file_bytes, test_size, n_trees)
except (ValueError, FileNotFoundError) as error:
    st.error(f"Problem with the file: {error}")
    st.stop()

clean_df = results["clean_df"]
feature_cols = [c for c in clean_df.columns if c != TARGET]
numeric_cols = [c for c in feature_cols if c != "Type"]
analyzer = Analyzer(clean_df)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Data", "Analysis", "Charts", "Model Results", "Predict"]
)

# ---------- Tab 1: Data ----------
with tab1:
    st.subheader("Cleaned data")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", clean_df.shape[0])
    c2.metric("Columns", clean_df.shape[1])
    c3.metric("Failure rate", f"{clean_df[TARGET].mean() * 100:.1f}%")
    rows = st.slider("Rows to show", 5, 100, 10)
    st.dataframe(clean_df.head(rows))
    st.download_button(
        "Download cleaned data (CSV)",
        clean_df.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_data.csv",
        mime="text/csv",
    )

# ---------- Tab 2: Analysis ----------
with tab2:
    st.subheader("Descriptive statistics")
    st.dataframe(analyzer.describe())
    st.subheader("Correlation")
    st.dataframe(analyzer.correlation())
    st.subheader("Outliers (IQR method)")
    st.dataframe(analyzer.outlier_summary())
    column = st.selectbox("Show outlier rows for column", numeric_cols)
    outliers = analyzer.find_outliers(column)
    st.write(f"{len(outliers)} outliers found in {column}")
    st.dataframe(outliers.head(20))

# ---------- Tab 3: Charts ----------
with tab3:
    left, right = st.columns(2)
    with left:
        hist_col = st.selectbox("Histogram column", numeric_cols)
        fig = charts.histogram(clean_df, hist_col)
        st.pyplot(fig)
        plt.close(fig)
        fig = charts.failure_by_type_bar(clean_df)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        x_col = st.selectbox("Scatter X axis", numeric_cols, index=0)
        y_default = 1 if len(numeric_cols) > 1 else 0
        y_col = st.selectbox("Scatter Y axis", numeric_cols, index=y_default)
        fig = charts.scatter(clean_df, x_col, y_col)
        st.pyplot(fig)
        plt.close(fig)
        fig = charts.correlation_heatmap(analyzer.correlation())
        st.pyplot(fig)
        plt.close(fig)

# ---------- Tab 4: Model results ----------
with tab4:
    st.subheader("Model: Random Forest")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
    m2.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
    m3.metric("Recall", f"{metrics['recall'] * 100:.1f}%")
    m4.metric("F1 score", f"{metrics['f1'] * 100:.1f}%")
    fig = charts.confusion_matrix_chart(metrics["confusion_matrix"])
    st.pyplot(fig)
    plt.close(fig)
    st.info(
        "Accuracy looks high because most machines are healthy. "
        "Recall is the important number: it shows how many real failures the model caught."
    )

# ---------- Tab 5: Predict ----------
with tab5:
    st.subheader("Check one machine")
    values = {}
    for col in feature_cols:
        if col == "Type":
            choice = st.selectbox("Type (product quality)", ["L", "M", "H"])
            values[col] = {"L": 0, "M": 1, "H": 2}[choice]
        else:
            low = float(clean_df[col].min())
            high = float(clean_df[col].max())
            mid = float(clean_df[col].median())
            values[col] = st.slider(col, low, high, mid)
    if st.button("Predict"):
        row = pd.DataFrame([values], columns=feature_cols)
        row_scaled = results["scaler"].transform(row)
        risk = float(model.predict_risk(row_scaled)[0])
        st.metric("Failure risk", f"{risk * 100:.1f}%")
        if model.predict(row_scaled)[0] == 1:
            st.error("This machine is likely to FAIL. Schedule maintenance.")
        else:
            st.success("This machine looks HEALTHY.")