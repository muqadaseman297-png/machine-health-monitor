# Machine Health Monitor (Predictive Maintenance)

A Streamlit app that cleans machine sensor data, analyses it with charts,
and predicts whether a machine will fail.

## Dataset

- Name: AI4I 2020 Predictive Maintenance Dataset
- Source: Kaggle (author: Stephan Matzka)
- URL: https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020
- Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)
- Size: 10,000 rows, 14 columns
- Target: `Machine failure` (0 = healthy, 1 = failure), a classification task
- Citation: S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance
  Applications," 2020 Third International Conference on Artificial Intelligence for
  Industries (AI4I), 2020, pp. 69-74.

This project is for educational, non-commercial use.

## Project structure

- `app.py` : Streamlit frontend (it only calls the backend)
- `core/loader.py` : loads the CSV and validates it
- `core/cleaning.py` : cleaning, encoding, scaling (removes leakage columns)
- `core/analysis.py` : statistics, correlation, outliers
- `core/charts.py` : Matplotlib charts
- `core/model.py` : Random Forest model and metrics
- `core/pipeline.py` : runs all steps together
- `tests/` : automated tests

## How to run

1. `python -m venv venv`
2. `venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. `streamlit run app.py`
5. To run the tests: `python -m pytest`

## Results

On 20% test data: Accuracy 98.3%, Precision 76.6%, Recall 72.1%.
Accuracy is high because most machines are healthy, so recall is the
more important number.

## Team

- Member 1 (Muqadas Eman): loader, cleaning, pipeline, model, charts, frontend
- Member 2 (Rumsha Rawaiz): analysis module and tests
- Member 3 (Amna Hassan): presentation and app screenshots

## AI tool declaration

We used Claude (an AI assistant by Anthropic) for guidance, code suggestions and
explanations while building this project. We ran and tested all the code ourselves,
and every member has read it and can explain it.
## Screenshots

### Data tab
![Data tab](reports/01_data.png)

### Analysis tab
![Analysis tab](reports/02_analysis.png)
![Analysis tab (continued)](reports/02_analysis2.png)

### Charts tab
![Charts tab](reports/03_charts.png)
![Charts tab (continued)](reports/03_charts2.png)

### Model results tab
![Model results tab](reports/04_model.png)