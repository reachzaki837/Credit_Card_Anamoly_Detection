# Credit Card Anomaly Detection

This project detects potentially fraudulent credit-card transactions using unsupervised anomaly detection models.

## Project Structure

- `data/raw/`: raw input data (`creditcard.csv`)
- `data/processed/`: scaled data and model prediction outputs
- `src/`: reusable preprocessing, modeling, evaluation, and visualization code
- `notebooks/`: EDA, modeling, and result-comparison notebooks
- `reports/`: generated figures, session logs, and presentation artifacts
- `tests/`: unit tests for core modules

## Setup

1. Create and activate virtual environment (Windows PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Confirm the dataset exists at `data/raw/creditcard.csv`.

## Run Core Pipeline

1. Preprocess data:

```powershell
python -m src.preprocess
```

This creates `data/processed/creditcard_scaled.csv`.

2. Run tests:

```powershell
pytest -q
```

## Notebook Workflow

1. `notebooks/01_eda.ipynb`: EDA for shape, nulls, imbalance, and distributions.
2. `notebooks/02_modeling.ipynb`: preprocessing, model training, and prediction export.
3. `notebooks/03_results.ipynb`: metric comparison and visual diagnostics.

## Dashboard

Launch an interactive dashboard:

```powershell
streamlit run dashboard/app.py
```

The dashboard reads `data/processed/model_predictions.csv` by default.
If missing, generate artifacts with:

```powershell
python reports/build_reports.py
```

## Outputs

- `data/processed/model_predictions.csv`: model predictions for downstream analysis
- `reports/figures/`: exported chart files
- `reports/anomaly_detection_deck.pptx`: slide deck summary

## Notes

- Configuration is managed through `config.yaml`.
- Raw data in `data/raw/` should be treated as read-only.
