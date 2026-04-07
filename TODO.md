# Anomaly Detection - Task List

## Setup
- [x] Create folder structure (data/raw, data/processed, src, notebooks, reports, tests)
- [x] Download dataset to data/raw/creditcard.csv
- [x] Create config.yaml with all paths and hyperparameters
- [x] Install all dependencies from requirements.txt

## Data
- [x] Run EDA in notebooks/01_eda.ipynb - shape, nulls, class imbalance, distributions
- [x] Write src/preprocess.py - scale features, save to data/processed/

## Modelling
- [x] Implement Isolation Forest in src/model.py
- [x] Implement DBSCAN in src/model.py
- [x] Tune contamination parameter for Isolation Forest

## Evaluation
- [x] Write src/evaluate.py - precision, recall, F1, ROC-AUC
- [x] Write src/visualize.py - anomaly scatter, t-SNE, ROC curve
- [x] Compare Isolation Forest vs DBSCAN in notebooks/03_results.ipynb

## Deliverables
- [x] Clean and narrative all 3 notebooks
- [x] Build PowerPoint deck in reports/
- [x] Write README.md with setup and run instructions