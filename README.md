# Build an Evaluation Dashboard for Model Cards Using Real Data

Subject: Machine Learning for Data Science

This Streamlit dashboard compares Logistic Regression and Random Forest on the real Breast Cancer Wisconsin Diagnostic dataset bundled with scikit-learn. No separate dataset download is required.

## Run on Windows (PowerShell)

Open the extracted project folder in a terminal. Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 if the browser does not open automatically.
To print the evaluation results without the dashboard, run `python model.py`.

## Method

The dataset contains 569 samples, 30 features, 357 benign and 212 malignant cases. This moderate imbalance motivates balanced class weights and evaluation beyond accuracy. Malignant is encoded as 1. Both models use the same stratified 80/20 train/test split (seed 42). Logistic Regression uses a scaler fitted only on the training data. ROC-AUC uses predicted probabilities, not hard predictions.

The model selector updates the confusion matrix and metric cards. The ROC selector allows comparison of either or both models. The metrics table and analysis compare both models on the held-out test set.

Dataset source: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

Educational project only; not a clinical diagnostic system.
