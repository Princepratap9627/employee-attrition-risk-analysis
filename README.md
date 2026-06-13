# IBM HR Employee Attrition ML Dashboard

This project trains machine learning models on the IBM HR Analytics Employee Attrition dataset and serves a live Streamlit dashboard for analytics and prediction.

The training pipeline includes salary-aware feature engineering so compensation affects risk both as raw `MonthlyIncome` and as peer-relative pay, such as income vs role median, income vs job-level median, salary gap, and low-pay flags.

The dashboard also shows a transparent salary-adjusted attrition risk. It starts with the trained model probability, then applies a compensation-pressure adjustment based on how far the entered salary is below or above role and job-level benchmarks. The base model probability remains visible for comparison.

For salaries up to `20000`, the dashboard treats salary as the dominant attrition driver: salary contributes `85%` of the displayed risk, while non-salary profile factors contribute the remaining `15%`. Between `20000` and `30000`, salary influence tapers down. Above `30000`, salary still contributes `30%`, while other profile factors carry `70%` of the displayed risk.

The non-salary profile risk includes overtime, travel, satisfaction scores, work-life balance, distance from home, company history, stock options, age, marital status, `TotalWorkingYears`, `YearsAtCompany`, `YearsInCurrentRole`, and `YearsWithCurrManager`. Longer working history and longer company tenure reduce the displayed attrition risk.

The displayed attrition probability also has a `3%` minimum risk floor, so the dashboard never reports zero attrition risk.

The dashboard applies a fixed marital-status ordering in the displayed risk for otherwise identical profiles: `Divorced` risk is greater than `Married`, and `Married` risk is greater than `Single`.

## Files

- `train.py`: cleans data, creates EDA plots, tunes Logistic Regression and Random Forest models, selects prediction thresholds, evaluates metrics, and saves artifacts.
- `app.py`: Streamlit dashboard with interactive employee inputs, live prediction probability, tuned threshold prediction, dynamic charts, metrics, and feature importance.
- `requirements.txt`: Python dependencies.
- `WA_Fn-UseC_-HR-Employee-Attrition.csv`: dataset expected in the project root.

## Setup

```bash
pip install -r requirements.txt
```

## Train Models

```bash
python train.py --data WA_Fn-UseC_-HR-Employee-Attrition.csv
```

Training writes these outputs under `artifacts/`:

- `logistic_regression_model.joblib`
- `random_forest_model.joblib`
- `best_model.joblib`
- `metrics.json`
- `model_metadata.json`
- `salary_reference.json`
- `model_explanation.csv`
- `feature_importance.csv`
- `schema.json`
- `eda/*.png`

## Run Dashboard

```bash
streamlit run app.py
```

The dashboard loads the saved Random Forest model, predicts attrition from user-entered employee details, shows prediction probability, renders EDA charts, displays evaluation metrics, and visualizes top feature importances.
