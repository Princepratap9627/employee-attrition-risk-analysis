# IBM HR Employee Attrition Risk Analysis

🌐 **Live Demo:** [employee-attrition-risk-analysis-edqv.onrender.com](https://employee-attrition-risk-analysis-edqv.onrender.com/)

A machine learning web application built with **Python, Scikit-learn, Pandas, and Flask** to predict employee attrition risk on the IBM HR Analytics dataset (`1,470` records) and visualize model performance and EDA insights.

![Attrition vs Job Role EDA](docs/attrition-eda.png)

---

## ✨ Key Features

- **Salary-Aware Feature Engineering**: Computes peer-relative pay metrics (`IncomeToJobLevel`, `IncomeVsRoleMedian`, `IncomeVsLevelMedian`, salary gaps, and low-pay flags) alongside raw `MonthlyIncome`.
- **Model Comparison & Tuning**: Trains and evaluates Logistic Regression and Random Forest classifiers with threshold tuning, saving artifacts (`metrics.json`, `feature_importance.csv`, EDA plots) under `artifacts/`.
- **Interactive Flask Dashboard**: Serves a web UI (`templates/index.html`) backed by JSON REST endpoints for real-time prediction, risk categorization, positive/negative driver explanations, and HR recommendations.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Renders the interactive HR attrition dashboard |
| `GET` | `/api/config` | Returns form schema, dataset summary, and team metadata |
| `GET` | `/api/metrics` | Returns model evaluation metrics, feature importances, and model explanations |
| `GET` | `/api/summary` | Returns high-level dataset and attrition summary |
| `POST` | `/api/predict` | Predicts attrition probability, risk level, and driver explanations for an employee profile |

---

## 📁 Project Structure

```text
employee-attrition-risk-analysis/
├── app.py                              # Flask server & REST prediction API
├── train.py                            # Data preprocessing, EDA plots & model training
├── requirements.txt                    # Python dependencies (Flask, Scikit-learn, Gunicorn)
├── WA_Fn-UseC_-HR-Employee-Attrition.csv
├── templates/
│   └── index.html                      # Interactive dashboard frontend
└── artifacts/                          # Trained models, metrics, schema & EDA charts
```

---

## 🚀 Local Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train models (optional — pre-trained artifacts are included)**
   ```bash
   python train.py --data WA_Fn-UseC_-HR-Employee-Attrition.csv
   ```

3. **Run the Flask server**
   ```bash
   python app.py
   ```
   Open [http://localhost:5000](http://localhost:5000) in your browser.
