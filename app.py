from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
DATA_FILE_CANDIDATES = [
    BASE_DIR / "WA_Fn-UseC_-HR-Employee-Attrition.csv",
    BASE_DIR / "WA_Fn-UseC-HR-Employee-Attrition.csv",
]

TARGET_COLUMN = "Attrition"
DROP_COLUMNS = ["EmployeeCount", "StandardHours", "EmployeeNumber", "Over18"]

SALARY_FEATURES = [
    "IncomeToJobLevel",
    "IncomeVsRoleMedian",
    "IncomeVsLevelMedian",
    "IncomeGapFromRoleMedian",
    "IncomeGapFromLevelMedian",
    "IncomeBelowRoleMedian",
    "IncomeBelowLevelMedian",
]

TEAM_MEMBERS = [
    "Aman Mudgal (2415000186)",
    "Prince Pratap Singh (2415001188)",
    "Radhika Jurel (2415001231)",
    "Aryan Rastogi (2415000354)",
    "Akarsh Mishra (2415000142)",
]

MODEL = None
METRICS: dict[str, Any] | None = None
METADATA: dict[str, Any] | None = None
SCHEMA: dict[str, Any] | None = None
SALARY_REFERENCE: dict[str, Any] | None = None
FEATURE_IMPORTANCE: list[dict[str, Any]] = []
MODEL_EXPLANATION: list[dict[str, Any]] = []


app = Flask(__name__, template_folder="templates")

def resolve_data_file() -> Path:
    for path in DATA_FILE_CANDIDATES:
        if path.exists():
            return path
    return DATA_FILE_CANDIDATES[0]


DATA_FILE = resolve_data_file()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def title_model_name(model_key: str) -> str:
    return model_key.replace("_", " ").title()


def clean_feature_name(name: str) -> str:
    clean = str(name)
    clean = clean.replace("numeric__", "").replace("categorical__", "")
    clean = clean.replace("preprocessor__", "").replace("remainder__", "")

    one_hot_prefixes = [
        "BusinessTravel_",
        "Department_",
        "EducationField_",
        "Gender_",
        "JobRole_",
        "MaritalStatus_",
        "OverTime_",
    ]

    for prefix in one_hot_prefixes:
        if clean.startswith(prefix):
            return f"{prefix[:-1]}: {clean[len(prefix):].replace('_', ' ')}"

    words = []
    token = ""
    for char in clean:
        if token and char.isupper() and (not token[-1].isupper()):
            words.append(token)
            token = char
        else:
            token += char
    if token:
        words.append(token)
    return " ".join(words).replace("_", " ")


def load_feature_importance() -> list[dict[str, Any]]:
    path = ARTIFACT_DIR / "feature_importance.csv"
    if not path.exists():
        return []

    frame = pd.read_csv(path)
    if frame.empty or "feature" not in frame or "importance" not in frame:
        return []

    rows = []
    for _, item in frame.iterrows():
        importance = float(item["importance"])
        if importance <= 1:
            importance *= 100
        rows.append(
            {
                "feature": clean_feature_name(item["feature"]),
                "raw_feature": str(item["feature"]),
                "importance": round(importance, 2),
            }
        )

    max_importance = max([row["importance"] for row in rows] or [1])
    for row in rows:
        row["relative"] = round((row["importance"] / max_importance) * 100, 1)

    return rows


def load_model_explanation() -> list[dict[str, Any]]:
    path = ARTIFACT_DIR / "model_explanation.csv"
    if not path.exists():
        return []

    frame = pd.read_csv(path)
    if frame.empty:
        return []

    records = []
    for _, item in frame.head(60).iterrows():
        records.append(
            {
                "model": str(item.get("model", "")),
                "feature": clean_feature_name(item.get("feature", "")),
                "effect": round(float(item.get("effect", 0)), 4),
                "absolute_effect": round(float(item.get("absolute_effect", 0)), 4),
                "effect_type": str(item.get("effect_type", "")),
            }
        )
    return records


def bootstrap(force: bool = False) -> None:
    global MODEL, METRICS, METADATA, SCHEMA, SALARY_REFERENCE
    global FEATURE_IMPORTANCE, MODEL_EXPLANATION

    if MODEL is not None and not force:
        return

    MODEL = joblib.load(ARTIFACT_DIR / "best_model.joblib")
    METRICS = load_json(ARTIFACT_DIR / "metrics.json")
    METADATA = load_json(ARTIFACT_DIR / "model_metadata.json")
    SCHEMA = load_json(ARTIFACT_DIR / "schema.json")
    SALARY_REFERENCE = load_json(ARTIFACT_DIR / "salary_reference.json")
    FEATURE_IMPORTANCE = load_feature_importance()
    MODEL_EXPLANATION = load_model_explanation()


def ensure_bootstrap() -> None:
    if MODEL is None:
        validate_artifacts()
        bootstrap()


def metric_percent(value: Any) -> float:
    numeric = float(value)
    if numeric <= 1:
        numeric *= 100
    return round(numeric, 2)


def formatted_metrics() -> dict[str, Any]:
    assert METRICS is not None
    formatted = {}

    for key, values in METRICS.items():
        formatted[key] = {
            "name": title_model_name(key),
            "accuracy": metric_percent(values.get("accuracy", 0)),
            "precision": metric_percent(values.get("precision", 0)),
            "recall": metric_percent(values.get("recall", 0)),
            "f1": metric_percent(values.get("f1_score", values.get("f1", 0))),
            "threshold": round(float(values.get("threshold", 0.5)), 2),
            "confusion_matrix": values.get("confusion_matrix", [[0, 0], [0, 0]]),
        }

    return formatted


def add_salary_features(df: pd.DataFrame) -> pd.DataFrame:
    assert SALARY_REFERENCE is not None

    enriched = df.copy()
    monthly_income = enriched["MonthlyIncome"].astype(float)
    job_level = enriched["JobLevel"].replace(0, 1).astype(float)

    fallback = float(SALARY_REFERENCE["global_median_monthly_income"])

    role_median = (
        enriched["JobRole"]
        .astype(str)
        .map(SALARY_REFERENCE["role_medians"])
        .fillna(fallback)
        .astype(float)
    )

    level_median = (
        enriched["JobLevel"]
        .astype(str)
        .map(SALARY_REFERENCE["level_medians"])
        .fillna(fallback)
        .astype(float)
    )

    enriched["IncomeToJobLevel"] = monthly_income / job_level
    enriched["IncomeVsRoleMedian"] = monthly_income / role_median
    enriched["IncomeVsLevelMedian"] = monthly_income / level_median
    enriched["IncomeGapFromRoleMedian"] = (monthly_income - role_median) / role_median
    enriched["IncomeGapFromLevelMedian"] = (monthly_income - level_median) / level_median
    enriched["IncomeBelowRoleMedian"] = (monthly_income < role_median).astype(int)
    enriched["IncomeBelowLevelMedian"] = (monthly_income < level_median).astype(int)

    return enriched


def parse_float(value: Any, default: float) -> float:
    try:
        if value in (None, ""):
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def build_employee_row(payload: dict[str, Any]) -> pd.DataFrame:
    assert SCHEMA is not None

    defaults = SCHEMA["feature_defaults"]
    categorical_options = SCHEMA["categorical_options"]
    raw_numeric = SCHEMA["raw_numeric_features"]
    raw_categorical = SCHEMA["raw_categorical_features"]

    values: dict[str, Any] = {}

    for feature in raw_numeric:
        values[feature] = parse_float(payload.get(feature), defaults[feature])

    for feature in raw_categorical:
        default_value = defaults[feature]
        value = str(payload.get(feature, default_value))
        if value not in categorical_options.get(feature, []):
            value = default_value
        values[feature] = value

    raw_df = pd.DataFrame([values])
    enriched = add_salary_features(raw_df)
    ordered_columns = SCHEMA["numeric_features"] + SCHEMA["categorical_features"]
    return enriched[ordered_columns]


def group_attrition_rate(df: pd.DataFrame, column: str, label_key: str) -> list[dict[str, Any]]:
    if column not in df.columns:
        return []

    grouped = (
        df.groupby(column)
        .agg(
            total=(TARGET_COLUMN, "count"),
            left=(TARGET_COLUMN, lambda values: int((values == "Yes").sum())),
        )
        .reset_index()
    )
    grouped["rate"] = (grouped["left"] / grouped["total"] * 100).round(2)

    records = []
    for _, row in grouped.iterrows():
        label = row[column]
        if column == "JobLevel":
            label = f"Level {int(label)}"
        records.append(
            {
                label_key: str(label),
                "total": int(row["total"]),
                "left": int(row["left"]),
                "rate": float(row["rate"]),
            }
        )

    if column == "JobLevel":
        return sorted(records, key=lambda item: int(item[label_key].split()[-1]))
    return sorted(records, key=lambda item: item["rate"], reverse=True)


def get_dashboard_summary() -> dict[str, Any]:
    ensure_bootstrap()
    assert METADATA is not None

    df = pd.read_csv(DATA_FILE)
    df = df.drop(columns=[col for col in DROP_COLUMNS if col in df.columns], errors="ignore")

    total = int(len(df))
    left = int((df[TARGET_COLUMN] == "Yes").sum())
    rate = round((left / total) * 100, 2)

    metrics = formatted_metrics()
    best_model = METADATA["best_model_name"]
    best_metrics = metrics[best_model]

    summary = {
        "dataset": {
            "total": total,
            "attrition_count": left,
            "rate": rate,
        },
        "best_model_key": best_model,
        "best_model": title_model_name(best_model),
        "best_metrics": best_metrics,
        "team_members": TEAM_MEMBERS,
        "models": metrics,
        "charts": {
            "by_department": group_attrition_rate(df, "Department", "department"),
            "by_job_level": group_attrition_rate(df, "JobLevel", "level"),
            "by_overtime": group_attrition_rate(df, "OverTime", "overtime"),
            "by_job_role": group_attrition_rate(df, "JobRole", "role"),
        },
        "top_features": FEATURE_IMPORTANCE[:10],
        "model_explanation": MODEL_EXPLANATION[:20],
    }

    return summary


def risk_category(probability: float) -> str:
    score = probability * 100
    if score >= 40:
        return "High"
    if score >= 20:
        return "Medium"
    return "Low"


def model_confidence(probability: float, threshold: float) -> float:
    distance = abs(probability - threshold)
    denominator = max(threshold, 1 - threshold, 0.5)
    confidence = 50 + min(distance / denominator, 1) * 45
    return round(confidence, 1)


def add_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def build_reasons(row: pd.Series, probability: float) -> tuple[list[str], list[str], list[str]]:
    negatives: list[str] = []
    positives: list[str] = []
    recommendations: list[str] = []

    overtime = str(row.get("OverTime", "No"))
    travel = str(row.get("BusinessTravel", "Travel_Rarely"))
    marital = str(row.get("MaritalStatus", "Married"))
    role = str(row.get("JobRole", ""))

    job_satisfaction = float(row.get("JobSatisfaction", 3))
    work_life = float(row.get("WorkLifeBalance", 3))
    environment = float(row.get("EnvironmentSatisfaction", 3))
    income = float(row.get("MonthlyIncome", 0))
    income_vs_role = float(row.get("IncomeVsRoleMedian", 1))
    distance = float(row.get("DistanceFromHome", 0))
    years_company = float(row.get("YearsAtCompany", 0))
    total_years = float(row.get("TotalWorkingYears", 0))
    companies = float(row.get("NumCompaniesWorked", 0))
    promotion_gap = float(row.get("YearsSinceLastPromotion", 0))
    stock_option = float(row.get("StockOptionLevel", 1))

    if overtime == "Yes":
        add_unique(negatives, "OverTime is Yes, a strong attrition signal in the trained model")
        add_unique(recommendations, "Review workload and reduce repeated overtime exposure")
    else:
        add_unique(positives, "No overtime pressure")

    if travel == "Travel_Frequently":
        add_unique(negatives, "Frequent business travel may increase fatigue and retention risk")
        add_unique(recommendations, "Balance travel schedule or add recovery flexibility")

    if job_satisfaction <= 2:
        add_unique(negatives, f"Job satisfaction is low ({int(job_satisfaction)}/4)")
        add_unique(recommendations, "Discuss role fit, manager support, and engagement issues")
    else:
        add_unique(positives, f"Job satisfaction is healthy ({int(job_satisfaction)}/4)")

    if work_life <= 2:
        add_unique(negatives, f"Work-life balance is weak ({int(work_life)}/4)")
        add_unique(recommendations, "Offer scheduling flexibility and workload balancing")
    else:
        add_unique(positives, f"Work-life balance is acceptable ({int(work_life)}/4)")

    if environment <= 2:
        add_unique(negatives, f"Environment satisfaction is low ({int(environment)}/4)")
        add_unique(recommendations, "Improve team environment and local workplace support")
    else:
        add_unique(positives, "Work environment satisfaction is stable")

    if income_vs_role < 0.9:
        add_unique(negatives, "Monthly income is below the median for this job role")
        add_unique(recommendations, "Run a compensation review against role and level medians")
    elif income_vs_role >= 1.05:
        add_unique(positives, "Monthly income is competitive for this job role")

    if distance > 20:
        add_unique(negatives, f"Distance from home is high ({int(distance)} km)")
        add_unique(recommendations, "Consider hybrid work or commute support")
    elif distance <= 10:
        add_unique(positives, "Commute distance is manageable")

    if years_company < 2:
        add_unique(negatives, "Short company tenure may indicate early-stage retention risk")
        add_unique(recommendations, "Use onboarding check-ins and career path clarity")
    elif years_company >= 5:
        add_unique(positives, "Established company tenure")

    if total_years >= 8:
        add_unique(positives, "Strong overall work experience")
    elif total_years < 3:
        add_unique(negatives, "Limited total work experience can make role fit more volatile")

    if companies >= 4:
        add_unique(negatives, "Multiple previous companies indicate switching history")
        add_unique(recommendations, "Discuss career goals and retention expectations")

    if promotion_gap > 4:
        add_unique(negatives, "Long gap since last promotion")
        add_unique(recommendations, "Plan growth conversation and promotion readiness")

    if stock_option >= 2:
        add_unique(positives, "Stock option level supports retention")
    elif stock_option == 0 and marital == "Single":
        add_unique(negatives, "No stock option support with a more mobile employee profile")

    if role in {"Research Director", "Manager"}:
        add_unique(positives, "Senior role profile historically has lower attrition")

    if probability < 0.18:
        add_unique(positives, "Overall model probability is below the dataset baseline risk band")

    if not negatives:
        add_unique(negatives, "No major negative driver detected in the entered profile")

    if not positives:
        add_unique(positives, "No strong positive retention driver detected")

    if not recommendations:
        add_unique(recommendations, "Maintain engagement rhythm and monitor quarterly")

    return negatives[:5], positives[:5], recommendations[:4]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/config")
def api_config():
    ensure_bootstrap()
    return jsonify(
        {
            "team_members": TEAM_MEMBERS,
            "schema": SCHEMA,
            "summary": get_dashboard_summary(),
        }
    )


@app.route("/api/metrics")
def api_metrics():
    ensure_bootstrap()
    assert METADATA is not None
    return jsonify(
        {
            "best_model": METADATA["best_model_name"],
            "metrics": formatted_metrics(),
            "feature_importance": FEATURE_IMPORTANCE,
            "model_explanation": MODEL_EXPLANATION,
        }
    )


@app.route("/api/summary")
def api_summary():
    return jsonify(get_dashboard_summary())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    ensure_bootstrap()
    assert METADATA is not None

    payload = request.get_json(force=True)
    employee_df = build_employee_row(payload)

    probability = float(MODEL.predict_proba(employee_df)[0][1])

    best_model = METADATA["best_model_name"]
    threshold = float(METADATA.get("thresholds", {}).get(best_model, 0.5))
    predicted_attrition = probability >= threshold

    negatives, positives, recommendations = build_reasons(employee_df.iloc[0], probability)

    score = round(probability * 100, 1)
    level = risk_category(probability)
    confidence = model_confidence(probability, threshold)

    return jsonify(
        {
            "prediction": "Not Likely to Stay" if predicted_attrition else "Likely to Stay",
            "score": score,
            "level": level,
            "confidence": confidence,
            "threshold": round(threshold * 100, 1),
            "base_probability": score,
            "adjusted_probability": score,
            "model_name": title_model_name(best_model),
            "negative_factors": negatives,
            "positive_factors": positives,
            "recommendations": recommendations,
            "explanation": (
                "Probability is produced by the trained ML pipeline. "
                "The factor lists translate the entered profile into HR-readable drivers."
            ),
        }
    )


def validate_artifacts() -> None:
    required = [
        ARTIFACT_DIR / "best_model.joblib",
        ARTIFACT_DIR / "metrics.json",
        ARTIFACT_DIR / "model_metadata.json",
        ARTIFACT_DIR / "schema.json",
        ARTIFACT_DIR / "salary_reference.json",
        DATA_FILE,
    ]

    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))


if __name__ == "__main__":
    validate_artifacts()
    bootstrap()

    print("=" * 60)
    print("Employee Attrition Risk Analysis")
    print("GLA University - Final Year Project")
    print("Server: http://localhost:5000")
    print("=" * 60)

    app.run(host="127.0.0.1", port=5000, debug=True)