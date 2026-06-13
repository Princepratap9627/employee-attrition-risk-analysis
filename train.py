from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
EDA_DIR = ARTIFACT_DIR / "eda"
MPL_CONFIG_DIR = ARTIFACT_DIR / "matplotlib-cache"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "Attrition"
DROP_COLUMNS = ["EmployeeCount", "StandardHours", "EmployeeNumber", "Over18"]
RANDOM_STATE = 42

SALARY_FEATURES = [
    "IncomeToJobLevel",
    "IncomeVsRoleMedian",
    "IncomeVsLevelMedian",
    "IncomeGapFromRoleMedian",
    "IncomeGapFromLevelMedian",
    "IncomeBelowRoleMedian",
    "IncomeBelowLevelMedian",
]


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.drop(columns=[col for col in DROP_COLUMNS if col in df.columns], errors="ignore")
    df = df.drop_duplicates().copy()

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dataset must contain '{TARGET_COLUMN}' column.")

    normalized = df[TARGET_COLUMN].astype(str).str.strip().str.lower()
    unexpected = sorted(set(normalized.unique()) - {"yes", "no"})
    if unexpected:
        raise ValueError(f"Unexpected target values found: {unexpected}")

    df[TARGET_COLUMN] = normalized.map({"yes": 1, "no": 0}).astype(int)
    return df


def build_salary_reference(df: pd.DataFrame) -> dict[str, Any]:
    global_median = float(df["MonthlyIncome"].median())
    role_medians = df.groupby("JobRole")["MonthlyIncome"].median().astype(float).to_dict()
    level_medians = df.groupby("JobLevel")["MonthlyIncome"].median().astype(float).to_dict()

    return {
        "global_median_monthly_income": global_median,
        "role_medians": {str(key): float(value) for key, value in role_medians.items()},
        "level_medians": {str(key): float(value) for key, value in level_medians.items()},
    }


def add_salary_features(df: pd.DataFrame, salary_reference: dict[str, Any]) -> pd.DataFrame:
    enriched = df.copy()

    monthly_income = enriched["MonthlyIncome"].astype(float)
    job_level = enriched["JobLevel"].replace(0, 1).astype(float)
    fallback = float(salary_reference["global_median_monthly_income"])

    role_median = (
        enriched["JobRole"]
        .astype(str)
        .map(salary_reference["role_medians"])
        .fillna(fallback)
        .astype(float)
    )
    level_median = (
        enriched["JobLevel"]
        .astype(str)
        .map(salary_reference["level_medians"])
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


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    x = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)
    return x, y


def build_preprocessor(x: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_features = x.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = x.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_one_hot_encoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor, numeric_features, categorical_features


def make_eda_plots(df: pd.DataFrame) -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    label_df = df.copy()
    label_df["AttritionLabel"] = label_df[TARGET_COLUMN].map({1: "Yes", 0: "No"})

    plt.figure(figsize=(7, 5))
    sns.countplot(data=label_df, x="AttritionLabel", hue="AttritionLabel", legend=False)
    plt.title("Attrition Distribution")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "attrition_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.histplot(data=label_df, x="Age", hue="AttritionLabel", bins=15, kde=True)
    plt.title("Attrition vs Age")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "attrition_vs_age.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=label_df, x="AttritionLabel", y="MonthlyIncome")
    plt.title("Attrition vs Monthly Income")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "attrition_vs_monthly_income.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.countplot(data=label_df, x="OverTime", hue="AttritionLabel")
    plt.title("Attrition vs Overtime")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "attrition_vs_overtime.png", dpi=160)
    plt.close()

    role_rate = (
        label_df.groupby("JobRole")[TARGET_COLUMN]
        .mean()
        .mul(100)
        .sort_values(ascending=True)
        .reset_index(name="AttritionRate")
    )
    plt.figure(figsize=(9, 6))
    sns.barplot(data=role_rate, y="JobRole", x="AttritionRate", hue="JobRole", legend=False)
    plt.title("Attrition Rate by Job Role")
    plt.xlabel("Attrition Rate (%)")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "attrition_vs_job_role.png", dpi=160)
    plt.close()

    numeric = label_df.select_dtypes(include=["number"]).corr(numeric_only=True)
    plt.figure(figsize=(12, 9))
    sns.heatmap(numeric, cmap="Blues", center=0, linewidths=.2)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()


def base_models() -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(
            class_weight={0: 1, 1: 3},
            max_iter=5000,
            C=0.5,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=10,
            min_samples_leaf=2,
            class_weight={0: 1, 1: 4},
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            random_state=RANDOM_STATE,
        ),
    }


def make_calibrated_classifier(pipeline: Pipeline) -> CalibratedClassifierCV:
    try:
        return CalibratedClassifierCV(estimator=pipeline, method="sigmoid", cv=3)
    except TypeError:
        return CalibratedClassifierCV(base_estimator=pipeline, method="sigmoid", cv=3)


def train_models(x_train: pd.DataFrame, y_train: pd.Series, preprocessor: ColumnTransformer) -> dict[str, Any]:
    trained = {}

    for name, model in base_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", model),
            ]
        )
        calibrated = make_calibrated_classifier(pipeline)
        calibrated.fit(x_train, y_train)
        trained[name] = calibrated
        print(f"{name} trained with probability calibration.")

    return trained


def tune_threshold(model: Any, x_val: pd.DataFrame, y_val: pd.Series) -> tuple[float, dict[str, float]]:
    probabilities = model.predict_proba(x_val)[:, 1]

    candidates = [round(value / 100, 2) for value in range(10, 71)]
    best_threshold = 0.40
    best_score = -1.0
    best_metrics: dict[str, float] = {}

    for threshold in candidates:
        pred = (probabilities >= threshold).astype(int)
        precision = precision_score(y_val, pred, zero_division=0)
        recall = recall_score(y_val, pred, zero_division=0)
        f1 = f1_score(y_val, pred, zero_division=0)

        # Recall is weighted higher because missing a real attrition case is costly.
        score = (0.65 * recall) + (0.35 * f1)

        if score > best_score:
            best_score = score
            best_threshold = threshold
            best_metrics = {
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
            }

    return best_threshold, best_metrics


def evaluate_models(
    models: dict[str, Any],
    x_test: pd.DataFrame,
    y_test: pd.Series,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    metrics = {}

    for name, model in models.items():
        probabilities = model.predict_proba(x_test)[:, 1]
        pred = (probabilities >= thresholds[name]).astype(int)

        metrics[name] = {
            "threshold": thresholds[name],
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1_score": f1_score(y_test, pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(
                y_test,
                pred,
                target_names=["No Attrition", "Attrition"],
                zero_division=0,
                output_dict=True,
            ),
        }

    return metrics


def get_feature_names(pipeline: Pipeline) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    try:
        return [str(name) for name in preprocessor.get_feature_names_out()]
    except Exception:
        numeric = preprocessor.transformers_[0][2]
        categorical = preprocessor.transformers_[1][2]
        return list(numeric) + list(categorical)


def save_feature_importance(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: ColumnTransformer,
) -> None:
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=500,
                    max_depth=10,
                    min_samples_leaf=2,
                    class_weight={0: 1, 1: 4},
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipeline.fit(x_train, y_train)

    names = get_feature_names(rf_pipeline)
    importances = rf_pipeline.named_steps["model"].feature_importances_
    rows = sorted(zip(names, importances), key=lambda item: item[1], reverse=True)

    frame = pd.DataFrame(rows, columns=["feature", "importance"])
    frame.to_csv(ARTIFACT_DIR / "feature_importance.csv", index=False)


def save_model_explanation(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: ColumnTransformer,
) -> None:
    logistic_pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            (
                "model",
                LogisticRegression(
                    class_weight={0: 1, 1: 3},
                    max_iter=5000,
                    C=0.5,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    logistic_pipeline.fit(x_train, y_train)

    names = get_feature_names(logistic_pipeline)
    coefficients = logistic_pipeline.named_steps["model"].coef_[0]
    rows = []
    for feature, effect in zip(names, coefficients):
        rows.append(
            {
                "model": "logistic_regression",
                "feature": feature,
                "effect": float(effect),
                "absolute_effect": abs(float(effect)),
                "effect_type": "logistic_coefficient",
            }
        )

    frame = pd.DataFrame(rows).sort_values("absolute_effect", ascending=False)
    frame.to_csv(ARTIFACT_DIR / "model_explanation.csv", index=False)


def save_schema(
    x: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    raw_numeric_features: list[str],
    raw_categorical_features: list[str],
    csv_path: Path,
) -> None:
    schema: dict[str, Any] = {
        "data_file": csv_path.name,
        "target_column": TARGET_COLUMN,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "raw_numeric_features": raw_numeric_features,
        "raw_categorical_features": raw_categorical_features,
        "engineered_features": SALARY_FEATURES,
        "feature_defaults": {},
        "categorical_options": {},
    }

    for col in numeric_features:
        schema["feature_defaults"][col] = float(x[col].median())

    for col in categorical_features:
        options = sorted(x[col].dropna().astype(str).unique().tolist())
        schema["categorical_options"][col] = options
        schema["feature_defaults"][col] = options[0] if options else ""

    (ARTIFACT_DIR / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")


def save_salary_reference(salary_reference: dict[str, Any]) -> None:
    (ARTIFACT_DIR / "salary_reference.json").write_text(
        json.dumps(salary_reference, indent=2),
        encoding="utf-8",
    )


def save_metrics(metrics: dict[str, Any]) -> None:
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def save_model_metadata(metrics: dict[str, Any], thresholds: dict[str, float]) -> str:
    best_model = max(metrics, key=lambda name: (metrics[name]["recall"], metrics[name]["f1_score"]))
    metadata = {
        "best_model_name": best_model,
        "thresholds": thresholds,
        "selection_metric": "recall_priority",
        "probability_calibration": "sigmoid_calibrated_cv3",
    }
    (ARTIFACT_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return best_model


def default_data_path() -> Path:
    candidates = [
        BASE_DIR / "WA_Fn-UseC_-HR-Employee-Attrition.csv",
        BASE_DIR / "WA_Fn-UseC-HR-Employee-Attrition.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_path())
    args = parser.parse_args()

    csv_path = args.data if args.data.is_absolute() else BASE_DIR / args.data
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_and_clean_data(csv_path)
    make_eda_plots(raw_df)

    raw_x, _ = split_features_target(raw_df)
    raw_numeric_features = raw_x.select_dtypes(include=["number"]).columns.tolist()
    raw_categorical_features = raw_x.select_dtypes(exclude=["number"]).columns.tolist()

    salary_reference = build_salary_reference(raw_df)
    df = add_salary_features(raw_df, salary_reference)
    x, y = split_features_target(df)

    preprocessor, numeric_features, categorical_features = build_preprocessor(x)

    x_train_full, x_test, y_train_full, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=0.2,
        stratify=y_train_full,
        random_state=RANDOM_STATE,
    )

    models = train_models(x_train, y_train, preprocessor)

    thresholds = {}
    for model_name, model in models.items():
        threshold, _ = tune_threshold(model, x_val, y_val)
        thresholds[model_name] = threshold

    metrics = evaluate_models(models, x_test, y_test, thresholds)

    for name, model in models.items():
        joblib.dump(model, ARTIFACT_DIR / f"{name}_model.joblib")

    save_feature_importance(x_train_full, y_train_full, preprocessor)
    save_model_explanation(x_train_full, y_train_full, preprocessor)
    save_salary_reference(salary_reference)
    save_schema(
        x,
        numeric_features,
        categorical_features,
        raw_numeric_features,
        raw_categorical_features,
        csv_path,
    )
    save_metrics(metrics)
    best_model = save_model_metadata(metrics, thresholds)
    joblib.dump(models[best_model], ARTIFACT_DIR / "best_model.joblib")

    print("\nTraining complete.")
    print(f"Best model: {best_model}")
    for name, values in metrics.items():
        print(
            f"{name}: "
            f"Acc={values['accuracy']:.3f} | "
            f"Precision={values['precision']:.3f} | "
            f"Recall={values['recall']:.3f} | "
            f"F1={values['f1_score']:.3f} | "
            f"Threshold={values['threshold']:.2f}"
        )


if __name__ == "__main__":
    main()