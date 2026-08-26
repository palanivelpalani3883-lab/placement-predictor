from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "placement_dataset.csv"
MODEL_PATH = BASE_DIR / "placement_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"


def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError("Dataset not found. Please generate the dataset first.")
    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset shape: {df.shape}")
    print("Missing values:")
    print(df.isnull().sum())
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Data types:\n{df.dtypes}")
    return df


def train_and_evaluate() -> dict:
    df = load_dataset()
    predictive_cols = [
        "age", "gender", "degree", "branch", "cgpa", "attendance_percentage", "backlogs",
        "aptitude_score", "coding_score", "technical_score", "communication_score",
        "english_score", "dsa_score", "projects_count", "major_projects",
        "internship_months", "certifications_count", "hackathon_participation",
        "github_projects", "leetcode_problems", "resume_score", "mock_interview_score",
        "group_discussion_score", "logical_reasoning_score", "quantitative_aptitude_score",
        "verbal_ability_score", "soft_skills_score", "academic_consistency",
        "placement_training_attendance"
    ]
    target_col = "placement_readiness"
    feature_frame = df[predictive_cols].copy()
    labels = df[target_col].copy()

    if feature_frame.isnull().any().any():
        raise ValueError("Dataset still contains missing values after validation.")

    X_train, X_test, y_train, y_test = train_test_split(
        feature_frame,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )

    print(f"Class distribution:\n{labels.value_counts()}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    numeric_cols = feature_frame.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [col for col in feature_frame.columns if col not in numeric_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=7),
    }

    results = []
    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        conf_matrix = confusion_matrix(y_test, y_pred, labels=["Not Ready", "Needs Improvement", "Placement Ready"])

        result = {
            "model": name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": conf_matrix,
            "pipeline": pipeline,
        }
        results.append(result)

        print(
            f"Model Accuracy Precision Recall F1\n"
            f"{name}: {accuracy:.4f} {precision:.4f} {recall:.4f} {f1:.4f}"
        )
        print(f"Confusion Matrix for {name}:\n{conf_matrix}")

    best_result = max(results, key=lambda item: item["f1"])
    print(f"Best Model: {best_result['model']}")

    scaler_bundle = {
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "feature_columns": predictive_cols,
    }
    joblib.dump(scaler_bundle, SCALER_PATH)

    model_bundle = {
        "pipeline": best_result["pipeline"],
        "feature_columns": predictive_cols,
        "target_column": target_col,
        "models": {result["model"]: result for result in results},
    }
    joblib.dump(model_bundle, MODEL_PATH)

    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved scaler metadata to: {SCALER_PATH}")

    return best_result


if __name__ == "__main__":
    train_and_evaluate()
