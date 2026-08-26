from __future__ import annotations

import math
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "placement_model.pkl"


def load_model_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file missing. Please train the model first.")
    return joblib.load(MODEL_PATH)


def build_feature_row(form_data: dict, feature_columns: list[str]) -> pd.DataFrame:
    record = {}
    for column in feature_columns:
        raw_value = form_data.get(column)
        if raw_value is None or raw_value == "":
            raise ValueError(f"Missing value for {column}.")

        if column in {"degree", "branch", "gender"}:
            record[column] = str(raw_value).strip()
        else:
            try:
                numeric_value = float(raw_value)
            except ValueError as exc:
                raise ValueError(f"Invalid numeric value for {column}.") from exc
            record[column] = numeric_value

    for key in ["student_id", "placement_readiness", "placement_readiness_score"]:
        record.pop(key, None)

    return pd.DataFrame([record], columns=feature_columns)


def determine_score(prediction: str, confidence: float) -> int:
    confidence_ratio = confidence / 100.0
    if prediction == "Not Ready":
        return max(0, min(49, int(round((1 - confidence_ratio) * 49))))
    if prediction == "Needs Improvement":
        return max(50, min(69, int(round(50 + confidence_ratio * 19))))
    return max(70, min(100, int(round(70 + confidence_ratio * 30))))


def generate_strengths(profile: dict) -> list[str]:
    strengths = []
    if profile.get("cgpa", 0) >= 7.5:
        strengths.append("Strong academic performance")
    if profile.get("coding_score", 0) >= 70:
        strengths.append("Good coding ability")
    if profile.get("technical_score", 0) >= 70:
        strengths.append("Strong technical foundation")
    if profile.get("aptitude_score", 0) >= 70:
        strengths.append("Good aptitude skills")
    if profile.get("communication_score", 0) >= 65:
        strengths.append("Effective communication skills")
    if profile.get("projects_count", 0) >= 2:
        strengths.append("Practical project experience")
    if profile.get("internship_months", 0) > 0:
        strengths.append("Internship exposure")
    if profile.get("mock_interview_score", 0) >= 60:
        strengths.append("Good mock interview readiness")
    if not strengths:
        strengths.append("Consistent effort and learning mindset")
    return strengths[:4]


def generate_weaknesses(profile: dict) -> list[str]:
    weaknesses = []
    if profile.get("cgpa", 0) < 6.5:
        weaknesses.append("CGPA improvement")
    if profile.get("coding_score", 0) < 55:
        weaknesses.append("Coding practice")
    if profile.get("dsa_score", 0) < 55:
        weaknesses.append("DSA preparation")
    if profile.get("aptitude_score", 0) < 55:
        weaknesses.append("Aptitude preparation")
    if profile.get("communication_score", 0) < 55:
        weaknesses.append("Communication skills")
    if profile.get("mock_interview_score", 0) < 55:
        weaknesses.append("Mock interview performance")
    if profile.get("projects_count", 0) < 2:
        weaknesses.append("Project portfolio")
    if profile.get("resume_score", 0) < 60:
        weaknesses.append("Resume quality")
    if not weaknesses:
        weaknesses.append("Need for additional practical exposure")
    return weaknesses[:4]


def generate_recommendations(profile: dict) -> list[str]:
    recommendations = []

    if profile.get("coding_score", 0) < 50:
        recommendations.append("Improve programming practice and solve beginner/intermediate coding problems.")
    if profile.get("dsa_score", 0) < 50:
        recommendations.append("Focus on arrays, strings, linked lists, stacks, queues, trees and basic algorithms.")
    if profile.get("aptitude_score", 0) < 50:
        recommendations.append("Practice quantitative aptitude and logical reasoning regularly.")
    if profile.get("communication_score", 0) < 50:
        recommendations.append("Practice technical explanation, self-introduction and communication exercises.")
    if profile.get("mock_interview_score", 0) < 50:
        recommendations.append("Attend regular mock interviews to improve confidence and clarity.")
    if profile.get("projects_count", 0) < 2:
        recommendations.append("Build at least one additional practical project to strengthen your profile.")
    if profile.get("internship_months", 0) == 0:
        recommendations.append("Consider gaining practical experience through internships or real-world projects.")
    if profile.get("resume_score", 0) < 60:
        recommendations.append("Improve your resume structure, project descriptions and technical skill presentation.")
    if profile.get("english_score", 0) < 60:
        recommendations.append("Work on English fluency and verbal communication for interviews and GD rounds.")
    if not recommendations:
        recommendations.append("Continue building depth in DSA, communication and domain-focused projects.")

    return recommendations[:5]


def predict_profile(form_data: dict) -> dict:
    bundle = load_model_bundle()
    feature_columns = bundle.get("feature_columns", [])
    if not feature_columns:
        raise ValueError("Feature list missing from trained model bundle.")

    feature_row = build_feature_row(form_data, feature_columns)
    pipeline = bundle["pipeline"]
    model = pipeline.named_steps["model"]
    class_order = list(model.classes_)

    prediction = pipeline.predict(feature_row)[0]
    prediction_probabilities = pipeline.predict_proba(feature_row)[0]
    confidence = round(float(max(prediction_probabilities)) * 100, 1)
    readiness_score = determine_score(prediction, confidence)

    status_text = str(prediction).upper()
    result = {
        "prediction": prediction,
        "status_text": status_text,
        "confidence": confidence,
        "readiness_score": readiness_score,
        "strengths": generate_strengths(form_data),
        "weaknesses": generate_weaknesses(form_data),
        "recommendations": generate_recommendations(form_data),
        "probabilities": {
            label: round(float(prediction_probabilities[class_order.index(label)]) * 100, 1)
            for label in class_order
        },
    }
    return result
