"""Generate a realistic synthetic dataset for the Placement Readiness Predictor."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "placement_dataset.csv"


def clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def generate_dataset(num_records: int = 1800, random_seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)

    degree_choices = ["B.Tech", "B.E", "MCA", "B.Sc", "BCA", "B.Com"]
    branch_choices = [
        "Computer Science",
        "Information Technology",
        "Electronics",
        "Mechanical",
        "Civil",
        "Electrical",
        "AI & Data Science",
        "Core"
    ]
    gender_choices = ["Male", "Female", "Other"]

    records = []

    for idx in range(1, num_records + 1):
        age = int(round(rng.normal(21.2, 1.8)))
        age = clip(age, 18, 28)

        degree = rng.choice(degree_choices)
        branch = rng.choice(branch_choices)
        gender = rng.choice(gender_choices)

        cgpa = rng.normal(7.5, 1.2)
        cgpa = clip(cgpa, 4.0, 9.8)

        attendance = rng.normal(82, 11)
        attendance = clip(attendance, 45, 99)

        backlogs = int(rng.integers(0, 6))

        aptitude_score = rng.normal(68, 15)
        aptitude_score = clip(aptitude_score, 25, 99)

        coding_score = rng.normal(67, 18)
        coding_score = clip(coding_score, 20, 99)

        technical_score = rng.normal(70, 16)
        technical_score = clip(technical_score, 25, 99)

        communication_score = rng.normal(65, 16)
        communication_score = clip(communication_score, 20, 99)

        english_score = rng.normal(70, 14)
        english_score = clip(english_score, 25, 99)

        dsa_score = rng.normal(64, 18)
        dsa_score = clip(dsa_score, 15, 99)

        projects_count = int(round(rng.normal(2.5, 1.7)))
        projects_count = clip(projects_count, 0, 8)

        major_projects = int(round(rng.normal(0.9, 0.9)))
        major_projects = clip(major_projects, 0, 4)

        internship_months = int(round(rng.normal(3.5, 4.0)))
        internship_months = clip(internship_months, 0, 18)

        certifications_count = int(round(rng.normal(2.2, 2.5)))
        certifications_count = clip(certifications_count, 0, 10)

        hackathon_participation = int(round(rng.normal(1.4, 1.3)))
        hackathon_participation = clip(hackathon_participation, 0, 6)

        github_projects = int(round(rng.normal(5.5, 4.0)))
        github_projects = clip(github_projects, 0, 25)

        leetcode_problems = int(round(rng.normal(120, 95)))
        leetcode_problems = clip(leetcode_problems, 0, 500)

        resume_score = rng.normal(68, 15)
        resume_score = clip(resume_score, 25, 99)

        mock_interview_score = rng.normal(62, 18)
        mock_interview_score = clip(mock_interview_score, 15, 99)

        group_discussion_score = rng.normal(64, 17)
        group_discussion_score = clip(group_discussion_score, 15, 99)

        logical_reasoning_score = rng.normal(69, 14)
        logical_reasoning_score = clip(logical_reasoning_score, 20, 99)

        quantitative_aptitude_score = rng.normal(68, 15)
        quantitative_aptitude_score = clip(quantitative_aptitude_score, 20, 99)

        verbal_ability_score = rng.normal(66, 14)
        verbal_ability_score = clip(verbal_ability_score, 20, 99)

        soft_skills_score = rng.normal(63, 16)
        soft_skills_score = clip(soft_skills_score, 20, 99)

        academic_consistency = rng.normal(78, 12)
        academic_consistency = clip(academic_consistency, 45, 99)

        placement_training_attendance = rng.normal(74, 18)
        placement_training_attendance = clip(placement_training_attendance, 15, 99)

        # Build a realistic readiness signal using multiple academic and skill factors.
        readiness_signal = (
            0.18 * cgpa * 10
            + 0.12 * aptitude_score
            + 0.18 * coding_score
            + 0.16 * technical_score
            + 0.12 * communication_score
            + 0.10 * mock_interview_score
            + 0.08 * dsa_score
            + 0.08 * resume_score
            + 0.09 * projects_count * 12
            + 0.07 * internship_months * 5
            + 0.06 * certifications_count * 8
            + 0.06 * hackathon_participation * 10
            + 0.05 * academic_consistency
            + 0.04 * placement_training_attendance
            - 0.10 * (backlogs * 12)
            - 0.10 * max(0, 100 - attendance)
            - 0.06 * max(0, 100 - english_score)
            + rng.normal(0, 7)
        )

        readiness_score = clip(round(readiness_signal), 0, 100)

        if readiness_score < 50:
            placement_readiness = "Not Ready"
        elif readiness_score < 70:
            placement_readiness = "Needs Improvement"
        else:
            placement_readiness = "Placement Ready"

        records.append(
            {
                "student_id": f"STU{idx:04d}",
                "age": age,
                "gender": gender,
                "degree": degree,
                "branch": branch,
                "cgpa": round(cgpa, 2),
                "attendance_percentage": round(attendance, 2),
                "backlogs": backlogs,
                "aptitude_score": round(aptitude_score, 2),
                "coding_score": round(coding_score, 2),
                "technical_score": round(technical_score, 2),
                "communication_score": round(communication_score, 2),
                "english_score": round(english_score, 2),
                "dsa_score": round(dsa_score, 2),
                "projects_count": projects_count,
                "major_projects": major_projects,
                "internship_months": internship_months,
                "certifications_count": certifications_count,
                "hackathon_participation": hackathon_participation,
                "github_projects": github_projects,
                "leetcode_problems": leetcode_problems,
                "resume_score": round(resume_score, 2),
                "mock_interview_score": round(mock_interview_score, 2),
                "group_discussion_score": round(group_discussion_score, 2),
                "logical_reasoning_score": round(logical_reasoning_score, 2),
                "quantitative_aptitude_score": round(quantitative_aptitude_score, 2),
                "verbal_ability_score": round(verbal_ability_score, 2),
                "soft_skills_score": round(soft_skills_score, 2),
                "academic_consistency": round(academic_consistency, 2),
                "placement_training_attendance": round(placement_training_attendance, 2),
                "placement_readiness_score": readiness_score,
                "placement_readiness": placement_readiness,
            }
        )

    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    dataset = generate_dataset()
    dataset.to_csv(DATASET_PATH, index=False)
    print("Synthetic Placement Readiness Dataset")
    print(f"Saved dataset to: {DATASET_PATH}")
    print(f"Dataset shape: {dataset.shape}")
    print(dataset.head().to_string(index=False))
