from __future__ import annotations

import sqlite3
import os
from datetime import datetime
from functools import wraps
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from predict import predict_profile

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "database" / "placement.db"

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "placement-readiness-local-secret")


@app.context_processor
def inject_site_assets() -> dict:
    return {
        "hero_image_exists": (BASE_DIR / "static" / "images" / "placement-ai-hero.png").is_file(),
    }


def init_db() -> None:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DATABASE_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            degree TEXT,
            branch TEXT,
            cgpa REAL,
            attendance INTEGER,
            backlogs INTEGER,
            aptitude_score REAL,
            coding_score REAL,
            technical_score REAL,
            communication_score REAL,
            projects_count INTEGER,
            internship_months INTEGER,
            certifications_count INTEGER,
            mock_interview_score REAL,
            placement_readiness_score INTEGER,
            placement_readiness TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to view the dashboard.", "warning")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped_view


def validate_numeric(value: str, field_name: str, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid number.") from exc

    if number < minimum or number > maximum:
        raise ValueError(f"{field_name} must be between {minimum} and {maximum}.")
    return number


def validate_integer(value: str, field_name: str, minimum: int = 0) -> int:
    try:
        number = int(float(value))
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid integer.") from exc

    if number < minimum:
        raise ValueError(f"{field_name} cannot be less than {minimum}.")
    return number


def validate_profile(form_data: dict) -> dict:
    required_fields = [
        "age", "degree", "branch", "gender", "cgpa", "attendance_percentage", "backlogs",
        "aptitude_score", "coding_score", "technical_score", "communication_score",
        "english_score", "dsa_score", "projects_count", "major_projects",
        "internship_months", "certifications_count", "hackathon_participation",
        "github_projects", "leetcode_problems", "resume_score", "mock_interview_score",
        "group_discussion_score", "logical_reasoning_score", "quantitative_aptitude_score",
        "verbal_ability_score", "soft_skills_score", "academic_consistency",
        "placement_training_attendance"
    ]

    if not form_data:
        raise ValueError("Please fill the form before submitting.")

    for field in required_fields:
        if field not in form_data or form_data[field] in (None, ""):
            raise ValueError(f"Please provide a value for {field.replace('_', ' ').title()}.")

    validated = {}
    validated["age"] = validate_integer(form_data["age"], "Age", 18)
    validated["degree"] = str(form_data["degree"]).strip()
    validated["branch"] = str(form_data["branch"]).strip()
    validated["gender"] = str(form_data["gender"]).strip()

    validated["cgpa"] = validate_numeric(form_data["cgpa"], "CGPA", 0, 10)
    validated["attendance_percentage"] = validate_numeric(form_data["attendance_percentage"], "Attendance", 0, 100)
    validated["backlogs"] = validate_integer(form_data["backlogs"], "Backlogs", 0)
    validated["aptitude_score"] = validate_numeric(form_data["aptitude_score"], "Aptitude Score", 0, 100)
    validated["coding_score"] = validate_numeric(form_data["coding_score"], "Coding Score", 0, 100)
    validated["technical_score"] = validate_numeric(form_data["technical_score"], "Technical Score", 0, 100)
    validated["communication_score"] = validate_numeric(form_data["communication_score"], "Communication Score", 0, 100)
    validated["english_score"] = validate_numeric(form_data["english_score"], "English Score", 0, 100)
    validated["dsa_score"] = validate_numeric(form_data["dsa_score"], "DSA Score", 0, 100)
    validated["projects_count"] = validate_integer(form_data["projects_count"], "Projects Count", 0)
    validated["major_projects"] = validate_integer(form_data["major_projects"], "Major Projects", 0)
    validated["internship_months"] = validate_integer(form_data["internship_months"], "Internship Months", 0)
    validated["certifications_count"] = validate_integer(form_data["certifications_count"], "Certifications", 0)
    validated["hackathon_participation"] = validate_integer(form_data["hackathon_participation"], "Hackathon Participation", 0)
    validated["github_projects"] = validate_integer(form_data["github_projects"], "GitHub Projects", 0)
    validated["leetcode_problems"] = validate_integer(form_data["leetcode_problems"], "LeetCode Problems", 0)
    validated["resume_score"] = validate_numeric(form_data["resume_score"], "Resume Score", 0, 100)
    validated["mock_interview_score"] = validate_numeric(form_data["mock_interview_score"], "Mock Interview Score", 0, 100)
    validated["group_discussion_score"] = validate_numeric(form_data["group_discussion_score"], "Group Discussion Score", 0, 100)
    validated["logical_reasoning_score"] = validate_numeric(form_data["logical_reasoning_score"], "Logical Reasoning Score", 0, 100)
    validated["quantitative_aptitude_score"] = validate_numeric(form_data["quantitative_aptitude_score"], "Quantitative Aptitude", 0, 100)
    validated["verbal_ability_score"] = validate_numeric(form_data["verbal_ability_score"], "Verbal Ability", 0, 100)
    validated["soft_skills_score"] = validate_numeric(form_data["soft_skills_score"], "Soft Skills Score", 0, 100)
    validated["academic_consistency"] = validate_numeric(form_data["academic_consistency"], "Academic Consistency", 0, 100)
    validated["placement_training_attendance"] = validate_numeric(form_data["placement_training_attendance"], "Placement Training Attendance", 0, 100)

    return validated


def insert_prediction_to_db(record: dict) -> None:
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO students (
            timestamp, degree, branch, cgpa, attendance, backlogs, aptitude_score,
            coding_score, technical_score, communication_score, projects_count,
            internship_months, certifications_count, mock_interview_score,
            placement_readiness_score, placement_readiness
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            record.get("degree"),
            record.get("branch"),
            record.get("cgpa"),
            record.get("attendance_percentage"),
            record.get("backlogs"),
            record.get("aptitude_score"),
            record.get("coding_score"),
            record.get("technical_score"),
            record.get("communication_score"),
            record.get("projects_count"),
            record.get("internship_months"),
            record.get("certifications_count"),
            record.get("mock_interview_score"),
            record.get("readiness_score"),
            record.get("prediction"),
        ),
    )
    conn.commit()
    conn.close()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not email or not password:
            return render_template("login.html", error="Email and password are required.", email=email)

        conn = sqlite3.connect(DATABASE_PATH)
        user = conn.execute(
            "SELECT id, name, password_hash FROM users WHERE email = ?", (email,)
        ).fetchone()

        if user is None:
            cursor = conn.execute(
                "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (email.split("@")[0].replace(".", " ").title(), email, generate_password_hash(password), datetime.now().isoformat()),
            )
            conn.commit()
            user = (cursor.lastrowid, email.split("@")[0].replace(".", " ").title(), "")
        elif not check_password_hash(user[2], password):
            conn.close()
            return render_template("login.html", error="Invalid email or password.", email=email)
        conn.close()

        session.clear()
        session["user_id"] = user[0]
        session["user_name"] = user[1]
        destination = request.args.get("next") or url_for("predict")
        return redirect(destination)

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or not password:
            return render_template("register.html", error="All fields are required.", name=name, email=email)
        if len(password) < 8:
            return render_template("register.html", error="Password must be at least 8 characters.", name=name, email=email)
        if password != confirm_password:
            return render_template("register.html", error="Passwords do not match.", name=name, email=email)

        try:
            conn = sqlite3.connect(DATABASE_PATH)
            conn.execute(
                "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (name, email, generate_password_hash(password), datetime.now().isoformat()),
            )
            conn.commit()
            conn.close()
        except sqlite3.IntegrityError:
            return render_template("register.html", error="An account with that email already exists.", name=name, email=email)

        flash("Account created. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("index.html")

    try:
        validated = validate_profile(dict(request.form))
        prediction = predict_profile(validated)
        result_record = {
            "degree": validated["degree"],
            "branch": validated["branch"],
            "cgpa": validated["cgpa"],
            "attendance_percentage": validated["attendance_percentage"],
            "backlogs": validated["backlogs"],
            "aptitude_score": validated["aptitude_score"],
            "coding_score": validated["coding_score"],
            "technical_score": validated["technical_score"],
            "communication_score": validated["communication_score"],
            "projects_count": validated["projects_count"],
            "internship_months": validated["internship_months"],
            "certifications_count": validated["certifications_count"],
            "mock_interview_score": validated["mock_interview_score"],
            "prediction": prediction["prediction"],
            "readiness_score": prediction["readiness_score"],
            "confidence": prediction["confidence"],
            "strengths": prediction["strengths"],
            "weaknesses": prediction["weaknesses"],
            "recommendations": prediction["recommendations"],
        }
        insert_prediction_to_db(result_record)
        return render_template(
            "result.html",
            profile=validated,
            result=prediction,
            chart_data={
                "radar": {
                    "labels": ["Coding", "Technical", "Aptitude", "Communication", "DSA", "Soft Skills"],
                    "values": [
                        validated["coding_score"],
                        validated["technical_score"],
                        validated["aptitude_score"],
                        validated["communication_score"],
                        validated["dsa_score"],
                        validated["soft_skills_score"],
                    ],
                },
                "doughnut": {
                    "labels": ["Readiness", "Remaining"],
                    "values": [prediction["readiness_score"], 100 - prediction["readiness_score"]],
                },
                "bar": {
                    "labels": ["Strong Areas", "Improvement Areas"],
                    "values": [
                        min(100, len(prediction["strengths"]) * 25),
                        min(100, len(prediction["weaknesses"]) * 25),
                    ],
                },
            },
        )
    except ValueError as exc:
        return render_template("index.html", error=str(exc))
    except FileNotFoundError as exc:
        return render_template("index.html", error=str(exc))
    except Exception:
        return render_template("index.html", error="Prediction service is unavailable. Please try again later.")


@app.route("/dashboard")
@login_required
def dashboard():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT id, timestamp, degree, branch, cgpa, aptitude_score, coding_score,
               technical_score, communication_score, projects_count, internship_months,
               certifications_count, mock_interview_score, placement_readiness_score,
               placement_readiness
        FROM students
        ORDER BY id DESC
        LIMIT 10
        """
    ).fetchall()

    total_assessments = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    average_score = conn.execute("SELECT AVG(placement_readiness_score) FROM students").fetchone()[0] or 0
    ready_count = conn.execute("SELECT COUNT(*) FROM students WHERE placement_readiness = 'Placement Ready'").fetchone()[0]
    needs_count = conn.execute("SELECT COUNT(*) FROM students WHERE placement_readiness = 'Needs Improvement'").fetchone()[0]
    not_ready_count = conn.execute("SELECT COUNT(*) FROM students WHERE placement_readiness = 'Not Ready'").fetchone()[0]
    conn.close()

    return render_template(
        "dashboard.html",
        total_assessments=total_assessments,
        average_score=round(float(average_score), 1),
        ready_count=ready_count,
        needs_count=needs_count,
        not_ready_count=not_ready_count,
        recent_assessments=rows,
    )


@app.route("/about")
def about():
    return render_template("about.html")


init_db()

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
