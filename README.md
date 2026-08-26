# Placement Readiness Predictor

A professional mini-project for predicting whether a student is ready for campus placement based on academic performance, technical ability, aptitude, communication, project experience, internships, and other student-related attributes.

## Project Title
Placement Readiness Predictor

## Tagline
Predict. Prepare. Get Placement Ready.

## Features
- Student assessment form with academic, aptitude, technical, communication, and experience data
- AI-based placement readiness prediction using machine learning
- Readiness score, category, confidence, strengths, weak areas, and actionable recommendations
- SQLite database to store assessment outcomes
- Dashboard summarizing assessment trends
- Modern dark-themed responsive web interface

## Technology Stack
- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- SQLite
- HTML5
- CSS3
- JavaScript
- Chart.js

## Machine Learning Workflow
1. Generate a synthetic dataset with realistic patterns and noise
2. Validate and preprocess the data
3. Train multiple classifiers
4. Compare models using accuracy, precision, recall, and F1-score
5. Select the best-performing model
6. Save the trained pipeline and feature metadata
7. Use the model to predict readiness for new student profiles

## Dataset Description
The project uses a synthetic placement readiness dataset with 1,800 student records. It includes academic, aptitude, technical, communication, project and internship attributes. The dataset is intended for educational and demonstration purposes.

## Project Structure
```text
placement-readiness-predictor/
├── app.py
├── train_model.py
├── generate_dataset.py
├── predict.py
├── requirements.txt
├── README.md
├── placement_dataset.csv
├── placement_model.pkl
├── scaler.pkl
├── templates/
│   ├── index.html
│   ├── result.html
│   ├── dashboard.html
│   └── about.html
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── images/
└── database/
    └── placement.db
```

## Installation

### 1. Open the project folder in VS Code

### 2. Create a virtual environment
```bash
python -m venv venv
```

### 3. Activate the virtual environment
Windows:
```bash
venv\Scripts\activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Generate the dataset
```bash
python generate_dataset.py
```

### 6. Train the model
```bash
python train_model.py
```

### 7. Run the Flask app
```bash
python app.py
```

### 8. Open the app in the browser
Open:
```text
http://127.0.0.1:5000/
```

## Example Prediction
- Student submits academic and skill-related answers
- Flask backend validates values
- Model predicts the readiness class and score
- Website displays strengths, weaknesses, and recommendations
- Result is saved into SQLite database

## Future Enhancements
- Add user authentication
- Support CSV bulk upload for student data
- Add more advanced explainable AI methods
- Deploy on Heroku, Render, or Azure
- Improve recommendation engine with rule-based analytics and mentor insights

## Limitations
- The model is trained on synthetic data and is intended for educational use only
- It does not guarantee actual job placement outcomes
- Prediction quality depends on the quality and realism of input data

## Author
Open-source mini-project built for educational demonstration and college viva presentation.

## Troubleshooting
- If the model file is missing, run `python train_model.py`
- If the dataset is missing, run `python generate_dataset.py`
- If the database is not created, start the app once and it will initialize automatically
- Confirm that all required packages are installed with `pip install -r requirements.txt`
- Ensure you are in the project folder before running the commands

## Important Notes
This is an educational prediction system. It is not a guarantee of actual placement success.
