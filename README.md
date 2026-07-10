# EduPredict AI — Student Marks Prediction System

An interactive, sky-blue themed web app that uses a Machine Learning model
(scikit-learn Random Forest Regressor) to predict a student's final exam
percentage, grade, and pass/fail status from their internal marks,
attendance, and study habits.

## Features

- Student Name, Roll Number, Semester capture
- 5-subject internal marks + attendance + study hours input
- ML-predicted final percentage (Random Forest Regressor)
- Auto-computed Grade (A+, A, B+, B, C, D, F)
- Pass / Fail status
- Auto-generated Remarks
- Prediction History saved to `data/predictions_history.csv`, searchable in-app
- Download any result as a professionally formatted PDF report card
- Fully responsive, interactive, professional sky-blue UI (HTML/CSS/JS)

## Tech Stack

| Layer      | Tech                                   |
|------------|-----------------------------------------|
| ML model   | Python, scikit-learn, pandas, numpy     |
| Backend    | Flask                                   |
| Storage    | CSV (`data/predictions_history.csv`)    |
| PDF export | ReportLab                               |
| Frontend   | HTML5, CSS3, vanilla JavaScript         |

## Project Structure

```
student-marks-predictor/
├── app.py                     # Flask backend (routes, PDF generation)
├── train_model.py             # Trains and saves the ML model
├── requirements.txt
├── model/
│   └── student_model.pkl      # Trained model (generated)
├── data/
│   └── predictions_history.csv# Prediction history (generated)
├── templates/
│   └── index.html             # Main page
└── static/
    ├── css/style.css          # Sky-blue theme
    ├── js/script.js           # Frontend logic
    └── generated_pdfs/        # PDFs generated on demand
```

## Setup & Run

1. **Install dependencies**

   ```bash
   cd student-marks-predictor
   pip install -r requirements.txt
   ```

2. **Train the ML model** (creates `model/student_model.pkl`)

   ```bash
   python3 train_model.py
   ```

3. **Run the app**

   ```bash
   python3 app.py
   ```

4. Open your browser at **http://localhost:5000**

## How the ML model works

`train_model.py` generates a synthetic-but-realistic dataset of 4,000
students. Each student has a hidden "ability" factor that drives correlated
marks across 5 subjects, plus attendance and study-hours effects with
diminishing returns and exam-day noise. A `RandomForestRegressor` is trained
to map `[subject marks..., attendance, study_hours] → final percentage`.
On the held-out validation set this achieves **R² ≈ 0.85** and a **mean
absolute error of ≈ 3.8 marks**.

At prediction time, `app.py` loads the saved model with `joblib`, runs
inference on the form input, then derives Grade and Pass/Fail from the
predicted percentage and generates a short rule-based remark.

## Notes

- Predictions are indicative/model-based estimates, not official results.
- To reset all history, use the "Clear History" button in the app (or delete
  `data/predictions_history.csv`).
- Re-run `train_model.py` any time to retrain with a fresh random seed or
  after changing the synthetic data generation logic.
