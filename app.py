"""
app.py
------
Flask backend for the Student Marks Prediction System.

Endpoints:
    GET  /                     -> renders the main page
    POST /predict              -> runs the ML model, saves record to CSV, returns JSON
    GET  /history               -> returns all saved prediction records as JSON
    POST /clear_history         -> wipes the history CSV
    GET  /download_pdf/<rid>    -> generates & downloads a PDF report card for a record
"""

import os
import csv
import uuid
import joblib
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, abort

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "student_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "predictions_history.csv")
PDF_DIR = os.path.join(BASE_DIR, "static", "generated_pdfs")

os.makedirs(os.path.join(BASE_DIR, "data"), exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)

app = Flask(__name__)

# ------------------------------------------------------------------
# Load trained ML model
# ------------------------------------------------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Run 'python3 train_model.py' first to train the model."
    )

bundle = joblib.load(MODEL_PATH)
MODEL = bundle["model"]
FEATURE_COLS = bundle["feature_cols"]
SUBJECTS = bundle["subjects"]

CSV_COLUMNS = [
    "id", "timestamp", "student_name", "roll_number", "semester",
    "maths", "science", "english", "computer_science", "social_studies",
    "attendance", "study_hours",
    "predicted_percentage", "grade", "status", "remarks",
]


def ensure_csv():
    if not os.path.exists(DATA_PATH):
        with open(DATA_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_COLUMNS)


def band_grade(pct):
    if pct >= 90:
        return "A+"
    elif pct >= 80:
        return "A"
    elif pct >= 70:
        return "B+"
    elif pct >= 60:
        return "B"
    elif pct >= 50:
        return "C"
    elif pct >= 40:
        return "D"
    else:
        return "F"


def generate_remarks(pct, grade, attendance, subject_marks):
    weakest_subject = min(subject_marks, key=subject_marks.get)
    weakest_label = weakest_subject.replace("_", " ").title()

    if grade == "A+":
        base = "Outstanding academic performance. Keep up the excellent consistency."
    elif grade == "A":
        base = "Excellent performance with strong grasp across subjects."
    elif grade == "B+":
        base = "Very good performance. Small improvements can push this to an A grade."
    elif grade == "B":
        base = "Good performance overall. Steady, focused revision will help improve further."
    elif grade == "C":
        base = "Satisfactory performance. Needs more consistent practice to improve the score."
    elif grade == "D":
        base = "Below average performance. Immediate improvement plan is recommended."
    else:
        base = "At risk of failing. Requires urgent academic support and a structured study plan."

    if attendance < 60:
        base += " Attendance is low and is likely affecting the overall result."

    if pct < 75:
        base += f" Focus more on {weakest_label}, the weakest scoring area."

    return base


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)

    try:
        student_name = str(payload["student_name"]).strip()
        roll_number = str(payload["roll_number"]).strip()
        semester = str(payload["semester"]).strip()

        subject_marks = {}
        for subj in SUBJECTS:
            val = float(payload[subj])
            if not (0 <= val <= 100):
                raise ValueError(f"{subj} must be between 0 and 100")
            subject_marks[subj] = val

        attendance = float(payload["attendance"])
        study_hours = float(payload["study_hours"])

        if not (0 <= attendance <= 100):
            raise ValueError("attendance must be between 0 and 100")
        if not (0 <= study_hours <= 24):
            raise ValueError("study_hours must be between 0 and 24")

        if not student_name or not roll_number or not semester:
            raise ValueError("student_name, roll_number and semester are required")

    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400

    features = [[subject_marks[s] for s in SUBJECTS] + [attendance, study_hours]]
    predicted_pct = float(MODEL.predict(features)[0])
    predicted_pct = max(0.0, min(100.0, predicted_pct))

    grade = band_grade(predicted_pct)
    status = "Pass" if predicted_pct >= 40 else "Fail"
    remarks = generate_remarks(predicted_pct, grade, attendance, subject_marks)

    record_id = uuid.uuid4().hex[:10]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    ensure_csv()
    row = [
        record_id, timestamp, student_name, roll_number, semester,
        subject_marks["maths"], subject_marks["science"], subject_marks["english"],
        subject_marks["computer_science"], subject_marks["social_studies"],
        attendance, study_hours,
        round(predicted_pct, 2), grade, status, remarks,
    ]
    with open(DATA_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)

    return jsonify({
        "id": record_id,
        "timestamp": timestamp,
        "student_name": student_name,
        "roll_number": roll_number,
        "semester": semester,
        "subject_marks": subject_marks,
        "attendance": attendance,
        "study_hours": study_hours,
        "predicted_percentage": round(predicted_pct, 2),
        "grade": grade,
        "status": status,
        "remarks": remarks,
    })


@app.route("/history", methods=["GET"])
def history():
    ensure_csv()
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values("timestamp", ascending=False)
    return jsonify(df.to_dict(orient="records"))


@app.route("/clear_history", methods=["POST"])
def clear_history():
    if os.path.exists(DATA_PATH):
        os.remove(DATA_PATH)
    ensure_csv()
    return jsonify({"status": "cleared"})


@app.route("/download_pdf/<record_id>", methods=["GET"])
def download_pdf(record_id):
    ensure_csv()
    df = pd.read_csv(DATA_PATH)
    match = df[df["id"] == record_id]
    if match.empty:
        abort(404, description="Record not found")

    rec = match.iloc[0].to_dict()
    pdf_path = os.path.join(PDF_DIR, f"{record_id}.pdf")
    build_pdf(rec, pdf_path)

    filename = f"{rec['student_name'].replace(' ', '_')}_result_{record_id}.pdf"
    return send_file(pdf_path, as_attachment=True, download_name=filename)


def build_pdf(rec, out_path):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="TitleSky", fontSize=20, leading=24, textColor=colors.HexColor("#075985"),
        alignment=TA_CENTER, spaceAfter=4, fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="SubtitleSky", fontSize=11, leading=14, textColor=colors.HexColor("#0369A1"),
        alignment=TA_CENTER, spaceAfter=14, fontName="Helvetica",
    ))
    styles.add(ParagraphStyle(
        name="SectionHead", fontSize=12, leading=16, textColor=colors.HexColor("#0C4A6E"),
        spaceBefore=14, spaceAfter=6, fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="BodySky", fontSize=10, leading=15, textColor=colors.HexColor("#1E293B"),
        fontName="Helvetica",
    ))

    doc = SimpleDocTemplate(
        out_path, pagesize=A4,
        topMargin=20 * mm, bottomMargin=20 * mm,
        leftMargin=18 * mm, rightMargin=18 * mm,
    )

    story = []
    story.append(Paragraph("Student Marks Prediction Report", styles["TitleSky"]))
    story.append(Paragraph("AI-Generated Academic Performance Summary", styles["SubtitleSky"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#BAE6FD")))

    story.append(Paragraph("Student Details", styles["SectionHead"]))
    details_table = Table(
        [
            ["Student Name", rec["student_name"], "Roll Number", rec["roll_number"]],
            ["Semester", str(rec["semester"]), "Report Date", rec["timestamp"]],
        ],
        colWidths=[35 * mm, 55 * mm, 32 * mm, 48 * mm],
    )
    details_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1E293B")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E0F2FE")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#E0F2FE")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BAE6FD")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(details_table)

    story.append(Paragraph("Subject-wise Marks", styles["SectionHead"]))
    subj_rows = [["Subject", "Marks (/100)"]]
    subj_map = {
        "maths": "Mathematics", "science": "Science", "english": "English",
        "computer_science": "Computer Science", "social_studies": "Social Studies",
    }
    for key, label in subj_map.items():
        subj_rows.append([label, f"{rec[key]:.1f}"])
    subj_rows.append(["Attendance (%)", f"{rec['attendance']:.1f}"])
    subj_rows.append(["Avg. Study Hours / day", f"{rec['study_hours']:.1f}"])

    subj_table = Table(subj_rows, colWidths=[90 * mm, 80 * mm])
    subj_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0EA5E9")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BAE6FD")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F0F9FF")]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(subj_table)

    story.append(Paragraph("Prediction Result", styles["SectionHead"]))
    status_color = colors.HexColor("#16A34A") if rec["status"] == "Pass" else colors.HexColor("#DC2626")
    result_rows = [
        ["Predicted Final Percentage", f"{rec['predicted_percentage']:.2f}%"],
        ["Predicted Grade", str(rec["grade"])],
        ["Status", str(rec["status"])],
    ]
    result_table = Table(result_rows, colWidths=[90 * mm, 80 * mm])
    result_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BAE6FD")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0F9FF")),
        ("TEXTCOLOR", (1, 2), (1, 2), status_color),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(result_table)

    story.append(Paragraph("Remarks", styles["SectionHead"]))
    story.append(Paragraph(str(rec["remarks"]), styles["BodySky"]))

    story.append(Spacer(1, 18 * mm))
    story.append(HRFlowable(width="100%", thickness=0.7, color=colors.HexColor("#BAE6FD")))
    story.append(Paragraph(
        "Generated by Student Marks Prediction System · Prediction is model-based and indicative, not an official result.",
        ParagraphStyle(name="Footer", fontSize=8, textColor=colors.HexColor("#64748B"),
                        alignment=TA_CENTER, spaceBefore=6),
    ))

    doc.build(story)


if __name__ == "__main__":
    ensure_csv()
    app.run(debug=True, host="0.0.0.0", port=5000)
