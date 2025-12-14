import os
import shutil
from datetime import datetime
import fitz  
import spacy
import language_tool_python
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import csv  

UPLOAD_DIR = "uploaded_resumes"
HISTORY_FILE = "resume_history.csv"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Benchmark and keywords
BENCHMARK_TEXT = "Machine Learning, AI, Data Structures, Algorithms, Python, Deep Learning, Research, Publications"
KEYWORDS = ["Python", "C++", "Java", "Machine Learning", "Deep Learning", "NLP", "AI", "Data Structures", "Algorithms", "Computer Vision"]

# Load models
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
nlp = spacy.load("en_core_web_sm")
tool = language_tool_python.LanguageTool('en-US')

def store_resume(file_path):
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    filename = os.path.basename(file_path)
    stored_path = os.path.join(UPLOAD_DIR, f"{timestamp}_{filename}")
    shutil.copy(file_path, stored_path)
    print("📁 Saved resume to:", stored_path)
    if not os.path.exists(stored_path):
        raise FileNotFoundError(f"❌ Resume not saved properly: {stored_path}")
    return stored_path

def extract_text(file_path):
    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def classify_sections_rule_based(text):
    sections = {}
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    for line in lines:
        low_line = line.lower()
        if any(keyword in low_line for keyword in ["education", "degree", "university", "gpa"]):
            sections.setdefault("Education", []).append(line)
        elif any(keyword in low_line for keyword in ["experience", "internship", "work"]):
            sections.setdefault("Experience", []).append(line)
        elif any(keyword in low_line for keyword in ["skills", "technical skills", "technologies"]):
            sections.setdefault("Skills", []).append(line)
        elif any(keyword in low_line for keyword in ["project", "research"]):
            sections.setdefault("Projects", []).append(line)
        else:
            sections.setdefault("Other", []).append(line)
    return sections

def extract_skills(text, structured_data=None):
    doc = nlp(text)
    skills = [ent.text for ent in doc.ents if ent.label_ == "SKILL"]
    for kw in KEYWORDS:
        if kw.lower() in text.lower() and kw not in skills:
            skills.append(kw)
    if structured_data:
        skills += structured_data.get("skills", [])
    return list(set(skills))

def grammar_quality_score(text):
    matches = tool.check(text)
    total_errors = len(matches)
    # Basic grammar score calculation
    score = max(0, 100 - total_errors)
    return score

def extract_structured_data(text):
    sections = classify_sections_rule_based(text)
    return {
        "education": sections.get("Education", []),
        "experience": sections.get("Experience", []),
        "projects": sections.get("Projects", []),
        "skills": sections.get("Skills", [])
    }

def semantic_ats_score(resume_text, benchmark_text, skills, structured_data):
    embeddings = sbert_model.encode([resume_text, benchmark_text])
    similarity_score = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0] * 50  # max 50 points

    edu_score = min(len(structured_data.get("education", [])) * 5, 20)
    skills_score = min(len(skills) * 2, 30)

    return round(similarity_score + edu_score + skills_score, 2)

def strengths_improvements(ats_score, grammar_score, sections):
    strengths = []
    improvements = []

    if sections.get("Education") and sections.get("Experience") and sections.get("Skills"):
        strengths.append("All key sections present")
    else:
        improvements.append("Add missing key sections (Education, Experience, Skills)")

    if ats_score < 70:
        improvements.append("Increase domain keywords, skills, or structured content")

    if grammar_score < 90:
        improvements.append("Improve grammar and readability")

    return strengths, improvements

def analyze_resume(file_path):
    stored_path = store_resume(file_path)
    text = extract_text(stored_path)
    structured_data = extract_structured_data(text)
    sections = classify_sections_rule_based(text)
    skills = extract_skills(text, structured_data)
    ats_score = semantic_ats_score(text, BENCHMARK_TEXT, skills, structured_data)
    grammar_score = grammar_quality_score(text)
    strengths, improvements = strengths_improvements(ats_score, grammar_score, sections)

    return {
        "ATS_Score": ats_score,
        "Grammar_Score": grammar_score,
        "Strengths": strengths,
        "Improvements": improvements,
        "Skills": skills,
        "Structured_Data": structured_data,
        "Stored_Path": stored_path
    }

import csv

def save_evaluation(user_id, result):
    file_exists = os.path.exists(HISTORY_FILE)
    with open(HISTORY_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists or os.path.getsize(HISTORY_FILE) == 0:
            writer.writerow([
                "user_id", "timestamp", "ats_score", "grammar_score",
                "strengths", "improvements", "skills", "file_path"
            ])
        writer.writerow([
            user_id,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            result["ATS_Score"],
            result["Grammar_Score"],
            "|".join(result["Strengths"]),
            "|".join(result["Improvements"]),
            "|".join(result["Skills"]),
            result["Stored_Path"]
        ])

import os
import pandas as pd

HISTORY_FILE = os.path.join(UPLOAD_DIR, "resume_history.csv")

def get_last_evaluation(user_id):
    if not os.path.exists(HISTORY_FILE) or os.path.getsize(HISTORY_FILE) == 0:
        return None

    try:
        df = pd.read_csv(HISTORY_FILE)
    except pd.errors.EmptyDataError:
        return None

    user_records = df[df["user_id"] == user_id]
    if user_records.empty:
        return None
    return user_records.iloc[-1].to_dict()

def compare_with_previous(old_eval, new_eval):
    improvements_done = []
    still_missing = []

    if old_eval is None:
        return [], new_eval["Improvements"]

    old_recommendations = old_eval["improvements"].split("|")

    for point in old_recommendations:
        if point.lower() in " ".join(new_eval["Strengths"]).lower():
            improvements_done.append(point)
        else:
            still_missing.append(point)

    return improvements_done, still_missing

def analyze_resume_for_user(user_id, file_path):
    result = analyze_resume(file_path)
    previous_eval = get_last_evaluation(user_id)
    done, pending = compare_with_previous(previous_eval, result)
    save_evaluation(user_id, result)
    return {
        "previous_changes_done": done,
        "remaining_changes": pending,
        "new_evaluation": result
    }

