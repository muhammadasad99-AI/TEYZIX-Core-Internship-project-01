import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline


# ─── Paths ────────────────────────────────────────────────────────────────────

MODEL_DIR          = os.path.join(os.path.dirname(os.path.dirname(
                        os.path.abspath(__file__))), "models")
CLASSIFIER_PATH    = os.path.join(MODEL_DIR, "resume_classifier.pkl")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")


# ─── Rule-Based Fallback Classifier ──────────────────────────────────────────

CATEGORY_KEYWORDS = {
    "IT": [
        "software", "developer", "engineer", "python", "java", "javascript",
        "web", "backend", "frontend", "fullstack", "devops", "cloud",
        "database", "api", "system", "network", "cybersecurity", "coding",
        "programming", "docker", "kubernetes", "aws", "git", "linux"
    ],
    "Data Science": [
        "data scientist", "machine learning", "deep learning", "nlp",
        "artificial intelligence", "tensorflow", "pytorch", "pandas",
        "numpy", "data analysis", "analytics", "big data", "spark",
        "tableau", "power bi", "statistics", "data engineer"
    ],
    "Marketing": [
        "marketing", "seo", "social media", "digital marketing", "content",
        "branding", "campaign", "advertising", "market research", "crm",
        "lead generation", "email marketing", "google analytics", "ppc"
    ],
    "Finance": [
        "finance", "accounting", "auditing", "tax", "investment", "banking",
        "financial analyst", "budget", "risk", "portfolio", "cpa",
        "financial modeling", "treasury", "insurance", "quickbooks", "sap"
    ],
    "Engineering": [
        "mechanical", "civil", "electrical", "structural", "manufacturing",
        "autocad", "solidworks", "quality control", "six sigma", "lean",
        "production", "maintenance", "cad", "cam", "plc", "scada"
    ],
    "HR": [
        "human resources", "hr", "recruitment", "talent acquisition",
        "payroll", "onboarding", "employee relations", "hris",
        "performance management", "training", "organizational"
    ],
    "Sales": [
        "sales", "business development", "account manager", "revenue",
        "client relationship", "b2b", "b2c", "negotiation", "cold calling",
        "salesforce", "hubspot", "lead generation", "crm"
    ]
}


def rule_based_classify(text):
    """
    Classify a resume using keyword matching rules.
    Used as fallback when no trained model exists.

    Returns:
        (category, confidence_scores_dict)
    """
    text   = text.lower()
    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            if keyword in text:
                score += 1
        scores[category] = score

    total = sum(scores.values())
    if total == 0:
        return "General", {cat: 0.0 for cat in CATEGORY_KEYWORDS}

    # Normalize to percentages
    confidence = {cat: round(sc / total * 100, 1) for cat, sc in scores.items()}
    predicted  = max(scores, key=scores.get)

    return predicted, confidence


# ─── ML Classifier Training ───────────────────────────────────────────────────

def train_classifier(df, text_col="Resume", label_col="Category",
                     model_type="logreg"):
    """
    Train a resume classifier on labeled data.

    Args:
        df         : pandas DataFrame with text and label columns
        text_col   : column name containing resume text
        label_col  : column name containing category labels
        model_type : 'logreg' or 'svm'

    Returns:
        dict with pipeline, label_encoder, and evaluation metrics
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Drop missing values
    df = df[[text_col, label_col]].dropna()
    df[text_col]  = df[text_col].astype(str)
    df[label_col] = df[label_col].astype(str).str.strip()

    # Encode labels
    le = LabelEncoder()
    y  = le.fit_transform(df[label_col])
    X  = df[text_col].values

    print(f"[INFO] Training on {len(X)} samples | {len(le.classes_)} categories")
    print(f"[INFO] Categories: {list(le.classes_)}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Choose model
    if model_type == "svm":
        model = LinearSVC(class_weight="balanced", max_iter=2000)
    else:
        model = LogisticRegression(
            class_weight = "balanced",
            max_iter     = 1000,
            random_state = 42,
            C            = 1.0
        )

    # Build pipeline
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features = 10000,
            ngram_range  = (1, 2),
            sublinear_tf = True,
            stop_words   = "english"
        )),
        ("clf", model)
    ])

    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred    = pipeline.predict(X_test)
    accuracy  = round(accuracy_score(y_test, y_pred) * 100, 2)
    f1        = round(f1_score(y_test, y_pred, average="weighted") * 100, 2)
    report    = classification_report(y_test, y_pred,
                                      target_names=le.classes_)

    print(f"\n[RESULT] Accuracy : {accuracy}%")
    print(f"[RESULT] F1 Score : {f1}%")
    print(f"\n{report}")

    # Save model and encoder
    joblib.dump(pipeline, CLASSIFIER_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)
    print(f"[INFO] Model saved to: {CLASSIFIER_PATH}")

    return {
        "pipeline"      : pipeline,
        "label_encoder" : le,
        "accuracy"      : accuracy,
        "f1_score"      : f1,
        "report"        : report,
        "categories"    : list(le.classes_)
    }


# ─── Load Trained Model ───────────────────────────────────────────────────────

def load_classifier():
    """Load the saved classifier pipeline and label encoder."""
    if not os.path.exists(CLASSIFIER_PATH):
        print("[WARNING] No trained model found. Using rule-based classifier.")
        return None, None

    pipeline = joblib.load(CLASSIFIER_PATH)
    le       = joblib.load(LABEL_ENCODER_PATH)
    return pipeline, le


# ─── Prediction ───────────────────────────────────────────────────────────────

def classify_resume(text, pipeline=None, label_encoder=None):
    """
    Classify a single resume text into a job category.

    Uses ML model if available, falls back to rule-based otherwise.

    Returns:
        dict with predicted category and confidence scores
    """
    if not text or not text.strip():
        return {"category": "Unknown", "confidence": {}, "method": "none"}

    # Try ML model first
    if pipeline is not None and label_encoder is not None:
        try:
            pred_encoded = pipeline.predict([text])[0]
            category     = label_encoder.inverse_transform([pred_encoded])[0]

            # Get confidence probabilities if available
            if hasattr(pipeline.named_steps["clf"], "predict_proba"):
                probs      = pipeline.predict_proba([text])[0]
                confidence = {
                    label_encoder.classes_[i]: round(float(p) * 100, 1)
                    for i, p in enumerate(probs)
                }
            else:
                confidence = {category: 100.0}

            return {
                "category"  : category,
                "confidence": confidence,
                "method"    : "ml_model"
            }
        except Exception as e:
            print(f"[WARNING] ML model prediction failed: {e}. Using rule-based.")

    # Fallback to rule-based
    category, confidence = rule_based_classify(text)
    return {
        "category"  : category,
        "confidence": confidence,
        "method"    : "rule_based"
    }


def classify_batch(resumes, pipeline=None, label_encoder=None):
    """
    Classify multiple resumes.

    Args:
        resumes : list of dicts with 'filename' and 'text' keys

    Returns:
        list of dicts with filename, category, confidence, method
    """
    results = []
    for resume in resumes:
        result = classify_resume(
            resume.get("text", ""),
            pipeline      = pipeline,
            label_encoder = label_encoder
        )
        result["filename"] = resume.get("filename", "unknown")
        results.append(result)
    return results


# ─── Quick Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Test with rule-based classifier (no dataset needed)
    test_resumes = [
        {
            "filename": "dev_resume.pdf",
            "text"    : "Python developer with 5 years experience in Django Flask REST API PostgreSQL MongoDB AWS Docker Kubernetes machine learning git agile scrum bachelor computer science"
        },
        {
            "filename": "finance_resume.pdf",
            "text"    : "Financial analyst with expertise in accounting auditing tax investment portfolio management financial modeling Excel SAP risk management CPA"
        },
        {
            "filename": "marketing_resume.pdf",
            "text"    : "Digital marketing specialist SEO SEM social media content marketing Google Analytics Facebook Ads email marketing lead generation branding campaign management"
        },
        {
            "filename": "hr_resume.pdf",
            "text"    : "Human resources manager recruitment talent acquisition payroll onboarding employee relations performance management training organizational development HRIS"
        }
    ]

    print("── Classifier Output (Rule-Based) ──\n")
    for resume in test_resumes:
        result = classify_resume(resume["text"])
        print(f"File     : {resume['filename']}")
        print(f"Category : {result['category']}")
        print(f"Method   : {result['method']}")
        top3 = sorted(result["confidence"].items(),
                      key=lambda x: x[1], reverse=True)[:3]
        print(f"Top 3    : {top3}")
        print()

    # ── Optional: train on Kaggle dataset if available ──
    kaggle_path = os.path.join("data", "resume_dataset.csv")
    if os.path.exists(kaggle_path):
        print("── Training ML Classifier on Kaggle Dataset ──\n")
        df     = pd.read_csv(kaggle_path)
        result = train_classifier(df, text_col="Resume", label_col="Category")
        print(f"\nModel trained with accuracy: {result['accuracy']}%")
    else:
        print("[INFO] Kaggle dataset not found at data/resume_dataset.csv")
        print("[INFO] Download from: https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset")
        print("[INFO] Rule-based classifier is active as fallback.")