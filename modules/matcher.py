import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.feature_engineer import (
    build_tfidf_vectorizer,
    compute_tfidf_similarity,
    compute_skill_match_score,
    compute_keyword_overlap,
    compute_combined_score,
    extract_features,
    batch_extract_features
)


# ─── Single Resume Matcher ────────────────────────────────────────────────────

def match_resume_to_jd(resume_data, jd_data, vectorizer=None, weights=None):
    """
    Match a single resume against a job description.

    Args:
        resume_data : dict with keys — filename, text, tokens, skills
        jd_data     : dict with keys — raw_text, required_skills, top_keywords
        vectorizer  : optional pre-fitted TfidfVectorizer
        weights     : optional dict with keys tfidf, skill, keyword (must sum to 1.0)

    Returns:
        dict with all match scores and details
    """
    resume_text   = resume_data.get("text", "")
    resume_tokens = resume_data.get("tokens", [])
    resume_skills = resume_data.get("skills", [])

    jd_text   = jd_data.get("raw_text", "")
    jd_tokens = jd_data.get("top_keywords", [])
    jd_skills = jd_data.get("required_skills", [])

    features = extract_features(
        resume_text   = resume_text,
        jd_text       = jd_text,
        resume_tokens = resume_tokens,
        jd_tokens     = jd_tokens,
        resume_skills = resume_skills,
        jd_skills     = jd_skills,
        vectorizer    = vectorizer,
        weights       = weights
    )

    result = {
        "filename"       : resume_data.get("filename", "unknown"),
        "tfidf_score"    : features["tfidf_score"],
        "skill_score"    : features["skill_score"],
        "keyword_score"  : features["keyword_score"],
        "combined_score" : features["combined_score"],
        "match_percent"  : features["match_percent"],
        "matched_skills" : features["matched_skills"],
        "missing_skills" : features["missing_skills"],
        "common_keywords": features["common_keywords"],
        "total_jd_skills": features["total_jd_skills"],
        "total_matched"  : features["total_matched"]
    }

    return result


# ─── Batch Matcher ────────────────────────────────────────────────────────────

def match_all_resumes(resumes, jd_data, weights=None):
    """
    Match multiple resumes against one job description.

    Args:
        resumes : list of resume dicts (filename, text, tokens, skills)
        jd_data : processed JD dict from jd_processor
        weights : optional dict with keys tfidf, skill, keyword (must sum to 1.0)

    Returns:
        list of match result dicts sorted by match_percent descending
    """
    if not resumes:
        print("[WARNING] No resumes provided for matching.")
        return []

    jd_text   = jd_data.get("raw_text", "")
    jd_tokens = jd_data.get("top_keywords", [])
    jd_skills = jd_data.get("required_skills", [])

    # Build shared vectorizer on all texts for fair comparison
    all_texts  = [r["text"] for r in resumes] + [jd_text]
    vectorizer = build_tfidf_vectorizer(all_texts)

    results = []
    for resume in resumes:
        match = match_resume_to_jd(resume, jd_data, vectorizer=vectorizer, weights=weights)
        results.append(match)

    # Sort by match_percent descending
    results = sorted(results, key=lambda x: x["match_percent"], reverse=True)

    return results


# ─── Match Summary ────────────────────────────────────────────────────────────

def get_match_summary(match_results):
    """
    Generate a summary of all match results.

    Returns:
        dict with total candidates, avg score, top candidate, score distribution
    """
    if not match_results:
        return {}

    scores      = [r["match_percent"] for r in match_results]
    avg_score   = round(sum(scores) / len(scores), 2)
    top         = match_results[0]
    bottom      = match_results[-1]

    # Score distribution buckets
    excellent   = [r for r in match_results if r["match_percent"] >= 75]
    good        = [r for r in match_results if 50 <= r["match_percent"] < 75]
    average     = [r for r in match_results if 25 <= r["match_percent"] < 50]
    poor        = [r for r in match_results if r["match_percent"] < 25]

    return {
        "total_candidates" : len(match_results),
        "average_score"    : avg_score,
        "highest_score"    : top["match_percent"],
        "lowest_score"     : bottom["match_percent"],
        "top_candidate"    : top["filename"],
        "distribution"     : {
            "excellent_75+"  : len(excellent),
            "good_50_75"     : len(good),
            "average_25_50"  : len(average),
            "poor_below_25"  : len(poor)
        }
    }


def get_score_label(match_percent):
    """
    Return a human-readable label for a match percentage.
    Used in UI display.
    """
    if match_percent >= 75:
        return "Excellent Match"
    elif match_percent >= 50:
        return "Good Match"
    elif match_percent >= 25:
        return "Average Match"
    else:
        return "Poor Match"


# ─── Quick Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Simulated resume data
    resumes = [
        {
            "filename": "john_doe.pdf",
            "text"    : "python django flask rest api postgresql mongodb aws docker machine learning scikit-learn git agile bachelor computer science",
            "tokens"  : ["python", "django", "flask", "rest", "api", "postgresql", "mongodb", "aws", "docker", "machine", "learning", "git"],
            "skills"  : ["python", "django", "flask", "postgresql", "mongodb", "aws", "docker", "machine learning", "git"]
        },
        {
            "filename": "jane_smith.pdf",
            "text"    : "python fastapi postgresql aws docker kubernetes tensorflow data analysis agile scrum git github bachelor computer science communication",
            "tokens"  : ["python", "fastapi", "postgresql", "aws", "docker", "kubernetes", "tensorflow", "data", "analysis", "git"],
            "skills"  : ["python", "fastapi", "postgresql", "aws", "docker", "kubernetes", "tensorflow", "git"]
        },
        {
            "filename": "ali_raza.pdf",
            "text"    : "java spring boot mysql html css javascript communication teamwork bachelor software engineering",
            "tokens"  : ["java", "spring", "mysql", "html", "css", "javascript", "communication"],
            "skills"  : ["java", "sql", "javascript"]
        }
    ]

    # Simulated JD data
    jd_data = {
        "raw_text"      : "senior python developer django fastapi postgresql mongodb aws docker kubernetes machine learning git agile bachelor computer science",
        "required_skills": ["python", "django", "fastapi", "postgresql", "mongodb", "aws", "docker", "kubernetes", "machine learning", "git"],
        "top_keywords"  : ["python", "django", "fastapi", "postgresql", "aws", "docker", "kubernetes", "machine", "learning", "git", "agile"]
    }

    results = match_all_resumes(resumes, jd_data)
    summary = get_match_summary(results)

    print("── Matcher Output ──\n")
    for i, r in enumerate(results, 1):
        label = get_score_label(r["match_percent"])
        print(f"Rank {i}: {r['filename']}")
        print(f"  Match %       : {r['match_percent']}%  ({label})")
        print(f"  TF-IDF Score  : {r['tfidf_score']}")
        print(f"  Skill Score   : {r['skill_score']}")
        print(f"  Keyword Score : {r['keyword_score']}")
        print(f"  Matched Skills: {r['matched_skills']}")
        print(f"  Missing Skills: {r['missing_skills']}")
        print()

    print("── Summary ──")
    for k, v in summary.items():
        print(f"  {k}: {v}")