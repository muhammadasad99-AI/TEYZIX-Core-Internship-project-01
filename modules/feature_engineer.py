import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter


# ─── TF-IDF Vectorizer ────────────────────────────────────────────────────────

def build_tfidf_vectorizer(corpus, max_features=5000, ngram_range=(1, 2)):
    """
    Build and fit a TF-IDF vectorizer on a corpus of texts.

    Args:
        corpus       : list of text strings
        max_features : maximum number of features (default 5000)
        ngram_range  : unigrams and bigrams by default

    Returns:
        fitted TfidfVectorizer object
    """
    vectorizer = TfidfVectorizer(
        max_features = max_features,
        ngram_range  = ngram_range,
        sublinear_tf = True,       # apply log normalization to TF
        min_df       = 1,          # minimum document frequency
        analyzer     = "word",
        stop_words   = "english"
    )
    vectorizer.fit(corpus)
    return vectorizer


def get_tfidf_vectors(vectorizer, texts):
    """
    Transform a list of texts into TF-IDF vectors.

    Args:
        vectorizer : fitted TfidfVectorizer
        texts      : list of strings to transform

    Returns:
        sparse matrix of TF-IDF vectors
    """
    return vectorizer.transform(texts)


def vectorize_single(vectorizer, text):
    """Transform a single text string into a TF-IDF vector."""
    return vectorizer.transform([text])


# ─── Cosine Similarity ────────────────────────────────────────────────────────

def compute_cosine_similarity(vec1, vec2):
    """
    Compute cosine similarity between two TF-IDF vectors.
    Returns a float score between 0.0 and 1.0.
    """
    score = cosine_similarity(vec1, vec2)[0][0]
    return round(float(score), 4)


def compute_tfidf_similarity(resume_text, jd_text, vectorizer=None):
    """
    Compute TF-IDF cosine similarity between resume and JD.
    Builds a new vectorizer if one is not provided.

    Returns:
        similarity score (float 0.0 – 1.0)
    """
    if not resume_text.strip() or not jd_text.strip():
        return 0.0

    corpus = [resume_text, jd_text]

    if vectorizer is None:
        vectorizer = build_tfidf_vectorizer(corpus)

    vectors   = get_tfidf_vectors(vectorizer, corpus)
    resume_v  = vectors[0]
    jd_v      = vectors[1]

    return compute_cosine_similarity(resume_v, jd_v)


# ─── Skill Matching ───────────────────────────────────────────────────────────

def extract_skills_from_text(text, skill_list):
    """
    Match skills from a predefined skill list against text.

    Args:
        text       : resume or JD text (lowercase)
        skill_list : flat list of skill strings

    Returns:
        list of matched skills
    """
    text = text.lower()
    matched = []
    for skill in skill_list:
        pattern = r'\b' + re.escape(skill.lower()) + r'\b'
        if re.search(pattern, text):
            matched.append(skill.lower())
    return list(set(matched))


def compute_skill_match_score(resume_skills, jd_skills):
    """
    Compute skill match score between resume skills and JD skills.

    Score = matched skills / total JD skills required

    Returns:
        dict with score, matched skills, missing skills
    """
    if not jd_skills:
        return {
            "score"          : 0.0,
            "matched_skills" : [],
            "missing_skills" : [],
            "total_jd_skills": 0,
            "total_matched"  : 0
        }

    resume_set  = set([s.lower() for s in resume_skills])
    jd_set      = set([s.lower() for s in jd_skills])

    matched     = resume_set.intersection(jd_set)
    missing     = jd_set - resume_set

    score = round(len(matched) / len(jd_set), 4) if jd_set else 0.0

    return {
        "score"          : score,
        "matched_skills" : sorted(list(matched)),
        "missing_skills" : sorted(list(missing)),
        "total_jd_skills": len(jd_set),
        "total_matched"  : len(matched)
    }


# ─── Keyword Overlap ──────────────────────────────────────────────────────────

def compute_keyword_overlap(resume_tokens, jd_tokens):
    """
    Compute keyword overlap score between resume tokens and JD tokens.

    Score = common tokens / total unique JD tokens

    Returns:
        dict with score, common keywords, missing keywords
    """
    if not jd_tokens:
        return {
            "score"           : 0.0,
            "common_keywords" : [],
            "missing_keywords": []
        }

    resume_set  = set(resume_tokens)
    jd_set      = set(jd_tokens)

    common  = resume_set.intersection(jd_set)
    missing = jd_set - resume_set

    score = round(len(common) / len(jd_set), 4) if jd_set else 0.0

    return {
        "score"           : score,
        "common_keywords" : sorted(list(common)),
        "missing_keywords": sorted(list(missing))
    }


# ─── Combined Feature Score ───────────────────────────────────────────────────

def compute_combined_score(tfidf_score, skill_score, keyword_score,
                           weights=None):
    """
    Combine TF-IDF, skill match, and keyword overlap into one score.

    Default weights:
        TF-IDF similarity  : 50%
        Skill match score  : 35%
        Keyword overlap    : 15%

    Args:
        tfidf_score   : float 0–1
        skill_score   : float 0–1
        keyword_score : float 0–1
        weights       : dict with keys tfidf, skill, keyword (must sum to 1.0)

    Returns:
        combined score as float 0–1
    """
    if weights is None:
        weights = {
            "tfidf"  : 0.50,
            "skill"  : 0.35,
            "keyword": 0.15
        }

    combined = (
        tfidf_score   * weights["tfidf"]   +
        skill_score   * weights["skill"]   +
        keyword_score * weights["keyword"]
    )
    return round(combined, 4)


# ─── Full Feature Extraction ──────────────────────────────────────────────────

def extract_features(resume_text, jd_text, resume_tokens,
                     jd_tokens, resume_skills, jd_skills,
                     vectorizer=None, weights=None):
    """
    Master function — extracts all features for one resume vs one JD.

    Args:
        resume_text   : cleaned resume text
        jd_text       : cleaned JD text
        resume_tokens : processed tokens from resume
        jd_tokens     : processed tokens from JD
        resume_skills : list of skills extracted from resume
        jd_skills     : list of skills extracted from JD
        vectorizer    : optional pre-fitted TfidfVectorizer
        weights       : optional dict with keys tfidf, skill, keyword

    Returns:
        dict with all scores and feature details
    """
    # TF-IDF cosine similarity
    tfidf_score = compute_tfidf_similarity(resume_text, jd_text, vectorizer)

    # Skill match
    skill_result = compute_skill_match_score(resume_skills, jd_skills)

    # Keyword overlap
    keyword_result = compute_keyword_overlap(resume_tokens, jd_tokens)

    # Combined score
    combined = compute_combined_score(
        tfidf_score,
        skill_result["score"],
        keyword_result["score"],
        weights=weights
    )

    return {
        "tfidf_score"     : tfidf_score,
        "skill_score"     : skill_result["score"],
        "keyword_score"   : keyword_result["score"],
        "combined_score"  : combined,
        "match_percent"   : round(combined * 100, 2),
        "matched_skills"  : skill_result["matched_skills"],
        "missing_skills"  : skill_result["missing_skills"],
        "common_keywords" : keyword_result["common_keywords"],
        "missing_keywords": keyword_result["missing_keywords"],
        "total_jd_skills" : skill_result["total_jd_skills"],
        "total_matched"   : skill_result["total_matched"]
    }


def batch_extract_features(resumes, jd_text, jd_tokens, jd_skills):
    """
    Extract features for multiple resumes against one JD.

    Args:
        resumes  : list of dicts with keys:
                   filename, text, tokens, skills
        jd_text  : cleaned JD text
        jd_tokens: processed JD tokens
        jd_skills: extracted JD skills

    Returns:
        list of feature dicts (one per resume)
    """
    # Build one shared vectorizer on the full corpus
    all_texts  = [r["text"] for r in resumes] + [jd_text]
    vectorizer = build_tfidf_vectorizer(all_texts)

    results = []
    for resume in resumes:
        features = extract_features(
            resume_text   = resume["text"],
            jd_text       = jd_text,
            resume_tokens = resume.get("tokens", []),
            jd_tokens     = jd_tokens,
            resume_skills = resume.get("skills", []),
            jd_skills     = jd_skills,
            vectorizer    = vectorizer
        )
        features["filename"] = resume.get("filename", "unknown")
        results.append(features)

    return results


# ─── Quick Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":

    resume_text = """
    python developer django flask rest api postgresql mongodb aws docker
    kubernetes machine learning scikit-learn tensorflow data analysis git github
    bachelor computer science communication teamwork agile scrum
    """

    jd_text = """
    senior python developer django fastapi postgresql mongodb aws docker
    kubernetes machine learning data analysis bachelor computer science
    communication agile scrum git
    """

    resume_tokens = resume_text.lower().split()
    jd_tokens     = jd_text.lower().split()

    resume_skills = ["python", "django", "flask", "postgresql", "mongodb",
                     "aws", "docker", "machine learning", "git"]
    jd_skills     = ["python", "django", "fastapi", "postgresql", "mongodb",
                     "aws", "docker", "kubernetes", "machine learning", "git"]

    features = extract_features(
        resume_text   = resume_text,
        jd_text       = jd_text,
        resume_tokens = resume_tokens,
        jd_tokens     = jd_tokens,
        resume_skills = resume_skills,
        jd_skills     = jd_skills
    )

    print("── Feature Engineering Output ──\n")
    print(f"TF-IDF Score    : {features['tfidf_score']}")
    print(f"Skill Score     : {features['skill_score']}")
    print(f"Keyword Score   : {features['keyword_score']}")
    print(f"Combined Score  : {features['combined_score']}")
    print(f"Match Percent   : {features['match_percent']}%")
    print(f"Matched Skills  : {features['matched_skills']}")
    print(f"Missing Skills  : {features['missing_skills']}")
    print(f"Common Keywords : {features['common_keywords'][:10]}")