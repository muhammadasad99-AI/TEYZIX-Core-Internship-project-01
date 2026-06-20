import pandas as pd


# ─── Thresholds ───────────────────────────────────────────────────────────────

DEFAULT_SHORTLIST_THRESHOLD = 50.0   # match % to be shortlisted
DEFAULT_TOP_N               = 5      # default number of top candidates


# ─── Ranking Functions ────────────────────────────────────────────────────────

def rank_candidates(match_results):
    """
    Rank candidates by match_percent descending.
    Adds rank number to each result.

    Args:
        match_results : list of match dicts from matcher.py

    Returns:
        list of dicts sorted by match_percent with rank added
    """
    if not match_results:
        return []

    sorted_results = sorted(
        match_results,
        key    = lambda x: x["match_percent"],
        reverse= True
    )

    for i, result in enumerate(sorted_results, 1):
        result["rank"] = i

    return sorted_results


def label_candidates(ranked_results, threshold=DEFAULT_SHORTLIST_THRESHOLD):
    """
    Label each candidate as Shortlisted or Rejected based on threshold.

    Args:
        ranked_results : ranked list of match dicts
        threshold      : match % cutoff for shortlisting (default 50%)

    Returns:
        list of dicts with 'status' key added
    """
    for result in ranked_results:
        if result["match_percent"] >= threshold:
            result["status"] = "Shortlisted"
        else:
            result["status"] = "Rejected"
    return ranked_results


def get_top_candidates(ranked_results, top_n=DEFAULT_TOP_N):
    """Return top N candidates from ranked list."""
    return ranked_results[:top_n]


def get_shortlisted(ranked_results):
    """Return only shortlisted candidates."""
    return [r for r in ranked_results if r.get("status") == "Shortlisted"]


def get_rejected(ranked_results):
    """Return only rejected candidates."""
    return [r for r in ranked_results if r.get("status") == "Rejected"]


# ─── DataFrame Export ─────────────────────────────────────────────────────────

def to_dataframe(ranked_results):
    """
    Convert ranked results to a pandas DataFrame for display and export.

    Returns:
        pandas DataFrame with key columns
    """
    if not ranked_results:
        return pd.DataFrame()

    rows = []
    for r in ranked_results:
        rows.append({
            "Rank"           : r.get("rank", "-"),
            "Candidate"      : r.get("filename", "unknown"),
            "Match %"        : r.get("match_percent", 0),
            "TF-IDF Score"   : r.get("tfidf_score", 0),
            "Skill Score"    : r.get("skill_score", 0),
            "Keyword Score"  : r.get("keyword_score", 0),
            "Matched Skills" : ", ".join(r.get("matched_skills", [])),
            "Missing Skills" : ", ".join(r.get("missing_skills", [])),
            "Status"         : r.get("status", "N/A")
        })

    df = pd.DataFrame(rows)
    return df


def get_ranking_stats(ranked_results):
    """
    Return statistics about the ranked candidate pool.
    """
    if not ranked_results:
        return {}

    shortlisted = get_shortlisted(ranked_results)
    rejected    = get_rejected(ranked_results)
    scores      = [r["match_percent"] for r in ranked_results]

    return {
        "total_candidates"  : len(ranked_results),
        "shortlisted_count" : len(shortlisted),
        "rejected_count"    : len(rejected),
        "shortlist_rate"    : round(len(shortlisted) / len(ranked_results) * 100, 1),
        "avg_match_percent" : round(sum(scores) / len(scores), 2),
        "highest_score"     : max(scores),
        "lowest_score"      : min(scores),
        "top_candidate"     : ranked_results[0]["filename"] if ranked_results else "N/A"
    }


# ─── Master Ranker ────────────────────────────────────────────────────────────

def rank_and_label(match_results, threshold=DEFAULT_SHORTLIST_THRESHOLD):
    """
    Master function — ranks candidates and labels them.

    Args:
        match_results : output from matcher.match_all_resumes()
        threshold     : shortlist cutoff percentage (default 50%)

    Returns:
        dict with ranked_results, stats, dataframe
    """
    ranked  = rank_candidates(match_results)
    labeled = label_candidates(ranked, threshold=threshold)
    stats   = get_ranking_stats(labeled)
    df      = to_dataframe(labeled)

    return {
        "ranked_results": labeled,
        "stats"         : stats,
        "dataframe"     : df
    }


# ─── Quick Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Simulated match results from matcher.py
    match_results = [
        {
            "filename"      : "john_doe.pdf",
            "match_percent" : 72.5,
            "tfidf_score"   : 0.68,
            "skill_score"   : 0.80,
            "keyword_score" : 0.60,
            "combined_score": 0.725,
            "matched_skills": ["python", "django", "aws", "docker", "git"],
            "missing_skills": ["kubernetes", "fastapi"]
        },
        {
            "filename"      : "jane_smith.pdf",
            "match_percent" : 85.3,
            "tfidf_score"   : 0.82,
            "skill_score"   : 0.90,
            "keyword_score" : 0.75,
            "combined_score": 0.853,
            "matched_skills": ["python", "fastapi", "aws", "docker", "kubernetes", "git"],
            "missing_skills": ["django"]
        },
        {
            "filename"      : "ali_raza.pdf",
            "match_percent" : 28.1,
            "tfidf_score"   : 0.22,
            "skill_score"   : 0.30,
            "keyword_score" : 0.20,
            "combined_score": 0.281,
            "matched_skills": ["sql"],
            "missing_skills": ["python", "django", "aws", "docker", "kubernetes"]
        }
    ]

    output = rank_and_label(match_results, threshold=50.0)

    print("── Ranker Output ──\n")
    print(output["dataframe"].to_string(index=False))

    print("\n── Ranking Stats ──")
    for k, v in output["stats"].items():
        print(f"  {k}: {v}")

    print("\n── Shortlisted Candidates ──")
    for r in get_shortlisted(output["ranked_results"]):
        print(f"  Rank {r['rank']}: {r['filename']} — {r['match_percent']}%")

    print("\n── Rejected Candidates ──")
    for r in get_rejected(output["ranked_results"]):
        print(f"  Rank {r['rank']}: {r['filename']} — {r['match_percent']}%")