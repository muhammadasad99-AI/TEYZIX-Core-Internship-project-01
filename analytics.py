import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter


# ─── Skill Analytics ──────────────────────────────────────────────────────────

def get_most_demanded_skills(jd_skills, top_n=15):
    """
    Get the most demanded skills from a job description.

    Args:
        jd_skills : list of required skills from JD
        top_n     : number of top skills to return

    Returns:
        DataFrame with skill and count columns
    """
    freq = Counter(jd_skills)
    df   = pd.DataFrame(freq.most_common(top_n),
                        columns=["Skill", "Count"])
    return df


def get_candidate_skill_coverage(ranked_results, jd_skills):
    """
    For each candidate, compute how many JD skills they have.

    Returns:
        DataFrame with candidate skill coverage stats
    """
    rows = []
    for r in ranked_results:
        matched = r.get("matched_skills", [])
        missing = r.get("missing_skills", [])
        rows.append({
            "Candidate"     : r["filename"],
            "Matched Skills": len(matched),
            "Missing Skills": len(missing),
            "Total Required": len(jd_skills),
            "Coverage %"    : round(len(matched) / len(jd_skills) * 100, 1) if jd_skills else 0
        })
    return pd.DataFrame(rows)


def get_all_skills_from_resumes(processed_resumes):
    """
    Collect all skills across all resumes.

    Returns:
        Counter of skill frequencies
    """
    all_skills = []
    for r in processed_resumes:
        all_skills.extend(r.get("skills", []))
    return Counter(all_skills)


# ─── Candidate Distribution ───────────────────────────────────────────────────

def get_category_distribution(categories):
    """
    Get distribution of candidates across job categories.

    Args:
        categories : dict of {filename: category}

    Returns:
        DataFrame with Category and Count columns
    """
    counts = Counter(categories.values())
    df     = pd.DataFrame(counts.items(), columns=["Category", "Count"])
    df     = df.sort_values("Count", ascending=False).reset_index(drop=True)
    return df


def get_status_distribution(ranked_results):
    """
    Get shortlisted vs rejected counts.

    Returns:
        DataFrame with Status and Count columns
    """
    statuses = [r.get("status", "Unknown") for r in ranked_results]
    counts   = Counter(statuses)
    df       = pd.DataFrame(counts.items(), columns=["Status", "Count"])
    return df


def get_score_distribution(ranked_results):
    """
    Get match score distribution across all candidates.

    Returns:
        list of match percentages
    """
    return [r["match_percent"] for r in ranked_results]


# ─── Plotly Charts ────────────────────────────────────────────────────────────

CHART_COLORS = {
    "primary"   : "#4338CA",
    "success"   : "#15803D",
    "danger"    : "#B91C1C",
    "warning"   : "#B45309",
    "info"      : "#1D4ED8",
    "purple"    : "#7C3AED",
    "pink"      : "#DB2777",
    "teal"      : "#0F766E"
}

PLOTLY_THEME = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor" : "rgba(0,0,0,0)",
    "font"         : {"color": "#1E293B", "family": "Inter, sans-serif"},
    "margin"       : {"t": 40, "b": 40, "l": 40, "r": 20}
}

# Default axis styling — applied separately to avoid keyword conflicts
# with charts that also set their own xaxis/yaxis ranges.
AXIS_STYLE = dict(gridcolor="#E2E8F0", linecolor="#CBD5E1", zerolinecolor="#E2E8F0")


def apply_axis_style(fig):
    """Apply consistent light-theme grid/line styling to a figure's axes."""
    fig.update_xaxes(gridcolor="#E2E8F0", linecolor="#CBD5E1", zerolinecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#E2E8F0", linecolor="#CBD5E1", zerolinecolor="#E2E8F0")
    fig.update_layout(legend=dict(font=dict(color="#1E293B")))
    return fig


def chart_match_scores(ranked_results):
    """Bar chart of match percentages for all candidates."""
    names   = [r["filename"].replace(".pdf", "").replace(".docx", "")
               for r in ranked_results]
    scores  = [r["match_percent"] for r in ranked_results]
    colors  = [CHART_COLORS["success"] if s >= 50 else CHART_COLORS["danger"]
               for s in scores]

    fig = go.Figure(go.Bar(
        x           = scores,
        y           = names,
        orientation = "h",
        marker_color= colors,
        text        = [f"{s}%" for s in scores],
        textposition= "outside"
    ))

    fig.update_layout(
        title      = "Candidate Match Scores",
        xaxis_title= "Match %",
        yaxis_title= "Candidate",
        xaxis      = dict(range=[0, 110]),
        **PLOTLY_THEME
    )
    apply_axis_style(fig)
    return fig


def chart_skill_demand(jd_skills, top_n=15):
    """Horizontal bar chart of most demanded skills."""
    df = get_most_demanded_skills(jd_skills, top_n=top_n)

    if df.empty:
        return go.Figure()

    fig = px.bar(
        df,
        x         = "Count",
        y         = "Skill",
        orientation="h",
        color     = "Count",
        color_continuous_scale="Viridis",
        title     = "Most In-Demand Skills"
    )
    fig.update_layout(**PLOTLY_THEME)
    apply_axis_style(fig)
    return fig


def chart_category_distribution(categories):
    """Pie chart of candidate categories."""
    df = get_category_distribution(categories)

    if df.empty:
        return go.Figure()

    fig = px.pie(
        df,
        names  = "Category",
        values = "Count",
        title  = "Candidate Category Distribution",
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    fig.update_layout(**PLOTLY_THEME)
    return fig


def chart_status_distribution(ranked_results):
    """Donut chart of shortlisted vs rejected."""
    df = get_status_distribution(ranked_results)

    color_map = {
        "Shortlisted": CHART_COLORS["success"],
        "Rejected"   : CHART_COLORS["danger"]
    }

    fig = px.pie(
        df,
        names  = "Status",
        values = "Count",
        hole   = 0.45,
        title  = "Shortlisted vs Rejected",
        color  = "Status",
        color_discrete_map=color_map
    )
    fig.update_layout(**PLOTLY_THEME)
    return fig


def chart_score_histogram(ranked_results):
    """Histogram of match score distribution."""
    scores = get_score_distribution(ranked_results)

    fig = go.Figure(go.Histogram(
        x         = scores,
        nbinsx    = 10,
        marker_color= CHART_COLORS["primary"],
        opacity   = 0.85
    ))

    fig.add_vline(
        x          = 50,
        line_dash  = "dash",
        line_color = CHART_COLORS["warning"],
        annotation_text="Shortlist Threshold (50%)"
    )

    fig.update_layout(
        title      = "Score Distribution",
        xaxis_title= "Match %",
        yaxis_title= "Number of Candidates",
        **PLOTLY_THEME
    )
    apply_axis_style(fig)
    return fig


def chart_skill_gap_comparison(ranked_results, top_n=5):
    """
    Grouped bar chart comparing matched vs missing skills
    for top N candidates.
    """
    top     = ranked_results[:top_n]
    names   = [r["filename"].replace(".pdf","").replace(".docx","") for r in top]
    matched = [len(r.get("matched_skills", [])) for r in top]
    missing = [len(r.get("missing_skills", [])) for r in top]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name        = "Matched Skills",
        x           = names,
        y           = matched,
        marker_color= CHART_COLORS["success"]
    ))
    fig.add_trace(go.Bar(
        name        = "Missing Skills",
        x           = names,
        y           = missing,
        marker_color= CHART_COLORS["danger"]
    ))

    fig.update_layout(
        barmode    = "group",
        title      = f"Skill Gap — Top {top_n} Candidates",
        xaxis_title= "Candidate",
        yaxis_title= "Number of Skills",
        **PLOTLY_THEME
    )
    apply_axis_style(fig)
    return fig


def chart_radar_scores(result):
    """
    Radar chart showing TF-IDF, skill, and keyword scores
    for a single candidate.
    """
    categories = ["TF-IDF Score", "Skill Score", "Keyword Score"]
    values     = [
        result.get("tfidf_score", 0) * 100,
        result.get("skill_score", 0) * 100,
        result.get("keyword_score", 0) * 100
    ]
    values_closed = values + [values[0]]
    cats_closed   = categories + [categories[0]]

    fig = go.Figure(go.Scatterpolar(
        r    = values_closed,
        theta= cats_closed,
        fill = "toself",
        line_color = CHART_COLORS["primary"],
        fillcolor  = "rgba(79, 70, 229, 0.3)"
    ))

    fig.update_layout(
        polar = dict(
            radialaxis=dict(visible=True, range=[0, 100])
        ),
        title = f"Score Breakdown — {result.get('filename', '')}",
        **PLOTLY_THEME
    )
    return fig


# ─── Summary Analytics ────────────────────────────────────────────────────────

def generate_analytics_summary(ranked_results, categories, jd_data):
    """
    Generate a full analytics summary dict.

    Returns:
        dict with all analytics data
    """
    scores      = get_score_distribution(ranked_results)
    status_df   = get_status_distribution(ranked_results)
    category_df = get_category_distribution(categories)
    coverage_df = get_candidate_skill_coverage(
                    ranked_results,
                    jd_data.get("required_skills", []))

    shortlisted = len([r for r in ranked_results if r.get("status") == "Shortlisted"])
    rejected    = len([r for r in ranked_results if r.get("status") == "Rejected"])

    return {
        "total_candidates"  : len(ranked_results),
        "shortlisted"       : shortlisted,
        "rejected"          : rejected,
        "avg_score"         : round(sum(scores) / len(scores), 2) if scores else 0,
        "top_score"         : max(scores) if scores else 0,
        "score_distribution": scores,
        "category_breakdown": category_df.to_dict("records"),
        "skill_coverage"    : coverage_df.to_dict("records"),
        "top_skills_required": jd_data.get("required_skills", [])[:10]
    }


# ─── Quick Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Sample data for testing
    ranked_results = [
        {"filename": "john.pdf",  "match_percent": 72.5, "status": "Shortlisted",
         "tfidf_score": 0.68, "skill_score": 0.80, "keyword_score": 0.60,
         "matched_skills": ["python","django","aws"], "missing_skills": ["kubernetes","fastapi"]},
        {"filename": "jane.pdf",  "match_percent": 85.3, "status": "Shortlisted",
         "tfidf_score": 0.82, "skill_score": 0.90, "keyword_score": 0.75,
         "matched_skills": ["python","fastapi","aws","docker"], "missing_skills": ["django"]},
        {"filename": "ali.pdf",   "match_percent": 28.1, "status": "Rejected",
         "tfidf_score": 0.22, "skill_score": 0.30, "keyword_score": 0.20,
         "matched_skills": ["sql"], "missing_skills": ["python","docker","aws"]},
        {"filename": "sara.pdf",  "match_percent": 55.0, "status": "Shortlisted",
         "tfidf_score": 0.50, "skill_score": 0.60, "keyword_score": 0.45,
         "matched_skills": ["python","git","sql"], "missing_skills": ["docker","kubernetes"]},
    ]

    categories = {
        "john.pdf": "IT",
        "jane.pdf": "Data Science",
        "ali.pdf" : "Finance",
        "sara.pdf": "IT"
    }

    jd_data = {
        "required_skills": ["python","django","fastapi","postgresql","mongodb",
                            "aws","docker","kubernetes","machine learning","git"],
        "top_keywords"   : ["python","django","aws","docker","kubernetes"]
    }

    summary = generate_analytics_summary(ranked_results, categories, jd_data)

    print("── Analytics Summary ──\n")
    for k, v in summary.items():
        if not isinstance(v, list):
            print(f"  {k}: {v}")

    print(f"\n  Top Skills Required : {summary['top_skills_required']}")
    print(f"  Category Breakdown  : {summary['category_breakdown']}")
    print("\n[INFO] Charts available in Streamlit app (app.py)")