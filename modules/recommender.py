# ─── Learning Resources Map ───────────────────────────────────────────────────

LEARNING_RESOURCES = {
    "python"            : "https://docs.python.org/3/tutorial/",
    "django"            : "https://docs.djangoproject.com/en/stable/",
    "flask"             : "https://flask.palletsprojects.com/",
    "fastapi"           : "https://fastapi.tiangolo.com/",
    "react"             : "https://react.dev/",
    "javascript"        : "https://javascript.info/",
    "typescript"        : "https://www.typescriptlang.org/docs/",
    "docker"            : "https://docs.docker.com/get-started/",
    "kubernetes"        : "https://kubernetes.io/docs/tutorials/",
    "aws"               : "https://aws.amazon.com/training/",
    "azure"             : "https://learn.microsoft.com/en-us/azure/",
    "gcp"               : "https://cloud.google.com/learn/",
    "git"               : "https://git-scm.com/book/en/v2",
    "machine learning"  : "https://www.coursera.org/learn/machine-learning",
    "deep learning"     : "https://www.deeplearning.ai/",
    "nlp"               : "https://huggingface.co/learn/nlp-course/",
    "tensorflow"        : "https://www.tensorflow.org/tutorials",
    "pytorch"           : "https://pytorch.org/tutorials/",
    "scikit-learn"      : "https://scikit-learn.org/stable/tutorial/",
    "pandas"            : "https://pandas.pydata.org/docs/getting_started/",
    "numpy"             : "https://numpy.org/learn/",
    "sql"               : "https://www.w3schools.com/sql/",
    "postgresql"        : "https://www.postgresql.org/docs/",
    "mongodb"           : "https://www.mongodb.com/docs/manual/tutorial/",
    "tableau"           : "https://www.tableau.com/learn/training",
    "power bi"          : "https://learn.microsoft.com/en-us/power-bi/",
    "excel"             : "https://support.microsoft.com/en-us/excel",
    "accounting"        : "https://www.coursera.org/courses?query=accounting",
    "financial modeling": "https://corporatefinanceinstitute.com/",
    "seo"               : "https://moz.com/beginners-guide-to-seo",
    "digital marketing" : "https://learndigital.withgoogle.com/digitalgarage",
    "autocad"           : "https://www.autodesk.com/learning",
    "six sigma"         : "https://www.asq.org/cert/six-sigma-green-belt",
    "communication"     : "https://www.coursera.org/courses?query=communication+skills",
    "leadership"        : "https://www.coursera.org/courses?query=leadership",
    "agile"             : "https://www.agilealliance.org/agile101/",
    "scrum"             : "https://www.scrum.org/resources/what-is-scrum",
}

# ─── Priority Skill Categories ────────────────────────────────────────────────

HIGH_PRIORITY_SKILLS = {
    "python", "java", "javascript", "machine learning", "deep learning",
    "aws", "docker", "kubernetes", "sql", "postgresql", "mongodb",
    "django", "flask", "fastapi", "react", "git", "tensorflow", "pytorch"
}


# ─── Core Functions ───────────────────────────────────────────────────────────

def get_skill_gaps(resume_skills, jd_skills):
    """
    Identify skill gaps between resume and job description.

    Args:
        resume_skills : list of skills found in resume
        jd_skills     : list of skills required in JD

    Returns:
        dict with missing skills, matched skills, gap percentage
    """
    resume_set  = set([s.lower().strip() for s in resume_skills])
    jd_set      = set([s.lower().strip() for s in jd_skills])

    matched     = resume_set.intersection(jd_set)
    missing     = jd_set - resume_set
    extra       = resume_set - jd_set  # skills in resume but not in JD

    gap_percent = round((len(missing) / len(jd_set)) * 100, 1) if jd_set else 0.0

    return {
        "matched_skills"  : sorted(list(matched)),
        "missing_skills"  : sorted(list(missing)),
        "extra_skills"    : sorted(list(extra)),
        "gap_percent"     : gap_percent,
        "match_count"     : len(matched),
        "missing_count"   : len(missing),
        "total_required"  : len(jd_set)
    }


def prioritize_gaps(missing_skills):
    """
    Sort missing skills by priority — high-demand skills first.

    Returns:
        dict with 'high_priority' and 'normal_priority' lists
    """
    high   = [s for s in missing_skills if s.lower() in HIGH_PRIORITY_SKILLS]
    normal = [s for s in missing_skills if s.lower() not in HIGH_PRIORITY_SKILLS]

    return {
        "high_priority"  : high,
        "normal_priority": normal
    }


def get_learning_resources(missing_skills):
    """
    Return learning resource links for missing skills.

    Returns:
        list of dicts with skill name and resource URL
    """
    resources = []
    for skill in missing_skills:
        skill_lower = skill.lower()
        url = LEARNING_RESOURCES.get(skill_lower, None)
        resources.append({
            "skill"   : skill,
            "resource": url if url else f"https://www.google.com/search?q=learn+{skill.replace(' ', '+')}+tutorial"
        })
    return resources


def generate_improvement_areas(gap_analysis, match_percent, category):
    """
    Generate improvement suggestions based on gap analysis.

    Args:
        gap_analysis  : output from get_skill_gaps()
        match_percent : overall match percentage
        category      : predicted job category

    Returns:
        list of improvement suggestion strings
    """
    suggestions = []
    missing     = gap_analysis["missing_skills"]
    gap_pct     = gap_analysis["gap_percent"]

    # Overall match advice
    if match_percent < 30:
        suggestions.append(
            f"Your profile is currently a weak match for this role ({match_percent}%). "
            f"Consider building foundational skills before applying."
        )
    elif match_percent < 50:
        suggestions.append(
            f"You have a moderate match ({match_percent}%). Focusing on the missing "
            f"skills below will significantly improve your chances."
        )
    elif match_percent < 75:
        suggestions.append(
            f"You are a good candidate ({match_percent}%). Closing the remaining "
            f"skill gaps will make your profile very competitive."
        )
    else:
        suggestions.append(
            f"Excellent match ({match_percent}%)! You are highly qualified for "
            f"this role. Focus on showcasing your experience in your resume."
        )

    # Skill gap advice
    if missing:
        priority = prioritize_gaps(missing)
        if priority["high_priority"]:
            suggestions.append(
                f"High-priority skills to learn: {', '.join(priority['high_priority'])}. "
                f"These are in high demand and will greatly boost your profile."
            )
        if priority["normal_priority"]:
            suggestions.append(
                f"Additional skills to consider: {', '.join(priority['normal_priority'])}."
            )
    else:
        suggestions.append(
            "You have all the required skills for this position. "
            "Make sure they are clearly highlighted in your resume."
        )

    # Category-specific advice
    category_advice = {
        "IT": "Consider getting cloud certifications (AWS, Azure, GCP) to stand out.",
        "Data Science": "Build a portfolio of ML projects on GitHub or Kaggle to demonstrate skills.",
        "Marketing": "Showcase campaign metrics and ROI results in your resume.",
        "Finance": "Professional certifications like CFA, CPA, or ACCA add significant value.",
        "Engineering": "Include CAD portfolios and project outcomes with measurable results.",
        "HR": "Highlight employee retention rates and recruitment success metrics.",
        "Sales": "Quantify your sales achievements with revenue numbers and percentages."
    }

    if category in category_advice:
        suggestions.append(category_advice[category])

    # General advice
    suggestions.append(
        "Tailor your resume keywords to match the job description language — "
        "many companies use ATS (Applicant Tracking Systems) that scan for keywords."
    )

    return suggestions


def suggest_better_job_matches(match_percent, category, all_categories=None):
    """
    Suggest alternative job roles if current match is low.

    Returns:
        list of alternative job role suggestions
    """
    if match_percent >= 60:
        return []  # Good match — no need for alternatives

    ALTERNATIVE_ROLES = {
        "IT"          : ["Junior Developer", "IT Support Specialist", "QA Engineer", "Technical Writer"],
        "Data Science": ["Data Analyst", "Business Intelligence Analyst", "ML Engineer Intern", "Research Assistant"],
        "Marketing"   : ["Content Writer", "Social Media Coordinator", "SEO Specialist", "Marketing Assistant"],
        "Finance"     : ["Accounts Assistant", "Financial Coordinator", "Junior Analyst", "Bookkeeper"],
        "Engineering" : ["Junior Engineer", "Drafter", "Technical Support", "Quality Inspector"],
        "HR"          : ["HR Coordinator", "Recruiter", "Admin Assistant", "Payroll Clerk"],
        "Sales"       : ["Sales Coordinator", "Customer Service Rep", "Account Executive", "Inside Sales Rep"]
    }

    alternatives = ALTERNATIVE_ROLES.get(category, ["Entry-level roles in your field"])
    return alternatives


# ─── Master Recommender ───────────────────────────────────────────────────────

def generate_recommendations(resume_skills, jd_skills,
                             match_percent, category):
    """
    Master function — generates full recommendations for a candidate.

    Args:
        resume_skills : list of skills from resume
        jd_skills     : list of required skills from JD
        match_percent : overall match percentage
        category      : predicted job category

    Returns:
        dict with gap analysis, improvements, resources, alternatives
    """
    gap_analysis   = get_skill_gaps(resume_skills, jd_skills)
    priorities     = prioritize_gaps(gap_analysis["missing_skills"])
    resources      = get_learning_resources(gap_analysis["missing_skills"])
    improvements   = generate_improvement_areas(gap_analysis, match_percent, category)
    alternatives   = suggest_better_job_matches(match_percent, category)

    return {
        "gap_analysis"      : gap_analysis,
        "priority_gaps"     : priorities,
        "learning_resources": resources,
        "improvement_areas" : improvements,
        "alternative_roles" : alternatives,
        "summary"           : {
            "match_percent"   : match_percent,
            "category"        : category,
            "skills_matched"  : gap_analysis["match_count"],
            "skills_missing"  : gap_analysis["missing_count"],
            "skills_required" : gap_analysis["total_required"],
            "gap_percent"     : gap_analysis["gap_percent"]
        }
    }


def batch_recommendations(ranked_results, jd_skills, categories):
    """
    Generate recommendations for all candidates.

    Args:
        ranked_results : list of ranked match dicts
        jd_skills      : required skills from JD
        categories     : dict of {filename: category}

    Returns:
        dict of {filename: recommendations}
    """
    all_recs = {}
    for result in ranked_results:
        fname    = result["filename"]
        category = categories.get(fname, "General")
        recs     = generate_recommendations(
            resume_skills = result.get("matched_skills", []) + result.get("missing_skills", []),
            jd_skills     = jd_skills,
            match_percent = result["match_percent"],
            category      = category
        )
        all_recs[fname] = recs
    return all_recs


# ─── Quick Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":

    resume_skills = ["python", "django", "postgresql", "aws", "git", "communication"]
    jd_skills     = ["python", "django", "fastapi", "postgresql", "mongodb",
                     "aws", "docker", "kubernetes", "machine learning", "git"]

    result = generate_recommendations(
        resume_skills = resume_skills,
        jd_skills     = jd_skills,
        match_percent = 58.5,
        category      = "IT"
    )

    print("── Recommender Output ──\n")
    print(f"Match %          : {result['summary']['match_percent']}%")
    print(f"Category         : {result['summary']['category']}")
    print(f"Skills Matched   : {result['summary']['skills_matched']} / {result['summary']['skills_required']}")
    print(f"Gap %            : {result['summary']['gap_percent']}%")

    print(f"\nMatched Skills   : {result['gap_analysis']['matched_skills']}")
    print(f"Missing Skills   : {result['gap_analysis']['missing_skills']}")

    print(f"\nHigh Priority Gaps : {result['priority_gaps']['high_priority']}")
    print(f"Normal Priority    : {result['priority_gaps']['normal_priority']}")

    print(f"\nImprovement Areas:")
    for i, tip in enumerate(result['improvement_areas'], 1):
        print(f"  {i}. {tip}")

    print(f"\nLearning Resources:")
    for r in result['learning_resources']:
        print(f"  {r['skill']:20s} → {r['resource']}")

    if result['alternative_roles']:
        print(f"\nAlternative Roles : {result['alternative_roles']}")