import re
import string
from collections import Counter


# ─── Master Skills Database ───────────────────────────────────────────────────

SKILLS_DATABASE = {
    "programming_languages": [
        "python", "java", "javascript", "typescript", "c++", "c#", "c", "r", "go",
        "golang", "rust", "swift", "kotlin", "php", "ruby", "scala", "matlab",
        "perl", "shell", "bash", "powershell", "dart", "lua"
    ],
    "web_frameworks": [
        "django", "flask", "fastapi", "spring", "springboot", "express", "react",
        "angular", "vue", "nodejs", "next.js", "nuxt", "laravel", "rails",
        "asp.net", "jquery", "bootstrap", "tailwind", "svelte"
    ],
    "databases": [
        "sql", "mysql", "postgresql", "mongodb", "sqlite", "oracle", "redis",
        "cassandra", "elasticsearch", "dynamodb", "firebase", "mariadb",
        "neo4j", "influxdb", "hbase", "snowflake", "bigquery"
    ],
    "cloud_devops": [
        "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "jenkins",
        "terraform", "ansible", "ci/cd", "git", "github", "gitlab", "bitbucket",
        "linux", "unix", "nginx", "apache", "helm", "prometheus", "grafana"
    ],
    "data_ml": [
        "machine learning", "deep learning", "nlp", "natural language processing",
        "computer vision", "tensorflow", "pytorch", "keras", "scikit-learn",
        "pandas", "numpy", "matplotlib", "seaborn", "spark", "hadoop",
        "data analysis", "data science", "statistics", "tableau", "power bi",
        "excel", "data visualization", "feature engineering", "model training"
    ],
    "it_concepts": [
        "rest api", "restful", "microservices", "agile", "scrum", "kanban",
        "oop", "object oriented", "design patterns", "system design",
        "data structures", "algorithms", "networking", "cybersecurity",
        "blockchain", "cloud computing", "devops", "testing", "debugging"
    ],
    "finance": [
        "accounting", "financial analysis", "budgeting", "forecasting",
        "financial modeling", "excel", "quickbooks", "sap", "erp",
        "tax", "auditing", "risk management", "investment", "portfolio",
        "valuation", "balance sheet", "cash flow", "financial reporting"
    ],
    "marketing": [
        "seo", "sem", "social media", "content marketing", "email marketing",
        "google analytics", "facebook ads", "digital marketing", "branding",
        "market research", "crm", "salesforce", "hubspot", "copywriting",
        "campaign management", "lead generation", "ppc", "affiliate marketing"
    ],
    "engineering": [
        "autocad", "solidworks", "matlab", "catia", "ansys", "project management",
        "quality control", "six sigma", "lean manufacturing", "cad", "cam",
        "mechanical design", "civil engineering", "structural analysis",
        "electrical engineering", "circuit design", "plc", "scada"
    ],
    "soft_skills": [
        "communication", "teamwork", "leadership", "problem solving",
        "critical thinking", "time management", "adaptability", "creativity",
        "collaboration", "presentation", "analytical", "detail oriented",
        "multitasking", "decision making", "conflict resolution"
    ]
}

# Flatten all skills into one list for quick lookup
ALL_SKILLS = []
for category, skills in SKILLS_DATABASE.items():
    ALL_SKILLS.extend(skills)
ALL_SKILLS = list(set(ALL_SKILLS))


# ─── Job Category Keywords ─────────────────────────────────────────────────────

CATEGORY_KEYWORDS = {
    "IT": [
        "software", "developer", "engineer", "programmer", "coding", "python",
        "java", "web", "backend", "frontend", "fullstack", "devops", "cloud",
        "database", "api", "system", "network", "cybersecurity", "it support"
    ],
    "Data Science": [
        "data scientist", "machine learning", "deep learning", "nlp", "ai",
        "artificial intelligence", "data analysis", "analytics", "tensorflow",
        "pytorch", "big data", "data engineer", "business intelligence"
    ],
    "Marketing": [
        "marketing", "seo", "social media", "digital marketing", "content",
        "branding", "campaign", "advertising", "market research", "crm",
        "lead generation", "email marketing", "growth hacker"
    ],
    "Finance": [
        "finance", "accounting", "auditing", "tax", "investment", "banking",
        "financial analyst", "budget", "risk", "portfolio", "cpa", "cfa",
        "financial modeling", "treasury", "insurance"
    ],
    "Engineering": [
        "mechanical", "civil", "electrical", "structural", "manufacturing",
        "autocad", "solidworks", "quality control", "six sigma", "lean",
        "production", "maintenance", "safety engineer"
    ],
    "HR": [
        "human resources", "hr", "recruitment", "talent acquisition", "payroll",
        "onboarding", "employee relations", "performance management",
        "training", "organizational development", "hris"
    ],
    "Sales": [
        "sales", "business development", "account manager", "revenue",
        "client relationship", "b2b", "b2c", "sales target", "crm",
        "negotiation", "closing deals", "cold calling"
    ]
}


# ─── Experience Level Patterns ─────────────────────────────────────────────────

EXPERIENCE_PATTERNS = {
    "entry": [
        r'\b(0[\-–]?1|0[\-–]?2)\s*years?\b',
        r'\bentry[\s-]level\b',
        r'\bfresh\s*graduate\b',
        r'\bjunior\b',
        r'\bintern\b',
        r'\bno experience required\b'
    ],
    "mid": [
        r'\b(2[\-–]?5|3[\-–]?5|2[\-–]?4)\s*years?\b',
        r'\bmid[\s-]level\b',
        r'\bintermediate\b',
    ],
    "senior": [
        r'\b(5[\-–]?\+|7[\-–]?\+|8[\-–]?\+|10[\-–]?\+)\s*years?\b',
        r'\bsenior\b',
        r'\blead\b',
        r'\bprincipal\b',
        r'\bstaff\b',
        r'\barchitect\b'
    ]
}


# ─── Core Functions ────────────────────────────────────────────────────────────

def normalize_text(text):
    """Lowercase and remove extra whitespace for processing."""
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def extract_skills(text):
    """
    Extract skills from text by matching against the skills database.
    Returns a dict with skills grouped by category.
    """
    normalized = normalize_text(text)
    found_skills = {}

    for category, skills in SKILLS_DATABASE.items():
        matched = []
        for skill in skills:
            # Use word boundary matching for accurate detection
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, normalized):
                matched.append(skill)
        if matched:
            found_skills[category] = matched

    return found_skills


def extract_all_skills_flat(text):
    """Return a flat list of all matched skills (no categories)."""
    categorized = extract_skills(text)
    flat = []
    for skills in categorized.values():
        flat.extend(skills)
    return list(set(flat))


def extract_keywords(text, top_n=20):
    """
    Extract top N important keywords from JD text using
    frequency analysis after removing stopwords.
    """
    stopwords = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "must", "that",
        "this", "these", "those", "we", "you", "our", "your", "their", "its",
        "it", "as", "if", "not", "no", "so", "up", "out", "about", "into",
        "than", "then", "also", "other", "any", "all", "both", "each",
        "experience", "required", "preferred", "responsibilities", "role",
        "position", "candidate", "team", "work", "strong", "good", "great",
        "ability", "excellent", "knowledge", "understanding", "including",
        "across", "within", "well", "using", "ensure", "provide", "support",
        "develop", "manage", "help", "looking", "join", "seeking", "who"
    }

    normalized = normalize_text(text)
    # Remove punctuation
    normalized = normalized.translate(str.maketrans('', '', string.punctuation))
    words = normalized.split()
    # Filter stopwords and short words
    keywords = [w for w in words if w not in stopwords and len(w) > 3]
    freq = Counter(keywords)
    return [word for word, count in freq.most_common(top_n)]


def detect_experience_level(text):
    """
    Detect required experience level from JD text.
    Returns: 'entry', 'mid', 'senior', or 'not specified'
    """
    normalized = normalize_text(text)
    for level, patterns in EXPERIENCE_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, normalized, re.IGNORECASE):
                return level
    return "not specified"


def detect_job_category(text):
    """
    Detect the job category from JD text.
    Returns the best matching category.
    """
    normalized = normalize_text(text)
    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            pattern = r'\b' + re.escape(keyword) + r'\b'
            matches = re.findall(pattern, normalized)
            score += len(matches)
        scores[category] = score

    best_category = max(scores, key=scores.get)
    return best_category if scores[best_category] > 0 else "General"


def extract_education_requirements(text):
    """Extract education requirements mentioned in JD."""
    degrees = {
        "phd": r'\b(ph\.?d|doctorate|doctoral)\b',
        "masters": r'\b(master[s]?|msc|mba|m\.s\.?|m\.a\.?|postgraduate)\b',
        "bachelors": r'\b(bachelor[s]?|bsc|b\.s\.?|b\.a\.?|bs|ba|undergraduate|degree)\b',
        "diploma": r'\b(diploma|associate[s]?|hnd)\b'
    }

    normalized = normalize_text(text)
    found = []
    for degree, pattern in degrees.items():
        if re.search(pattern, normalized, re.IGNORECASE):
            found.append(degree)
    return found if found else ["not specified"]


def extract_job_title(text):
    """Extract likely job title from first few lines of JD."""
    lines = text.strip().splitlines()
    for line in lines[:5]:
        line = line.strip()
        if line and len(line) < 80 and len(line) > 5:
            return line
    return "Not specified"


def process_job_description(jd_text):
    """
    Master function — processes a full job description.
    Returns a structured dict with all extracted information.

    Args:
        jd_text : raw job description text (string)

    Returns:
        dict with keys: title, category, experience_level,
                        skills, keywords, education, raw_text
    """
    if not jd_text or not jd_text.strip():
        return {"error": "Empty job description provided."}

    skills_by_category = extract_skills(jd_text)
    flat_skills        = extract_all_skills_flat(jd_text)
    keywords           = extract_keywords(jd_text, top_n=20)
    experience_level   = detect_experience_level(jd_text)
    category           = detect_job_category(jd_text)
    education          = extract_education_requirements(jd_text)
    title              = extract_job_title(jd_text)

    return {
        "title"             : title,
        "category"          : category,
        "experience_level"  : experience_level,
        "education_required": education,
        "skills_by_category": skills_by_category,
        "required_skills"   : flat_skills,
        "top_keywords"      : keywords,
        "raw_text"          : jd_text.strip()
    }


def load_jd_from_file(file_path):
    """Load a job description from a .txt file."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"[ERROR] Could not read JD file '{file_path}': {e}")
        return ""


# ─── Quick Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":

    sample_jd = """
    Senior Python Developer

    We are looking for an experienced Senior Python Developer to join our growing team.

    Responsibilities:
    - Design and develop scalable REST APIs using Django and FastAPI
    - Work with PostgreSQL and MongoDB databases
    - Deploy applications on AWS using Docker and Kubernetes
    - Collaborate with data science teams using machine learning pipelines
    - Write clean, testable code following OOP principles
    - Participate in Agile/Scrum ceremonies

    Requirements:
    - 5+ years of experience in Python development
    - Strong knowledge of Django, Flask, or FastAPI
    - Experience with SQL and NoSQL databases (PostgreSQL, MongoDB)
    - Familiarity with AWS, Docker, and CI/CD pipelines
    - Experience with Git and GitHub
    - Bachelor's degree in Computer Science or related field
    - Excellent communication and teamwork skills

    Preferred:
    - Experience with machine learning or data science
    - Knowledge of React or Angular for full-stack development
    - AWS certification is a plus
    """

    result = process_job_description(sample_jd)

    print("── JD Processor Output ──\n")
    print(f"Job Title        : {result['title']}")
    print(f"Category         : {result['category']}")
    print(f"Experience Level : {result['experience_level']}")
    print(f"Education        : {result['education_required']}")
    print(f"\nRequired Skills  : {result['required_skills']}")
    print(f"\nSkills by Category:")
    for cat, skills in result['skills_by_category'].items():
        print(f"  {cat}: {skills}")
    print(f"\nTop Keywords     : {result['top_keywords']}")