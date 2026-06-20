import re
import string


def remove_urls(text):
    """Remove all URLs and website links."""
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'www\.\S+', '', text)
    return text


def remove_emails(text):
    """Remove email addresses."""
    text = re.sub(r'[\w\.-]+@[\w\.-]+\.\w+', '', text)
    return text


def remove_phone_numbers(text):
    """Remove phone numbers in various formats."""
    text = re.sub(r'(\+?\d[\d\s\-().]{7,}\d)', '', text)
    return text


def remove_special_characters(text):
    """Remove special characters but keep letters, numbers, and basic punctuation."""
    text = re.sub(r'[^\w\s\.,\-]', ' ', text)
    return text


def remove_extra_whitespace(text):
    """Remove extra spaces, tabs, and blank lines."""
    text = re.sub(r'\t', ' ', text)
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return '\n'.join(lines)


def remove_page_numbers(text):
    """Remove standalone page numbers like 'Page 1', '1 of 3', or lone digits on a line."""
    text = re.sub(r'\bpage\s*\d+\b', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\b\d*\s*of\s*\d+\b', '', text, flags=re.IGNORECASE)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    return text


def remove_resume_noise(text):
    """
    Remove common resume boilerplate and noise phrases
    that add no value to NLP processing.
    """
    noise_patterns = [
        r'curriculum vitae',
        r'references available upon request',
        r'references available on request',
        r'reference available',
        r'date of birth\s*:.*',
        r'nationality\s*:.*',
        r'marital status\s*:.*',
        r'gender\s*:.*',
        r'religion\s*:.*',
        r'declaration\s*:.*',
        r'i hereby declare.*',
        r'place\s*:.*',
        r'date\s*:\s*\d+.*',
    ]
    for pattern in noise_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    return text


def remove_punctuation_lines(text):
    """Remove lines that are only punctuation or dashes (dividers)."""
    lines = text.splitlines()
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if stripped and not re.fullmatch(r'[-_=*#|~. ]+', stripped):
            cleaned.append(line)
    return '\n'.join(cleaned)


def normalize_section_headers(text):
    """
    Normalize common resume section headers so NLP
    can identify sections consistently.
    """
    headers = {
        r'\b(work experience|professional experience|employment history|experience)\b': 'EXPERIENCE',
        r'\b(educational background|academic background|education)\b': 'EDUCATION',
        r'\b(technical skills|core competencies|key skills|skills)\b': 'SKILLS',
        r'\b(certifications|certificates|certification)\b': 'CERTIFICATIONS',
        r'\b(projects|personal projects|academic projects)\b': 'PROJECTS',
        r'\b(summary|professional summary|career objective|objective|profile)\b': 'SUMMARY',
        r'\b(achievements|accomplishments|awards)\b': 'ACHIEVEMENTS',
        r'\b(languages|language proficiency)\b': 'LANGUAGES',
        r'\b(hobbies|interests|extracurricular)\b': 'INTERESTS',
    }
    for pattern, replacement in headers.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def to_lowercase(text):
    """Convert all text to lowercase."""
    return text.lower()


def clean_text(text, lowercase=True):
    """
    Master cleaning function — runs all cleaning steps in order.
    
    Args:
        text      : raw extracted resume text
        lowercase : whether to lowercase the output (default True)
    
    Returns:
        cleaned text string
    """
    if not text or not text.strip():
        return ""

    text = remove_urls(text)
    text = remove_emails(text)
    text = remove_phone_numbers(text)
    text = remove_page_numbers(text)
    text = remove_resume_noise(text)
    text = remove_punctuation_lines(text)
    text = normalize_section_headers(text)
    text = remove_special_characters(text)
    text = remove_extra_whitespace(text)

    if lowercase:
        text = to_lowercase(text)

    return text.strip()


def clean_for_display(text):
    """
    Lighter cleaning for display purposes — keeps structure intact.
    Only removes noise, URLs, emails, phones. Does NOT lowercase.
    """
    if not text or not text.strip():
        return ""

    text = remove_urls(text)
    text = remove_emails(text)
    text = remove_phone_numbers(text)
    text = remove_page_numbers(text)
    text = remove_resume_noise(text)
    text = remove_punctuation_lines(text)
    text = remove_extra_whitespace(text)

    return text.strip()


def get_cleaning_stats(original_text, cleaned_text):
    """Return a summary of what was removed during cleaning."""
    original_words = len(original_text.split())
    cleaned_words  = len(cleaned_text.split())
    removed_words  = original_words - cleaned_words
    reduction_pct  = round((removed_words / original_words * 100), 1) if original_words > 0 else 0

    return {
        "original_chars"  : len(original_text),
        "cleaned_chars"   : len(cleaned_text),
        "original_words"  : original_words,
        "cleaned_words"   : cleaned_words,
        "removed_words"   : removed_words,
        "reduction_percent": reduction_pct
    }


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample_text = """
    John Doe
    Email: john.doe@gmail.com | Phone: +92-300-1234567
    www.linkedin.com/in/johndoe | https://github.com/johndoe

    ========================================

    PROFESSIONAL SUMMARY
    Experienced software engineer with 5+ years in Python development.

    WORK EXPERIENCE
    Software Engineer — ABC Company (2020–2023)
    - Developed REST APIs using Django and Flask
    - Worked with PostgreSQL and MongoDB databases

    ----------------------------------------

    EDUCATIONAL BACKGROUND
    BS Computer Science — FAST NUCES (2016–2020)

    TECHNICAL SKILLS
    Python, Django, Flask, SQL, Git, Docker, AWS

    CERTIFICATIONS
    AWS Certified Developer — 2022

    Date of Birth: 15 January 1998
    Marital Status: Single
    I hereby declare that the above information is true.

    Page 1 of 2
    """

    print("── Original Text ──")
    print(sample_text)

    cleaned = clean_text(sample_text)
    print("\n── Cleaned Text ──")
    print(cleaned)

    stats = get_cleaning_stats(sample_text, cleaned)
    print("\n── Cleaning Stats ──")
    for k, v in stats.items():
        print(f"  {k}: {v}")