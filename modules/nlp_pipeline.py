import re
import string
from collections import Counter

import nltk
import spacy

# ─── Download required NLTK data ──────────────────────────────────────────────
def download_nltk_resources():
    resources = [
        "punkt",
        "stopwords",
        "wordnet",
        "averaged_perceptron_tagger",
        "punkt_tab"
    ]
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            print(f"[WARNING] Could not download NLTK resource '{resource}': {e}")

download_nltk_resources()

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer

# ─── Load spaCy model ─────────────────────────────────────────────────────────
try:
    nlp = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except OSError:
    print("[WARNING] spaCy model 'en_core_web_sm' not found.")
    print("          Run: python -m spacy download en_core_web_sm")
    SPACY_AVAILABLE = False
    nlp = None

# ─── Initialize tools ─────────────────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
stemmer    = PorterStemmer()

ENGLISH_STOPWORDS = set(stopwords.words("english"))

# Resume-specific stopwords to add on top of NLTK defaults
RESUME_STOPWORDS = {
    "experience", "work", "working", "worked", "years", "year",
    "company", "team", "project", "projects", "using", "used",
    "also", "responsible", "responsibilities", "ability", "strong",
    "good", "excellent", "knowledge", "understanding", "including",
    "various", "multiple", "across", "within", "well", "ensure",
    "provide", "support", "develop", "manage", "help", "seeking",
    "looking", "join", "role", "position", "candidate", "required",
    "preferred", "plus", "bonus", "etc", "eg", "ie", "per",
    "one", "two", "three", "four", "five", "six", "seven", "eight",
    "new", "make", "use", "get", "set", "put", "may", "also",
    "take", "need", "want", "like", "know", "think", "time"
}

ALL_STOPWORDS = ENGLISH_STOPWORDS.union(RESUME_STOPWORDS)


# ─── Core NLP Functions ───────────────────────────────────────────────────────

def tokenize_words(text):
    """Split text into individual word tokens."""
    try:
        tokens = word_tokenize(text.lower())
    except Exception:
        tokens = text.lower().split()
    return tokens


def tokenize_sentences(text):
    """Split text into sentences."""
    try:
        return sent_tokenize(text)
    except Exception:
        return [s.strip() for s in text.split('.') if s.strip()]


def remove_stopwords(tokens):
    """Remove stopwords from a list of tokens."""
    return [t for t in tokens if t not in ALL_STOPWORDS]


def remove_punctuation_tokens(tokens):
    """Remove punctuation-only tokens."""
    return [t for t in tokens if t not in string.punctuation and t.strip()]


def remove_short_tokens(tokens, min_length=2):
    """Remove tokens shorter than min_length characters."""
    return [t for t in tokens if len(t) >= min_length]


def remove_numeric_tokens(tokens):
    """Remove purely numeric tokens."""
    return [t for t in tokens if not t.isnumeric()]


def lemmatize_tokens(tokens):
    """Lemmatize tokens — reduces words to their base form."""
    return [lemmatizer.lemmatize(t) for t in tokens]


def stem_tokens(tokens):
    """Stem tokens — more aggressive reduction than lemmatization."""
    return [stemmer.stem(t) for t in tokens]


def extract_named_entities(text):
    """
    Extract named entities using spaCy.
    Returns dict grouped by entity type: ORG, PERSON, GPE, DATE etc.
    """
    if not SPACY_AVAILABLE:
        return {}

    doc = nlp(text)
    entities = {}
    for ent in doc.ents:
        label = ent.label_
        if label not in entities:
            entities[label] = []
        if ent.text not in entities[label]:
            entities[label].append(ent.text)
    return entities


def extract_noun_phrases(text):
    """Extract noun phrases using spaCy — useful for skill detection."""
    if not SPACY_AVAILABLE:
        return []

    doc = nlp(text)
    return [chunk.text.lower() for chunk in doc.noun_chunks if len(chunk.text) > 2]


def get_pos_tags(text):
    """
    Get Part-of-Speech tags using NLTK.
    Returns list of (word, POS_tag) tuples.
    """
    tokens = word_tokenize(text.lower())
    return nltk.pos_tag(tokens)


def extract_nouns_verbs(text):
    """Extract only nouns and verbs — most meaningful for resume analysis."""
    pos_tags = get_pos_tags(text)
    nouns  = [w for w, tag in pos_tags if tag.startswith("NN")]
    verbs  = [w for w, tag in pos_tags if tag.startswith("VB")]
    return {"nouns": nouns, "verbs": verbs}


def get_word_frequency(tokens, top_n=15):
    """Return top N most frequent words from token list."""
    freq = Counter(tokens)
    return dict(freq.most_common(top_n))


def clean_token(token):
    """Clean a single token — remove non-alphanumeric chars."""
    return re.sub(r'[^a-z0-9]', '', token.lower())


# ─── Master Pipeline ──────────────────────────────────────────────────────────

def process_text(text, use_lemmatization=True, use_stemming=False):
    """
    Full NLP pipeline for a single text string.

    Steps:
        1. Tokenize into words
        2. Remove punctuation tokens
        3. Remove stopwords
        4. Remove numeric tokens
        5. Remove short tokens
        6. Lemmatize (or stem if preferred)

    Args:
        text             : input text string
        use_lemmatization: apply lemmatization (default True)
        use_stemming     : apply stemming instead of lemmatization

    Returns:
        dict with tokens, processed_tokens, and word frequencies
    """
    if not text or not text.strip():
        return {
            "raw_tokens"       : [],
            "processed_tokens" : [],
            "word_frequencies" : {},
            "token_count"      : 0,
            "unique_tokens"    : 0
        }

    # Step 1 — Tokenize
    tokens = tokenize_words(text)

    # Step 2 — Remove punctuation
    tokens = remove_punctuation_tokens(tokens)

    # Step 3 — Remove stopwords
    tokens = remove_stopwords(tokens)

    # Step 4 — Remove numbers
    tokens = remove_numeric_tokens(tokens)

    # Step 5 — Remove short tokens
    tokens = remove_short_tokens(tokens, min_length=2)

    # Step 6 — Clean each token
    tokens = [clean_token(t) for t in tokens]
    tokens = [t for t in tokens if t]  # remove empty strings after cleaning

    raw_tokens = tokens.copy()

    # Step 7 — Lemmatize or stem
    if use_stemming:
        tokens = stem_tokens(tokens)
    elif use_lemmatization:
        tokens = lemmatize_tokens(tokens)

    return {
        "raw_tokens"       : raw_tokens,
        "processed_tokens" : tokens,
        "word_frequencies" : get_word_frequency(tokens),
        "token_count"      : len(tokens),
        "unique_tokens"    : len(set(tokens))
    }


def process_resume(text):
    """
    Full NLP processing tailored for resumes.
    Returns processed tokens + named entities + noun phrases.
    """
    base = process_text(text, use_lemmatization=True)

    result = {
        **base,
        "named_entities" : extract_named_entities(text),
        "noun_phrases"   : extract_noun_phrases(text),
        "sentences"      : tokenize_sentences(text),
        "sentence_count" : len(tokenize_sentences(text))
    }
    return result


def process_job_description_nlp(text):
    """
    Full NLP processing tailored for job descriptions.
    Returns processed tokens + noun phrases + POS info.
    """
    base = process_text(text, use_lemmatization=True)

    nouns_verbs = extract_nouns_verbs(text)

    result = {
        **base,
        "noun_phrases"   : extract_noun_phrases(text),
        "key_nouns"      : list(set(nouns_verbs["nouns"])),
        "action_verbs"   : list(set(nouns_verbs["verbs"])),
        "sentence_count" : len(tokenize_sentences(text))
    }
    return result


def get_common_tokens(resume_tokens, jd_tokens):
    """
    Find common tokens between a resume and a job description.
    Useful for keyword overlap scoring.
    """
    resume_set = set(resume_tokens)
    jd_set     = set(jd_tokens)
    common     = resume_set.intersection(jd_set)
    return list(common)


def compute_token_overlap_score(resume_tokens, jd_tokens):
    """
    Compute what percentage of JD tokens appear in the resume.
    Returns a score between 0.0 and 1.0.
    """
    if not jd_tokens:
        return 0.0
    common = get_common_tokens(resume_tokens, jd_tokens)
    return round(len(common) / len(set(jd_tokens)), 4)


# ─── Quick Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":

    sample_resume = """
    Experienced Python developer with 5 years of experience in Django, Flask, and REST APIs.
    Worked extensively with PostgreSQL and MongoDB databases.
    Deployed applications on AWS using Docker and Kubernetes.
    Strong knowledge of machine learning using scikit-learn and TensorFlow.
    Bachelor's degree in Computer Science from FAST NUCES.
    Excellent communication and teamwork skills.
    """

    sample_jd = """
    We are looking for a Senior Python Developer with experience in Django and FastAPI.
    The candidate should have strong knowledge of PostgreSQL, Docker, and AWS.
    Experience with machine learning and data analysis is a plus.
    Must have a Bachelor's degree in Computer Science or related field.
    """

    print("── NLP Pipeline Test ──\n")

    # Process resume
    resume_result = process_resume(sample_resume)
    print(f"Resume Tokens     : {resume_result['processed_tokens'][:15]}")
    print(f"Token Count       : {resume_result['token_count']}")
    print(f"Unique Tokens     : {resume_result['unique_tokens']}")
    print(f"Word Frequencies  : {resume_result['word_frequencies']}")
    print(f"Sentence Count    : {resume_result['sentence_count']}")

    if SPACY_AVAILABLE:
        print(f"Named Entities    : {resume_result['named_entities']}")
        print(f"Noun Phrases      : {resume_result['noun_phrases'][:10]}")

    print()

    # Process JD
    jd_result = process_job_description_nlp(sample_jd)
    print(f"JD Tokens         : {jd_result['processed_tokens'][:15]}")
    print(f"Key Nouns         : {jd_result['key_nouns'][:10]}")
    print(f"Action Verbs      : {jd_result['action_verbs'][:10]}")

    print()

    # Overlap
    common = get_common_tokens(
        resume_result['processed_tokens'],
        jd_result['processed_tokens']
    )
    overlap_score = compute_token_overlap_score(
        resume_result['processed_tokens'],
        jd_result['processed_tokens']
    )
    print(f"Common Tokens     : {common}")
    print(f"Token Overlap Score: {overlap_score} ({round(overlap_score * 100, 1)}%)")