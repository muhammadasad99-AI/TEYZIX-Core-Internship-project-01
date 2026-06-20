import os
import sys
import json
import pandas as pd

# ─── Add project root to path ─────────────────────────────────────────────────
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.resume_parser   import parse_resume_folder, extract_text
from modules.text_cleaner    import clean_text, clean_for_display
from modules.jd_processor    import process_job_description, load_jd_from_file
from modules.nlp_pipeline    import process_resume, process_job_description_nlp
from modules.feature_engineer import build_tfidf_vectorizer
from modules.matcher         import match_all_resumes, get_match_summary
from modules.ranker          import rank_and_label, get_shortlisted, get_rejected
from modules.classifier      import load_classifier, classify_batch, rule_based_classify
from modules.recommender     import generate_recommendations, batch_recommendations


# ─── Config ───────────────────────────────────────────────────────────────────

RESUME_FOLDER  = os.path.join("data", "resumes")
JD_FOLDER      = os.path.join("data", "job_descriptions")
OUTPUT_FOLDER  = "outputs"
THRESHOLD      = 50.0   # shortlist threshold %


# ─── Helper ───────────────────────────────────────────────────────────────────

def print_divider(title=""):
    width = 60
    if title:
        print(f"\n{'─' * 5} {title} {'─' * (width - len(title) - 7)}")
    else:
        print("─" * width)


def save_results(df, filename="ranked_candidates.csv"):
    """Save ranked results DataFrame to outputs folder."""
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    path = os.path.join(OUTPUT_FOLDER, filename)
    df.to_csv(path, index=False)
    print(f"[INFO] Results saved to: {path}")
    return path


# ─── Pipeline Steps ───────────────────────────────────────────────────────────

def step1_parse_resumes():
    """Step 1 — Parse all resumes from data/resumes/"""
    print_divider("STEP 1: Parsing Resumes")

    if not os.path.exists(RESUME_FOLDER):
        print(f"[ERROR] Resume folder not found: {RESUME_FOLDER}")
        return []

    raw_resumes = parse_resume_folder(RESUME_FOLDER)

    if not raw_resumes:
        print("[ERROR] No resumes found. Add PDF/DOCX files to data/resumes/")
        return []

    print(f"[OK] Parsed {len(raw_resumes)} resume(s)")
    return raw_resumes


def step2_clean_resumes(raw_resumes):
    """Step 2 — Clean and preprocess resume text."""
    print_divider("STEP 2: Cleaning Resume Text")

    cleaned = []
    for r in raw_resumes:
        clean = clean_text(r["text"])
        cleaned.append({
            "filename": r["filename"],
            "filepath": r["filepath"],
            "raw_text": r["text"],
            "text"    : clean
        })
        print(f"[OK] Cleaned: {r['filename']} ({len(clean.split())} words)")

    return cleaned


def step3_nlp_resumes(cleaned_resumes):
    """Step 3 — Run NLP pipeline on each resume."""
    print_divider("STEP 3: NLP Processing")

    processed = []
    for r in cleaned_resumes:
        nlp_result = process_resume(r["text"])
        processed.append({
            **r,
            "tokens": nlp_result["processed_tokens"],
            "skills": nlp_result["processed_tokens"]  # refined by feature engineer
        })
        print(f"[OK] NLP done: {r['filename']} | {nlp_result['token_count']} tokens")

    return processed


def step4_process_jd(jd_text):
    """Step 4 — Process the job description."""
    print_divider("STEP 4: Processing Job Description")

    jd_data    = process_job_description(jd_text)
    jd_nlp     = process_job_description_nlp(clean_text(jd_text))

    jd_data["tokens"] = jd_nlp["processed_tokens"]

    print(f"[OK] Job Title       : {jd_data['title']}")
    print(f"[OK] Category        : {jd_data['category']}")
    print(f"[OK] Experience Level: {jd_data['experience_level']}")
    print(f"[OK] Required Skills : {jd_data['required_skills'][:10]}")
    print(f"[OK] Top Keywords    : {jd_data['top_keywords'][:10]}")

    return jd_data


def step5_match_and_rank(processed_resumes, jd_data):
    """Step 5 — Match resumes to JD and rank candidates."""
    print_divider("STEP 5: Matching & Ranking")

    match_results = match_all_resumes(processed_resumes, jd_data)
    output        = rank_and_label(match_results, threshold=THRESHOLD)
    ranked        = output["ranked_results"]
    stats         = output["stats"]
    df            = output["dataframe"]

    print(f"[OK] Total Candidates : {stats['total_candidates']}")
    print(f"[OK] Shortlisted      : {stats['shortlisted_count']}")
    print(f"[OK] Rejected         : {stats['rejected_count']}")
    print(f"[OK] Average Match    : {stats['avg_match_percent']}%")
    print(f"[OK] Top Candidate    : {stats['top_candidate']}")

    return ranked, stats, df


def step6_classify(processed_resumes):
    """Step 6 — Classify each resume into a job category."""
    print_divider("STEP 6: Classifying Resumes")

    pipeline, le = load_classifier()
    results      = classify_batch(processed_resumes, pipeline, le)
    categories   = {}

    for r in results:
        categories[r["filename"]] = r["category"]
        print(f"[OK] {r['filename']:30s} → {r['category']} ({r['method']})")

    return categories


def step7_recommend(ranked_results, jd_data, categories):
    """Step 7 — Generate recommendations for each candidate."""
    print_divider("STEP 7: Generating Recommendations")

    all_recs = {}
    for result in ranked_results:
        fname    = result["filename"]
        category = categories.get(fname, "General")
        recs     = generate_recommendations(
            resume_skills = result.get("matched_skills", []),
            jd_skills     = jd_data.get("required_skills", []),
            match_percent = result["match_percent"],
            category      = category
        )
        all_recs[fname] = recs
        gaps = recs["gap_analysis"]["missing_count"]
        print(f"[OK] {fname:30s} → {gaps} skill gap(s) | {len(recs['improvement_areas'])} suggestions")

    return all_recs


def step8_display_results(ranked_results, stats, df, categories, all_recs):
    """Step 8 — Display final results in terminal."""
    print_divider("FINAL RESULTS")

    print(f"\n{'Rank':<5} {'Candidate':<30} {'Match %':<10} {'Status':<15} {'Category'}")
    print("─" * 80)

    for r in ranked_results:
        cat = categories.get(r["filename"], "General")
        print(f"{r['rank']:<5} {r['filename']:<30} {r['match_percent']:<10} {r['status']:<15} {cat}")

    print_divider("SHORTLISTED")
    shortlisted = get_shortlisted(ranked_results)
    if shortlisted:
        for r in shortlisted:
            print(f"  ✅ {r['filename']} — {r['match_percent']}%")
            recs = all_recs.get(r["filename"], {})
            if recs.get("improvement_areas"):
                print(f"     💡 {recs['improvement_areas'][0]}")
    else:
        print("  No candidates met the shortlist threshold.")

    print_divider("REJECTED")
    rejected = get_rejected(ranked_results)
    if rejected:
        for r in rejected:
            print(f"  ❌ {r['filename']} — {r['match_percent']}%")
    else:
        print("  All candidates were shortlisted.")


# ─── Main Runner ──────────────────────────────────────────────────────────────

def run_pipeline(jd_text=None):
    """
    Run the full resume screening pipeline.

    Args:
        jd_text : job description text (if None, loads from data/job_descriptions/)
    """
    print("\n" + "═" * 60)
    print("   AI RESUME SCREENING & JOB MATCHING SYSTEM")
    print("   TEYZIX CORE Internship Project")
    print("═" * 60)

    # Load JD if not provided
    if jd_text is None:
        jd_files = [f for f in os.listdir(JD_FOLDER)
                    if f.endswith(".txt")] if os.path.exists(JD_FOLDER) else []

        if not jd_files:
            print(f"[ERROR] No JD .txt files found in {JD_FOLDER}")
            print("[INFO]  Add a job description .txt file to data/job_descriptions/")
            return None

        jd_path = os.path.join(JD_FOLDER, jd_files[0])
        jd_text = load_jd_from_file(jd_path)
        print(f"[INFO] Loaded JD: {jd_files[0]}")

    # Run all steps
    raw_resumes       = step1_parse_resumes()
    if not raw_resumes:
        return None

    cleaned_resumes   = step2_clean_resumes(raw_resumes)
    processed_resumes = step3_nlp_resumes(cleaned_resumes)
    jd_data           = step4_process_jd(jd_text)
    ranked, stats, df = step5_match_and_rank(processed_resumes, jd_data)
    categories        = step6_classify(processed_resumes)
    all_recs          = step7_recommend(ranked, jd_data, categories)

    step8_display_results(ranked, stats, df, categories, all_recs)

    # Save CSV output
    save_results(df)

    print("\n" + "═" * 60)
    print("   PIPELINE COMPLETE")
    print("═" * 60 + "\n")

    return {
        "ranked_results": ranked,
        "stats"         : stats,
        "dataframe"     : df,
        "categories"    : categories,
        "recommendations": all_recs,
        "jd_data"       : jd_data
    }


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Optional: pass JD text directly as argument
    if len(sys.argv) > 1:
        jd_file = sys.argv[1]
        if os.path.exists(jd_file):
            with open(jd_file, "r", encoding="utf-8") as f:
                jd_text = f.read()
            run_pipeline(jd_text=jd_text)
        else:
            print(f"[ERROR] File not found: {jd_file}")
    else:
        run_pipeline()