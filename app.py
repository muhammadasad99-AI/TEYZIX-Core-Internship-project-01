import os
import sys
import tempfile
import pandas as pd
import streamlit as st

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.resume_parser    import extract_text
from modules.text_cleaner     import clean_text
from modules.jd_processor     import process_job_description
from modules.nlp_pipeline     import process_resume, process_job_description_nlp
from modules.feature_engineer import build_tfidf_vectorizer
from modules.matcher          import match_all_resumes, get_match_summary, get_score_label
from modules.ranker           import rank_and_label, get_shortlisted, get_rejected
from modules.classifier       import load_classifier, classify_batch
from modules.recommender      import generate_recommendations
from analytics                import (
    chart_match_scores, chart_skill_demand, chart_category_distribution,
    chart_status_distribution, chart_score_histogram, chart_skill_gap_comparison,
    chart_radar_scores, generate_analytics_summary
)


# ─── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title = "AI Resume Screener | TEYZIX CORE",
    page_icon  = "🤖",
    layout     = "wide",
    initial_sidebar_state="expanded"
)


# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* ───────────────────────────────────────────────────────────
       PROFESSIONAL LIGHT THEME
       Base: clean off-white background, deep slate text, indigo accent
    ─────────────────────────────────────────────────────────── */

    /* Main background */
    .stApp { background-color: #F8FAFC; color: #1E293B; }

    html, body, [class*="css"] { color: #1E293B; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    [data-testid="stSidebar"] * { color: #1E293B; }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #0F172A;
        font-weight: 700;
    }

    /* Headings */
    h1, h2, h3, h4, h5, h6 { color: #0F172A !important; }

    /* Body / markdown text */
    p, span, label, div { color: #1E293B; }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }
    [data-testid="stMetricValue"] { color: #4338CA; font-size: 2rem !important; font-weight: 700; }
    [data-testid="stMetricLabel"] { color: #64748B; font-weight: 600; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #FFFFFF;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #64748B;
        padding: 10px 20px;
        font-weight: 600;
        border-radius: 8px;
    }
    .stTabs [aria-selected="true"] {
        color: #4338CA !important;
        background-color: #EEF2FF;
        border-bottom: 2px solid #4338CA;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #4338CA, #6366F1);
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        width: 100%;
        box-shadow: 0 2px 6px rgba(67, 56, 202, 0.25);
    }
    .stButton > button:hover { opacity: 0.92; transform: translateY(-1px); }
    .stButton > button p { color: #FFFFFF !important; }

    /* Download button */
    .stDownloadButton > button {
        background-color: #FFFFFF;
        color: #4338CA !important;
        border: 1.5px solid #4338CA;
        border-radius: 8px;
        font-weight: 600;
    }

    /* Status badges */
    .badge-shortlisted {
        background: #DCFCE7; color: #15803D;
        padding: 4px 12px; border-radius: 20px;
        font-size: 13px; font-weight: 700;
        border: 1px solid #BBF7D0;
    }
    .badge-rejected {
        background: #FEE2E2; color: #B91C1C;
        padding: 4px 12px; border-radius: 20px;
        font-size: 13px; font-weight: 700;
        border: 1px solid #FECACA;
    }
    .badge-category {
        background: #DBEAFE; color: #1D4ED8;
        padding: 4px 12px; border-radius: 20px;
        font-size: 12px; font-weight: 600;
        border: 1px solid #BFDBFE;
    }

    /* Cards */
    .info-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px;
        margin: 8px 0;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }
    .info-card h4, .info-card div, .info-card span { color: #1E293B; }

    /* Skill chips */
    .skill-chip-green {
        display: inline-block;
        background: #DCFCE7; color: #15803D;
        padding: 3px 10px; border-radius: 12px;
        font-size: 12px; margin: 2px; font-weight: 600;
        border: 1px solid #BBF7D0;
    }
    .skill-chip-red {
        display: inline-block;
        background: #FEE2E2; color: #B91C1C;
        padding: 3px 10px; border-radius: 12px;
        font-size: 12px; margin: 2px; font-weight: 600;
        border: 1px solid #FECACA;
    }

    /* Divider */
    hr { border-color: #E2E8F0; }

    /* DataFrame */
    [data-testid="stDataFrame"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
    }

    /* Text area and inputs */
    .stTextArea textarea {
        background-color: #FFFFFF;
        color: #1E293B;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
    }
    .stTextArea textarea::placeholder { color: #94A3B8; }

    .stSelectbox > div > div {
        background-color: #FFFFFF;
        color: #1E293B;
        border: 1px solid #CBD5E1;
    }

    /* Sliders */
    .stSlider label { color: #1E293B !important; font-weight: 600; }

    /* Radio buttons */
    .stRadio label { color: #1E293B !important; }

    /* File uploader */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC;
        border: 2px dashed #CBD5E1;
        border-radius: 10px;
    }
    [data-testid="stFileUploaderDropzone"] * { color: #475569 !important; }

    /* Expander */
    .streamlit-expanderHeader, [data-testid="stExpander"] summary {
        background-color: #FFFFFF;
        color: #1E293B !important;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        font-weight: 600;
    }
    [data-testid="stExpander"] {
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        background-color: #FFFFFF;
    }

    /* Alerts (info, success, warning, error) */
    [data-testid="stAlert"] { border-radius: 8px; }

    /* Links */
    a { color: #4338CA; font-weight: 600; }
    a:hover { color: #312E81; }
</style>
""", unsafe_allow_html=True)


# ─── Session State ────────────────────────────────────────────────────────────

def init_session():
    defaults = {
        "pipeline_run"   : False,
        "ranked_results" : [],
        "categories"     : {},
        "all_recs"       : {},
        "jd_data"        : {},
        "stats"          : {},
        "df"             : pd.DataFrame(),
        "processed"      : []
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=60)
    st.markdown("## 🤖 AI Resume Screener")
    st.markdown("**TEYZIX CORE** | Internship Project")
    st.divider()

    st.markdown("### ⚙️ Settings")
    threshold = st.slider(
        "Shortlist Threshold (%)",
        min_value = 10,
        max_value = 90,
        value     = 30,
        step      = 5,
        help      = "Candidates above this score are shortlisted"
    )

    model_type = st.selectbox(
        "Matching Model",
        ["TF-IDF + Cosine Similarity", "Keyword Overlap Only"],
        help="Algorithm used for resume-JD matching"
    )

    st.divider()
    st.markdown("### 📊 Score Weights")
    w_tfidf   = st.slider("TF-IDF Weight",   0, 100, 25, step=5)
    w_skill   = st.slider("Skill Weight",    0, 100, 55, step=5)
    w_keyword = st.slider("Keyword Weight",  0, 100, 20, step=5)

    total_w = w_tfidf + w_skill + w_keyword
    if total_w != 100:
        st.warning(f"Weights sum to {total_w}% (should be 100%)")

    st.divider()
    st.markdown("### ℹ️ About")
    st.markdown("""
    An NLP-powered HR tool that:
    - Parses PDF/DOCX resumes
    - Matches candidates to JDs
    - Ranks and classifies candidates
    - Provides skill gap analysis
    """)


# ─── Header ───────────────────────────────────────────────────────────────────

st.markdown("""
<div style='text-align:center; padding: 20px 0 10px 0;'>
    <h1 style='color:#4338CA; font-size:2.5rem; margin:0; font-weight:800;'>
        🤖 AI Resume Screening System
    </h1>
    <p style='color:#64748B; font-size:1.1rem; margin-top:8px;'>
        Intelligent candidate matching powered by NLP & Machine Learning
    </p>
</div>
<hr>
""", unsafe_allow_html=True)


# ─── Tabs ─────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📤 Upload & Run",
    "🏆 Match Results",
    "👤 Candidate Details",
    "📊 Analytics",
    "💡 Recommendations"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — UPLOAD & RUN
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    st.markdown("### 📤 Upload Resumes & Job Description")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("#### 📄 Upload Resumes")
        uploaded_files = st.file_uploader(
            "Upload PDF or DOCX resume files",
            type            = ["pdf", "docx"],
            accept_multiple_files = True,
            help            = "You can upload multiple resumes at once"
        )

        if uploaded_files:
            st.success(f"✅ {len(uploaded_files)} resume(s) uploaded")
            for f in uploaded_files:
                st.markdown(f"- 📄 `{f.name}` ({round(f.size/1024, 1)} KB)")

    with col2:
        st.markdown("#### 💼 Job Description")
        jd_input_method = st.radio(
            "Input method",
            ["Paste text", "Upload .txt file"],
            horizontal=True
        )

        jd_text = ""
        if jd_input_method == "Paste text":
            jd_text = st.text_area(
                "Paste job description here",
                height      = 250,
                placeholder = "We are looking for a Senior Python Developer..."
            )
        else:
            jd_file = st.file_uploader("Upload JD (.txt)", type=["txt"])
            if jd_file:
                jd_text = jd_file.read().decode("utf-8")
                st.success("✅ JD file loaded")
                st.text_area("Preview", jd_text[:500] + "...", height=150, disabled=True)

    st.divider()

    # Run button
    run_col, _ = st.columns([1, 2])
    with run_col:
        run_button = st.button("🚀 Run AI Screening", use_container_width=True)

    if run_button:
        if not uploaded_files:
            st.error("❌ Please upload at least one resume.")
        elif not jd_text.strip():
            st.error("❌ Please provide a job description.")
        else:
            with st.spinner("🔄 Running AI pipeline..."):

                progress = st.progress(0, text="Parsing resumes...")

                # Step 1 — Parse resumes
                raw_resumes = []
                for f in uploaded_files:
                    suffix = ".pdf" if f.name.endswith(".pdf") else ".docx"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(f.read())
                        tmp_path = tmp.name
                    text = extract_text(tmp_path)
                    os.unlink(tmp_path)
                    raw_resumes.append({"filename": f.name, "text": text})

                progress.progress(20, text="Cleaning text...")

                # Step 2 — Clean
                cleaned = []
                for r in raw_resumes:
                    cleaned.append({**r, "text": clean_text(r["text"])})

                progress.progress(35, text="Running NLP pipeline...")

                # Step 3 — NLP
                processed = []
                for r in cleaned:
                    nlp_out = process_resume(r["text"])
                    processed.append({
                        **r,
                        "tokens": nlp_out["processed_tokens"],
                        "skills": nlp_out["processed_tokens"]
                    })

                progress.progress(50, text="Processing job description...")

                # Step 4 — JD
                jd_data    = process_job_description(jd_text)
                jd_nlp     = process_job_description_nlp(clean_text(jd_text))
                jd_data["tokens"] = jd_nlp["processed_tokens"]

                progress.progress(65, text="Matching candidates...")

                # Step 5 — Match & Rank
                weights = {
                    "tfidf"  : w_tfidf   / 100,
                    "skill"  : w_skill   / 100,
                    "keyword": w_keyword / 100
                }
                match_results = match_all_resumes(processed, jd_data, weights=weights)
                output        = rank_and_label(match_results, threshold=threshold)
                ranked        = output["ranked_results"]
                stats         = output["stats"]
                df            = output["dataframe"]

                progress.progress(80, text="Classifying resumes...")

                # Step 6 — Classify
                pipeline, le = load_classifier()
                clf_results  = classify_batch(processed, pipeline, le)
                categories   = {r["filename"]: r["category"] for r in clf_results}

                progress.progress(90, text="Generating recommendations...")

                # Step 7 — Recommend
                all_recs = {}
                for result in ranked:
                    fname = result["filename"]
                    recs  = generate_recommendations(
                        resume_skills = result.get("matched_skills", []),
                        jd_skills     = jd_data.get("required_skills", []),
                        match_percent = result["match_percent"],
                        category      = categories.get(fname, "General")
                    )
                    all_recs[fname] = recs

                progress.progress(100, text="Done!")

                # Save to session state
                st.session_state.pipeline_run    = True
                st.session_state.ranked_results  = ranked
                st.session_state.categories      = categories
                st.session_state.all_recs        = all_recs
                st.session_state.jd_data         = jd_data
                st.session_state.stats           = stats
                st.session_state.df              = df
                st.session_state.processed       = processed

            st.success("✅ AI Screening complete! Navigate to the tabs above to view results.")

            # Quick stats
            st.divider()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Candidates", stats.get("total_candidates", 0))
            c2.metric("Shortlisted",      stats.get("shortlisted_count", 0))
            c3.metric("Rejected",         stats.get("rejected_count", 0))
            c4.metric("Avg Match Score",  f"{stats.get('avg_match_percent', 0)}%")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MATCH RESULTS
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    if not st.session_state.pipeline_run:
        st.info("👆 Upload resumes and run the AI screening in the **Upload & Run** tab first.")
    else:
        ranked     = st.session_state.ranked_results
        categories = st.session_state.categories
        stats      = st.session_state.stats

        st.markdown("### 🏆 Ranked Candidate Results")

        # KPI row
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total",       stats.get("total_candidates", 0))
        c2.metric("Shortlisted", stats.get("shortlisted_count", 0), delta="✅")
        c3.metric("Rejected",    stats.get("rejected_count", 0),    delta="❌")
        c4.metric("Avg Score",   f"{stats.get('avg_match_percent', 0)}%")
        c5.metric("Top Score",   f"{stats.get('highest_score', 0)}%")

        st.divider()

        # Candidate cards
        for r in ranked:
            cat    = categories.get(r["filename"], "General")
            status = r.get("status", "N/A")
            score  = r["match_percent"]

            badge_status = (
                f'<span class="badge-shortlisted">✅ Shortlisted</span>'
                if status == "Shortlisted"
                else f'<span class="badge-rejected">❌ Rejected</span>'
            )
            badge_cat = f'<span class="badge-category">🏷️ {cat}</span>'

            # Score color
            score_color = "#15803D" if score >= 75 else "#B45309" if score >= 50 else "#B91C1C"

            with st.container():
                st.markdown(f"""
                <div class="info-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <span style="color:#64748B; font-size:13px; font-weight:600;">Rank #{r['rank']}</span>
                            <h4 style="margin:4px 0; color:#0F172A;">📄 {r['filename']}</h4>
                            <div>{badge_status} &nbsp; {badge_cat}</div>
                        </div>
                        <div style="text-align:right;">
                            <div style="font-size:2.2rem; font-weight:700; color:{score_color};">
                                {score}%
                            </div>
                            <div style="color:#64748B; font-size:13px; font-weight:600;">{get_score_label(score)}</div>
                        </div>
                    </div>
                    <div style="margin-top:12px;">
                        <div style="background:#E2E8F0; border-radius:6px; height:8px;">
                            <div style="background:{score_color}; width:{min(score,100)}%;
                                height:8px; border-radius:6px;"></div>
                        </div>
                    </div>
                    <div style="margin-top:10px; display:flex; gap:20px; font-size:13px; color:#475569; font-weight:500;">
                        <span>🎯 TF-IDF: {r['tfidf_score']}</span>
                        <span>🛠️ Skills: {r['skill_score']}</span>
                        <span>🔑 Keywords: {r['keyword_score']}</span>
                        <span>✅ Matched: {len(r.get('matched_skills',[]))} skills</span>
                        <span>❌ Missing: {len(r.get('missing_skills',[]))} skills</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.divider()

        # Match score bar chart
        st.markdown("#### 📊 Match Score Comparison")
        fig = chart_match_scores(ranked)
        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # Export
        st.markdown("#### 💾 Export Results")
        csv = st.session_state.df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label     = "⬇️ Download Results CSV",
            data      = csv,
            file_name = "ranked_candidates.csv",
            mime      = "text/csv"
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — CANDIDATE DETAILS
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    if not st.session_state.pipeline_run:
        st.info("👆 Run the AI screening first.")
    else:
        ranked     = st.session_state.ranked_results
        categories = st.session_state.categories
        all_recs   = st.session_state.all_recs

        st.markdown("### 👤 Candidate Deep Dive")

        candidate_names = [r["filename"] for r in ranked]
        selected = st.selectbox("Select a candidate", candidate_names)

        result   = next((r for r in ranked if r["filename"] == selected), None)
        recs     = all_recs.get(selected, {})
        category = categories.get(selected, "General")

        if result:
            col1, col2 = st.columns([1, 1], gap="large")

            with col1:
                score        = result["match_percent"]
                score_color  = "#15803D" if score >= 75 else "#B45309" if score >= 50 else "#B91C1C"
                status       = result.get("status", "N/A")

                st.markdown(f"""
                <div class="info-card" style="text-align:center;">
                    <div style="font-size:3.5rem; font-weight:800; color:{score_color};">
                        {score}%
                    </div>
                    <div style="color:#64748B; font-size:1.1rem; font-weight:600;">{get_score_label(score)}</div>
                    <div style="margin-top:12px;">
                        {'<span class="badge-shortlisted">✅ Shortlisted</span>'
                         if status=="Shortlisted"
                         else '<span class="badge-rejected">❌ Rejected</span>'}
                        &nbsp;
                        <span class="badge-category">🏷️ {category}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("#### 📈 Score Breakdown")
                fig = chart_radar_scores(result)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("#### ✅ Matched Skills")
                matched = result.get("matched_skills", [])
                if matched:
                    chips = " ".join([f'<span class="skill-chip-green">{s}</span>'
                                      for s in matched])
                    st.markdown(chips, unsafe_allow_html=True)
                else:
                    st.markdown("_No matching skills found_")

                st.markdown("#### ❌ Missing Skills")
                missing = result.get("missing_skills", [])
                if missing:
                    chips = " ".join([f'<span class="skill-chip-red">{s}</span>'
                                      for s in missing])
                    st.markdown(chips, unsafe_allow_html=True)
                else:
                    st.markdown("_No missing skills — perfect match!_")

                st.markdown("#### 📊 Score Details")
                score_data = {
                    "Metric"  : ["TF-IDF Similarity", "Skill Match", "Keyword Overlap", "Combined Score"],
                    "Score"   : [
                        f"{result['tfidf_score']}",
                        f"{result['skill_score']}",
                        f"{result['keyword_score']}",
                        f"{result['combined_score']}"
                    ],
                    "Percent" : [
                        f"{round(result['tfidf_score']*100,1)}%",
                        f"{round(result['skill_score']*100,1)}%",
                        f"{round(result['keyword_score']*100,1)}%",
                        f"{score}%"
                    ]
                }
                st.dataframe(pd.DataFrame(score_data), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════

with tab4:
    if not st.session_state.pipeline_run:
        st.info("👆 Run the AI screening first.")
    else:
        ranked     = st.session_state.ranked_results
        categories = st.session_state.categories
        jd_data    = st.session_state.jd_data

        st.markdown("### 📊 Analytics Dashboard")

        # Row 1 — Status + Category
        col1, col2 = st.columns(2)
        with col1:
            fig = chart_status_distribution(ranked)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = chart_category_distribution(categories)
            st.plotly_chart(fig, use_container_width=True)

        # Row 2 — Score Histogram + Skill Gap
        col3, col4 = st.columns(2)
        with col3:
            fig = chart_score_histogram(ranked)
            st.plotly_chart(fig, use_container_width=True)
        with col4:
            fig = chart_skill_gap_comparison(ranked, top_n=5)
            st.plotly_chart(fig, use_container_width=True)

        # Row 3 — Skill demand
        st.markdown("#### 🔥 Most In-Demand Skills")
        jd_skills = jd_data.get("required_skills", [])
        if jd_skills:
            fig = chart_skill_demand(jd_skills)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No skills extracted from JD.")

        # Summary table
        st.markdown("#### 📋 Candidate Summary Table")
        st.dataframe(
            st.session_state.df,
            use_container_width = True,
            hide_index          = True
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════════════════════

with tab5:
    if not st.session_state.pipeline_run:
        st.info("👆 Run the AI screening first.")
    else:
        ranked   = st.session_state.ranked_results
        all_recs = st.session_state.all_recs

        st.markdown("### 💡 Skill Gap & Recommendations")

        for result in ranked:
            fname = result["filename"]
            recs  = all_recs.get(fname, {})
            score = result["match_percent"]
            status= result.get("status", "N/A")

            score_color = "#15803D" if score >= 75 else "#B45309" if score >= 50 else "#B91C1C"

            with st.expander(f"📄 {fname} — {score}% Match", expanded=(score >= 50)):

                # Summary
                summary = recs.get("summary", {})
                c1, c2, c3 = st.columns(3)
                c1.metric("Match %",        f"{score}%")
                c2.metric("Skills Matched", f"{summary.get('skills_matched',0)} / {summary.get('skills_required',0)}")
                c3.metric("Gap %",          f"{summary.get('gap_percent',0)}%")

                st.divider()

                col1, col2 = st.columns(2)

                with col1:
                    # Improvement suggestions
                    st.markdown("#### 🎯 Improvement Suggestions")
                    improvements = recs.get("improvement_areas", [])
                    for i, tip in enumerate(improvements, 1):
                        st.markdown(f"""
                        <div style='background:#EEF2FF; border-left:3px solid #4338CA;
                             padding:10px 14px; border-radius:6px; margin:6px 0;
                             font-size:14px; color:#1E293B;'>
                            {i}. {tip}
                        </div>
                        """, unsafe_allow_html=True)

                    # Alternative roles
                    alternatives = recs.get("alternative_roles", [])
                    if alternatives:
                        st.markdown("#### 🔄 Better Matching Roles")
                        for role in alternatives:
                            st.markdown(f"- 💼 {role}")

                with col2:
                    # Learning resources
                    st.markdown("#### 📚 Learning Resources")
                    resources = recs.get("learning_resources", [])
                    if resources:
                        for r in resources:
                            st.markdown(f"""
                            <div style='background:#F8FAFC; border:1px solid #E2E8F0;
                                 border-radius:8px; padding:10px 14px; margin:4px 0;'>
                                <span style='color:#1E293B; font-size:13px;'>
                                    🛠️ <b>{r['skill']}</b>
                                </span><br>
                                <a href='{r['resource']}' target='_blank'
                                   style='color:#4338CA; font-size:12px;'>
                                    📖 {r['resource'][:50]}...
                                </a>
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                        st.success("✅ No skill gaps — candidate has all required skills!")

                    # Priority gaps
                    priority = recs.get("priority_gaps", {})
                    high     = priority.get("high_priority", [])
                    normal   = priority.get("normal_priority", [])

                    if high:
                        st.markdown("#### ⚠️ High Priority Gaps")
                        chips = " ".join([f'<span class="skill-chip-red">{s}</span>'
                                          for s in high])
                        st.markdown(chips, unsafe_allow_html=True)

                    if normal:
                        st.markdown("#### 📌 Other Gaps")
                        chips = " ".join([f'<span class="skill-chip-red">{s}</span>'
                                          for s in normal])
                        st.markdown(chips, unsafe_allow_html=True)