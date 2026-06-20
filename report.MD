# AI-Based Resume Screening & Job Matching System

This is a project I built during my internship at **TEYZIX CORE**. The idea was simple but the kind of thing every recruiter actually deals with — you post a job, you get a pile of resumes, and now someone has to go through each one and figure out who's actually a good fit. That part is slow, repetitive, and honestly pretty inconsistent depending on who's reviewing.

So I built a system that does the first pass automatically. You upload a bunch of resumes, paste in a job description, and it parses everything, figures out how well each candidate matches, classifies them by field, and even tells you what skills they're missing and how to close that gap.

It's not meant to replace human judgment in hiring — it's meant to save the hours people waste just getting to the shortlist.

---

## What it actually does

- Reads resumes straight from PDF or DOCX files (including scanned/image-based PDFs using OCR)
- Cleans up all the messy text — removes emails, phone numbers, headers, page numbers, all the noise
- Pulls out required skills and keywords from whatever job description you give it
- Scores every resume against that job description using a mix of TF-IDF similarity, skill overlap, and keyword matching
- Ranks everyone and tells you who's shortlisted vs rejected based on a threshold you control
- Classifies each resume into a category — IT, Finance, Marketing, Engineering, HR, Sales, Data Science
- For every candidate, it tells you exactly which skills they're missing, links to learn them, and gives a few honest suggestions on how to improve their chances
- Shows you analytics — most in-demand skills, how candidates are distributed across categories, score breakdowns, all of that
- All of it runs inside a Streamlit web app, so you don't need to touch any code to use it

---

## Why I built it this way

I went with a fairly classic NLP + ML stack here instead of jumping straight to something like BERT or a big language model. Partly because of the timeline (this was a 3-day build), but also because TF-IDF and cosine similarity are still genuinely solid for this kind of matching task, and they're explainable — you can actually see *why* a resume scored the way it did, which matters a lot in a hiring context.

The classifier has two modes. If there's a labeled dataset available, it trains a proper Logistic Regression model on it. If not, it falls back to a rule-based keyword classifier so the system never just breaks — it always gives you something useful.

One thing worth mentioning: a lot of real-world resumes, especially scanned ones, don't have a selectable text layer at all. I ran into this myself while testing — uploaded a batch of resumes and the whole pipeline returned 0% matches across the board. Turned out they were all image-based PDFs. So I added OCR (Tesseract + Poppler) as an automatic fallback — if normal text extraction comes back empty, it quietly runs OCR instead. You don't have to do anything differently; it just handles it.

---

## How the pipeline works, step by step

1. **Parsing** — pulls raw text out of PDF/DOCX files, falls back to OCR if needed
2. **Cleaning** — strips out emails, phone numbers, URLs, page numbers, and typical resume boilerplate like "references available upon request"
3. **NLP processing** — tokenizes, removes stopwords, lemmatizes, and pulls out named entities and noun phrases using spaCy and NLTK
4. **Job description processing** — extracts required skills, top keywords, experience level, and education requirements from the JD
5. **Feature engineering** — computes TF-IDF cosine similarity, skill match score, and keyword overlap
6. **Matching & ranking** — combines all three scores into one weighted match percentage and ranks every candidate
7. **Classification** — figures out what field each resume belongs to
8. **Recommendations** — generates a skill gap analysis with learning resources and improvement tips for each candidate

The final score is a weighted combination:

```
Match Score = (TF-IDF similarity × weight) + (Skill match × weight) + (Keyword overlap × weight)
```

You can actually adjust these weights live from the sidebar in the app. I'll be honest — I originally had TF-IDF weighted the heaviest (50%), but in testing with real OCR'd resumes (which tend to be long and noisy), that ended up dragging scores down unfairly even for strong candidates. Skill matching turned out to be the more reliable signal, so I rebalanced it to lean more on skills (around 55%) with TF-IDF and keyword overlap playing a supporting role. Worth tuning based on your own data.

---

## Project structure

```
AI-Based_Resume_Screening_And_Job_Matching_System/
│
├── app.py                  → the Streamlit web app
├── main.py                 → CLI version, runs the full pipeline from terminal
├── analytics.py            → all the charts and analytics functions
├── requirements.txt
├── report.md                → full project writeup
│
├── modules/
│   ├── resume_parser.py     → PDF/DOCX extraction + OCR fallback
│   ├── text_cleaner.py      → text preprocessing
│   ├── jd_processor.py      → job description analysis
│   ├── nlp_pipeline.py      → tokenizing, lemmatizing, NER
│   ├── feature_engineer.py  → TF-IDF, skill scoring, keyword overlap
│   ├── matcher.py           → similarity matching logic
│   ├── ranker.py            → ranking and shortlist/reject labeling
│   ├── classifier.py        → category classification
│   └── recommender.py       → skill gaps and recommendations
│
├── data/
│   ├── resumes/              → put your resume files here
│   └── job_descriptions/     → job description .txt files
│
├── models/                  → trained classifier gets saved here
└── outputs/                 → CSV results get saved here
```

---

## Getting it running

You'll need Python 3.8 or newer.

```bash
# clone or download the project, then cd into it

python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

If you're going to be screening scanned/image-based resumes (which, honestly, is common), you'll also need OCR support:

```bash
pip install pytesseract pdf2image pillow
```

Plus two system-level installs:
- **Tesseract OCR** — https://github.com/UB-Mannheim/tesseract/wiki
- **Poppler** — https://github.com/oschwartz10612/poppler-windows/releases

After installing both, update the paths at the top of `modules/resume_parser.py` to point to wherever they ended up on your machine:

```python
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_PATH   = r"C:\path\to\poppler\Library\bin"
```

Then just run it:

```bash
streamlit run app.py
```

Or if you'd rather run it from the command line without the UI:

```bash
python main.py
```

---

## Using the app

It's pretty straightforward once it's open:

1. **Upload & Run tab** — drop in your resumes (PDF or DOCX), paste or upload the job description, hit run
2. **Match Results** — see everyone ranked by score, with shortlist/reject status
3. **Candidate Details** — pick any candidate and see a full breakdown of their score, matched skills, missing skills
4. **Analytics** — charts showing skill demand, category spread, score distribution
5. **Recommendations** — skill gaps per candidate with learning resource links and honest feedback

The sidebar lets you adjust the shortlist threshold and the scoring weights, so you can tune it depending on how strict or lenient you want the screening to be.

---

## A few honest limitations

- TF-IDF and cosine similarity don't understand semantic meaning — they're matching on word patterns, not actual comprehension. Two resumes can mean similar things but score very differently if they phrase things differently. Upgrading to Sentence-BERT embeddings would help here.
- The skill list is hand-built, not pulled from a live, constantly-updated source. It covers a lot of ground but isn't exhaustive — niche or very new technologies might get missed.
- OCR accuracy depends entirely on how clean the scanned PDF is. A blurry scan or unusual resume layout can produce messy extracted text.
- The classifier's accuracy depends on having a decent labeled dataset to train on. Without one, it falls back to keyword rules, which work but aren't as precise as a properly trained model.

None of these are deal-breakers, just things worth knowing if you're relying on this for real decisions. It's a strong first-pass filter, not a replacement for an actual human reviewing the shortlisted candidates.

---

## What I'd add if I had more time

- Swap TF-IDF for Sentence-BERT for better semantic matching
- Pull in a live job listings API instead of manually pasting JDs
- A basic HR chatbot for answering quick questions about candidates
- Some kind of bias detection — flagging if the screening seems to be systematically favoring or disadvantaging certain patterns
- PDF export for individual candidate reports

---

## Final note

This was a 3-day build as part of my internship, so it's intentionally scoped to be practical rather than exhaustive. Every module is separated cleanly so any piece of it — the parser, the matcher, the classifier — can be swapped out or improved independently without breaking the rest of the system.

If you're going through this project or reviewing it, happy to walk through any part of the logic — most of the interesting decisions (like the weight rebalancing, or the OCR fallback) came out of actually testing it against real resumes and seeing where it broke.