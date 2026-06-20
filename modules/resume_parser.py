import os
import re
import pdfplumber
from docx import Document

# ─── OCR Support (fallback for scanned/image-based PDFs) ─────────────────────
try:
    import pytesseract
    from pdf2image import convert_from_path
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("[WARNING] pytesseract / pdf2image not installed. OCR fallback disabled.")
    print("          Run: pip install pytesseract pdf2image pillow")

# ─── CONFIGURE THESE PATHS FOR YOUR SYSTEM (Windows) ──────────────────────────
# Update these two paths after installing Tesseract OCR and Poppler.
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_PATH   = r"C:\Users\it\Downloads\Release-26.02.0-0\poppler-26.02.0\Library\bin"

if OCR_AVAILABLE and os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


def extract_text_from_pdf_ocr(file_path):
    """
    Extract text from a scanned/image-based PDF using OCR.
    Converts each page to an image, then runs Tesseract OCR on it.
    Used as a fallback when normal text extraction returns nothing.
    """
    if not OCR_AVAILABLE:
        print("[ERROR] OCR not available. Install pytesseract, pdf2image, and Poppler.")
        return ""

    text = ""
    try:
        print(f"[INFO] Running OCR on: {os.path.basename(file_path)} (this may take a moment)")

        if os.path.exists(POPPLER_PATH):
            pages = convert_from_path(file_path, dpi=300, poppler_path=POPPLER_PATH)
        else:
            pages = convert_from_path(file_path, dpi=300)

        for i, page_image in enumerate(pages, 1):
            page_text = pytesseract.image_to_string(page_image)
            if page_text:
                text += page_text + "\n"
            print(f"[INFO]   OCR page {i}/{len(pages)} done")

    except Exception as e:
        print(f"[ERROR] OCR failed for '{file_path}': {e}")
        print("        Make sure Tesseract OCR and Poppler are installed correctly.")

    return text


def extract_text_from_pdf(file_path):
    """Extract raw text from a PDF file using pdfplumber."""
    text = ""
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"[ERROR] Could not read PDF '{file_path}': {e}")

    # ─── Fallback to OCR if no text was found ─────────────────────────────
    if not text.strip() and OCR_AVAILABLE:
        print(f"[INFO] No text layer found in '{os.path.basename(file_path)}'. Trying OCR...")
        text = extract_text_from_pdf_ocr(file_path)

    return text


def extract_text_from_docx(file_path):
    """Extract raw text from a DOCX file using python-docx."""
    text = ""
    try:
        doc = Document(file_path)
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text += paragraph.text + "\n"

        # Also extract text from tables inside DOCX
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        text += cell.text + "\n"
    except Exception as e:
        print(f"[ERROR] Could not read DOCX '{file_path}': {e}")
    return text


def extract_text(file_path):
    """
    Main function — detects file type and extracts text.
    Supports PDF and DOCX formats.
    Returns extracted raw text as a string.
    """
    if not os.path.exists(file_path):
        print(f"[ERROR] File not found: {file_path}")
        return ""

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":
        text = extract_text_from_pdf(file_path)
    elif extension == ".docx":
        text = extract_text_from_docx(file_path)
    else:
        print(f"[ERROR] Unsupported file format: {extension}. Only PDF and DOCX are supported.")
        return ""

    if not text.strip():
        print(f"[WARNING] No text extracted from: {file_path}")

    return text


def parse_resume_folder(folder_path):
    """
    Parse all PDF and DOCX resumes in a folder.
    Returns a list of dicts: [{'filename': ..., 'text': ...}, ...]
    """
    results = []

    if not os.path.exists(folder_path):
        print(f"[ERROR] Folder not found: {folder_path}")
        return results

    supported_extensions = (".pdf", ".docx")
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(supported_extensions)]

    if not files:
        print(f"[WARNING] No PDF or DOCX files found in: {folder_path}")
        return results

    print(f"[INFO] Found {len(files)} resume(s) in '{folder_path}'")

    for filename in files:
        file_path = os.path.join(folder_path, filename)
        print(f"[INFO] Parsing: {filename}")
        text = extract_text(file_path)

        results.append({
            "filename": filename,
            "filepath": file_path,
            "text": text,
            "num_chars": len(text),
            "num_lines": len(text.splitlines())
        })

    return results


def get_file_info(file_path):
    """Return basic metadata about a parsed resume file."""
    text = extract_text(file_path)
    return {
        "filename": os.path.basename(file_path),
        "filepath": file_path,
        "extension": os.path.splitext(file_path)[1].lower(),
        "text": text,
        "num_chars": len(text),
        "num_lines": len(text.splitlines()),
        "num_words": len(text.split())
    }


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # Test with a single file if path provided
    if len(sys.argv) > 1:
        test_path = sys.argv[1]
        info = get_file_info(test_path)
        print("\n── Resume Parser Output ──")
        print(f"File     : {info['filename']}")
        print(f"Format   : {info['extension']}")
        print(f"Words    : {info['num_words']}")
        print(f"Chars    : {info['num_chars']}")
        print(f"Lines    : {info['num_lines']}")
        print(f"\n── Extracted Text (first 500 chars) ──\n")
        print(info['text'][:500])
    else:
        # Test with the data/resumes folder
        folder = os.path.join("data", "resumes")
        resumes = parse_resume_folder(folder)
        print(f"\n── Parsed {len(resumes)} resume(s) ──")
        for r in resumes:
            print(f"  {r['filename']} | {r['num_words']} words | {r['num_chars']} chars")