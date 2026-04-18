import os
import re
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def clean_text(text):
    text = re.sub(r'\r\n|\r', '\n', text)
    text = re.sub(r'[^\x09\x0A\x20-\x7E]', ' ', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def load_text_file(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        return f.read()


def load_pdf(path):
    try:
        import PyPDF2
        parts = []
        with open(path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                parts.append(page.extract_text() or '')
        return '\n'.join(parts)
    except Exception as e:
        logger.warning(f"PDF read failed for {path}: {e}")
        return ''


def load_docx(path):
    try:
        from docx import Document
        doc = Document(path)
        return '\n'.join(p.text for p in doc.paragraphs)
    except Exception as e:
        logger.warning(f"DOCX read failed for {path}: {e}")
        return ''


def load_document(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == '.pdf':
        raw = load_pdf(path)
    elif ext in ('.docx', '.doc'):
        raw = load_docx(path)
    else:
        raw = load_text_file(path)
    return clean_text(raw)
