import pdfplumber
from pathlib import Path
from typing import List, Dict, Any


def extract_text(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extract text from PDF or text file, preserving page numbers.
    For text files, page 1 is the entire file.

    Returns a list of dicts: [{"page_number": 1, "text": "..."}, ...]
    """
    path = Path(pdf_path)
    if path.suffix.lower() == ".pdf":
        return _extract_pdf(pdf_path)
    elif path.suffix.lower() in (".txt", ".md", ".csv", ".json"):
        return _extract_text_file(pdf_path)
    else:
        # Default to PDF parser
        return _extract_pdf(pdf_path)


def _extract_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                pages.append({"page_number": i, "text": text.strip()})
    return pages


def _extract_text_file(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if text:
        return [{"page_number": 1, "text": text}]
    return []


def count_pages(file_path: str) -> int:
    """Count pages. For PDFs, the actual page count. For text files, 1."""
    path = Path(file_path)
    if path.suffix.lower() == ".pdf":
        with pdfplumber.open(file_path) as pdf:
            return len(pdf.pages)
    return 1


def get_full_text(pages: List[Dict[str, Any]]) -> str:
    """Reassemble full text from extracted pages."""
    return "\n\n".join(p["text"] for p in pages)
