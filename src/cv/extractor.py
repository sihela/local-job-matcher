"""CV text extraction supporting PDF (pdfplumber), TXT, and Markdown files."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger("jobmatcher.cv.extractor")

MIN_CV_TEXT_LENGTH = 200


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract text from PDF pages using pdfplumber."""
    import pdfplumber

    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages_text.append(text)
    return "\n\n".join(pages_text).strip()


def extract_cv_text(file_path: str | Path) -> str:
    """
    Extract text from a CV file (.pdf, .txt, .md).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If file type is unsupported or text is < 200 chars ("scanned PDF, no text found").
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CV file not found: {path}")

    suffix = path.suffix.lower()
    logger.info("Extracting CV text from %s (format: %s)", path, suffix)

    if suffix == ".pdf":
        text = extract_text_from_pdf(path)
    elif suffix in (".txt", ".md", ".text"):
        text = path.read_text(encoding="utf-8").strip()
    else:
        raise ValueError(
            f"Unsupported CV file extension '{suffix}'. Supported formats: .pdf, .txt, .md"
        )

    if len(text) < MIN_CV_TEXT_LENGTH:
        raise ValueError(
            f"Scanned PDF, no text found in '{path.name}' (extracted {len(text)} characters). "
            "Please provide a text-based PDF or text/markdown document."
        )

    logger.info("Successfully extracted %d characters from CV %s", len(text), path.name)
    return text
