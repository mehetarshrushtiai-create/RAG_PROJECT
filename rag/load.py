from pathlib import Path

from pypdf import PdfReader


def load_pdf(path):
    """Return one record per page that contains text."""
    pages = []
    reader = PdfReader(str(path))
    for number, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append({"source": Path(path).name, "page": number, "text": text})
    return pages


def load_folder(folder):
    """Load every PDF in a folder. Returns (pages, problems)."""
    pages, problems = [], []
    for pdf in sorted(Path(folder).glob("*.pdf")):
        try:
            found = load_pdf(pdf)
        except Exception as e:
            problems.append(f"{pdf.name}: could not be read ({e})")
            continue
        if not found:
            problems.append(f"{pdf.name}: no extractable text (scanned PDF?)")
        pages.extend(found)
    return pages, problems