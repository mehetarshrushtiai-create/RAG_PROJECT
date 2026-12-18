import statistics
import sys
from pathlib import Path

from rag.chunk import chunk_pages
from rag.index import VectorIndex
from rag.load import load_folder

BASE = Path(__file__).resolve().parent
DOCS = BASE / "data" / "docs"
INDEX = BASE / "data" / "index"


def main():
    pdfs = list(DOCS.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDF files found in {DOCS}. Put your documents there and run again.")

    pages, problems = load_folder(DOCS)
    for p in problems:
        print("WARNING:", p)
    if not pages:
        sys.exit("None of the PDFs contained readable text.")

    chunks = chunk_pages(pages)
    lengths = [len(c["text"].split()) for c in chunks]
    print(f"{len(pdfs)} PDFs, {len(pages)} pages with text, {len(chunks)} chunks")
    print(f"Words per chunk: average {statistics.mean(lengths):.0f}, "
          f"min {min(lengths)}, max {max(lengths)}")

    index = VectorIndex.build(chunks)
    index.save(INDEX)
    print(f"Saved index to {INDEX}")


if __name__ == "__main__":
    main()