def chunk_pages(pages, size=180, overlap=40, min_words=30):
    """Split each page into overlapping windows of `size` words.

    Chunks never cross a page boundary, so every chunk has one exact page number to cite.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    step = size - overlap
    chunks = []
    for p in pages:
        words = p["text"].split(" ")
        start = 0
        while start < len(words):
            piece = words[start:start + size]
            if len(piece) >= min_words:
                chunks.append({
                    "id": len(chunks),
                    "source": p["source"],
                    "page": p["page"],
                    "text": " ".join(piece),
                })
            if start + size >= len(words):
                break
            start += step
    return chunks
