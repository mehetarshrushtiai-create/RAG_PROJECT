# RAG Docs QA

# RAG Docs QA

Ask questions about PDF documents and get answers with file and page citations.
Tested on five AI research papers: Transformer, BERT, GPT-3, RAG and T5.

## How it works

1. PDFs are split page by page into overlapping chunks.
2. Chunks are embedded with `all-MiniLM-L6-v2` and saved as a NumPy index.
3. The 5 most similar chunks are retrieved for each question.
4. Gemini answers using only those chunks, or says the answer was not found.

## Setup (Windows Command Prompt)

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

## Usage

1. Put your PDFs in `data\docs`.
2. Build the index: `python ingest.py`
3. Set your Gemini key: `set GEMINI_API_KEY=your-key`
4. Ask one question: `python ask.py "How many attention heads does the Transformer use?"`
5. Chat with follow-up questions: `python chat.py`
6. Search without Gemini: `python search.py "label smoothing"`
7. Measure retrieval: `python evaluate.py`

## Retrieval results

15 hand-written questions, scored on whether the expected page was retrieved.

| Chunk size (words) | Hit@1 | Hit@3 | Hit@5 |
| ------------------ | ----- | ----- | ----- |
| 180                | 13%   | 20%   | 47%   |
| 120                | 20%   | 40%   | 47%   |

## Limitations and next steps

- Retrieval misses the expected page for about half of the questions.
- Planned: a stronger embedding model, keyword (BM25) search and a web interface.
