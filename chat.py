import os
import sys
import time

from google import genai
from google.genai import errors

from ask import INDEX, MODEL, build_prompt
from rag.index import VectorIndex

REWRITE = """Rewrite the last question so it can be understood without the conversation.
If it already can, return it unchanged. Return only the question.

Conversation:
{history}

Last question: {question}"""


def main():
    if not (INDEX / "embeddings.npy").exists():
        sys.exit("No index found. Run: python ingest.py")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("Set the GEMINI_API_KEY environment variable first.")

    index = VectorIndex.load(INDEX)
    client = genai.Client(api_key=key)

    def generate(prompt):
        for attempt in range(4):
            try:
                response = client.models.generate_content(model=MODEL, contents=prompt)
                return (response.text or "").strip()
            except errors.ServerError:
                if attempt == 3:
                    raise
                print("Gemini is busy, retrying...")
                time.sleep(2 ** (attempt + 1))

    history = []
    print("Ask a question, or type exit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        try:
            query = question
            if history:
                past = "\n".join(f"Q: {q}\nA: {a}" for q, a in history[-3:])
                query = generate(REWRITE.format(history=past, question=question)) or question

            hits = index.search(query, k=5)
            answer = generate(build_prompt(query, hits))
        except errors.APIError as e:
            print(f"Gemini error {e.code}. Please ask again in a minute.")
            continue

        history.append((query, answer))

        print(f"\nBot: {answer}")
        for n, h in enumerate(hits, start=1):
            print(f"  [{n}] {h['source']}, page {h['page']}")


if __name__ == "__main__":
    main()