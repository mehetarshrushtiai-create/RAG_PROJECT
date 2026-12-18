import argparse
import sys
from pathlib import Path

from rag.index import VectorIndex

INDEX = Path(__file__).resolve().parent / "data" / "index"

parser = argparse.ArgumentParser()
parser.add_argument("query")
parser.add_argument("-k", type=int, default=5)
args = parser.parse_args()

if not (INDEX / "embeddings.npy").exists():
    sys.exit("No index found. Run: python ingest.py")

index = VectorIndex.load(INDEX)
for rank, hit in enumerate(index.search(args.query, k=args.k), start=1):
    print(f"\n#{rank}  score {hit['score']:.3f}  {hit['source']}, page {hit['page']}")
    print(hit["text"][:400] + ("..." if len(hit["text"]) > 400 else ""))