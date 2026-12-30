import csv
from pathlib import Path

from rag.index import VectorIndex

BASE = Path(__file__).resolve().parent
index = VectorIndex.load(BASE / "data" / "index")

with open(BASE / "questions.csv", newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

found = {1: 0, 3: 0, 5: 0}
for row in rows:
    hits = index.search(row["question"], k=5)
    pages = [(Path(h["source"]).name, int(h["page"])) for h in hits]
    target = (row["source"].strip(), int(row["page"]))
    for k in found:
        found[k] += target in pages[:k]
    if target not in pages:
        print("MISSED:", row["question"])

for k, n in found.items():
    print(f"Hit rate @{k}: {n}/{len(rows)} = {n / len(rows):.0%}")