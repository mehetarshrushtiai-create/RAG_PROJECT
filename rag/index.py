import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class VectorIndex:
    def __init__(self, chunks, embeddings, model_name=MODEL_NAME):
        self.chunks = chunks
        self.embeddings = embeddings
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @classmethod
    def build(cls, chunks, model_name=MODEL_NAME, batch_size=32):
        model = SentenceTransformer(model_name)
        vectors = model.encode(
            [c["text"] for c in chunks],
            batch_size=batch_size,
            normalize_embeddings=True,   # unit length, so a dot product equals cosine similarity
            show_progress_bar=True,
        )
        index = cls(chunks, np.asarray(vectors, dtype="float32"), model_name)
        index._model = model
        return index

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "embeddings.npy", self.embeddings)
        (folder / "chunks.json").write_text(json.dumps(self.chunks), encoding="utf-8")
        (folder / "meta.json").write_text(
            json.dumps({"model": self.model_name}), encoding="utf-8"
        )

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        embeddings = np.load(folder / "embeddings.npy")
        chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        return cls(chunks, embeddings, meta["model"])

    def search(self, query, k=5):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.embeddings @ q
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]