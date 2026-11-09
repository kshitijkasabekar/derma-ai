"""Build and query a local FAISS index over KB chunks (TF-IDF vectors)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from skinai.advice.kb import Chunk, class_key_for_label, load_chunks
from skinai.data import REPO_ROOT

DEFAULT_INDEX_DIR = REPO_ROOT / "artifacts" / "advice_index"


class AdviceIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        vectorizer: TfidfVectorizer,
        matrix,  # scipy sparse or ndarray
        faiss_index: Any | None = None,
    ) -> None:
        self.chunks = chunks
        self.vectorizer = vectorizer
        self.matrix = matrix
        self.faiss_index = faiss_index

    def save(self, out_dir: Path | None = None) -> Path:
        out_dir = Path(out_dir) if out_dir else DEFAULT_INDEX_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2),
            encoding="utf-8",
        )
        with (out_dir / "vectorizer.pkl").open("wb") as f:
            pickle.dump(self.vectorizer, f)
        # store dense float32 for FAISS reload simplicity
        dense = self.matrix.toarray().astype(np.float32) if hasattr(self.matrix, "toarray") else np.asarray(self.matrix, dtype=np.float32)
        np.save(out_dir / "tfidf.npy", dense)
        if self.faiss_index is not None:
            import faiss

            faiss.write_index(self.faiss_index, str(out_dir / "index.faiss"))
        meta = {
            "n_chunks": len(self.chunks),
            "dim": int(dense.shape[1]),
            "backend": "faiss+tfidf" if self.faiss_index is not None else "tfidf",
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, index_dir: Path | None = None) -> "AdviceIndex":
        index_dir = Path(index_dir) if index_dir else DEFAULT_INDEX_DIR
        chunks = [Chunk(**c) for c in json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))]
        with (index_dir / "vectorizer.pkl").open("rb") as f:
            vectorizer = pickle.load(f)
        dense = np.load(index_dir / "tfidf.npy")
        faiss_index = None
        faiss_path = index_dir / "index.faiss"
        if faiss_path.is_file():
            import faiss

            faiss_index = faiss.read_index(str(faiss_path))
        return cls(chunks=chunks, vectorizer=vectorizer, matrix=dense, faiss_index=faiss_index)

    def retrieve(
        self,
        predicted_class: str,
        *,
        top_k: int = 4,
        query_template: str | None = None,
        min_score: float = 0.01,
    ) -> list[tuple[Chunk, float]]:
        class_key = class_key_for_label(predicted_class)
        template = query_template or (
            "Patient-facing self-care and when to see a clinician for {label}. "
            "General information only, not a diagnosis."
        )
        query = template.format(label=predicted_class, class_key=class_key)
        q = self.vectorizer.transform([query]).toarray().astype(np.float32)
        # Restrict to same class chunks
        class_indices = [i for i, c in enumerate(self.chunks) if c.class_key == class_key]
        if not class_indices:
            return []

        if self.faiss_index is not None:
            # Search all then filter — small KB so OK
            scores, idxs = self.faiss_index.search(q, min(top_k * 5, len(self.chunks)))
            pairs: list[tuple[Chunk, float]] = []
            for score, idx in zip(scores[0], idxs[0]):
                if idx < 0:
                    continue
                if idx not in class_indices:
                    continue
                if float(score) < min_score:
                    continue
                pairs.append((self.chunks[int(idx)], float(score)))
                if len(pairs) >= top_k:
                    break
            if pairs:
                return pairs

        # Fallback / primary: cosine on class subset
        subset = np.asarray(self.matrix)[class_indices]
        qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
        sn = subset / (np.linalg.norm(subset, axis=1, keepdims=True) + 1e-12)
        sims = (sn @ qn.T).ravel()
        order = np.argsort(-sims)[:top_k]
        out = []
        for j in order:
            score = float(sims[j])
            if score < min_score:
                continue
            out.append((self.chunks[class_indices[int(j)]], score))
        return out


def build_index(kb_dir: Path | None = None, out_dir: Path | None = None) -> AdviceIndex:
    chunks = load_chunks(kb_dir)
    if not chunks:
        raise RuntimeError("No knowledge-base chunks found")
    texts = [c.text for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", max_features=4096, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    dense = matrix.toarray().astype(np.float32)
    # L2-normalize for inner-product = cosine in FAISS
    norms = np.linalg.norm(dense, axis=1, keepdims=True) + 1e-12
    dense_n = dense / norms
    faiss_index = None
    try:
        import faiss

        index = faiss.IndexFlatIP(dense_n.shape[1])
        index.add(dense_n)
        faiss_index = index
    except Exception as exc:  # noqa: BLE001
        print(f"FAISS unavailable ({exc}); using numpy cosine fallback only")
    adv = AdviceIndex(chunks=chunks, vectorizer=vectorizer, matrix=dense_n, faiss_index=faiss_index)
    adv.save(out_dir)
    return adv
