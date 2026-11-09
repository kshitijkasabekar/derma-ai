"""Load knowledge-base documents and chunk them."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

from skinai.constants import CLASS_NAMES, SHORT_CLASS_NAMES
from skinai.data import REPO_ROOT

KB_DIR = REPO_ROOT / "knowledge_base" / "documents"

CLASS_KEY_BY_NAME = {v: k for k, v in {
    "acne_rosacea": CLASS_NAMES[0],
    "malignant": CLASS_NAMES[1],
    "eczema": CLASS_NAMES[2],
    "nail": CLASS_NAMES[3],
}.items()}

# SHORT_CLASS_NAMES values are the keys we use in JSON files
for full, short in SHORT_CLASS_NAMES.items():
    CLASS_KEY_BY_NAME[full] = short


@dataclass
class Chunk:
    chunk_id: str
    class_key: str
    class_name: str
    doc_id: str
    title: str
    organization: str
    url: str
    retrieved_date: str
    text: str

    def citation(self) -> str:
        return f"{self.organization} — {self.title} ({self.url})"

    def to_dict(self) -> dict:
        return asdict(self)


def class_key_for_label(label: str) -> str:
    if label in CLASS_KEY_BY_NAME:
        return CLASS_KEY_BY_NAME[label]
    # allow short names directly
    if label in SHORT_CLASS_NAMES.values():
        return label
    raise KeyError(f"Unknown class label for advice KB: {label}")


def iter_chunks(kb_dir: Path | None = None) -> Iterator[Chunk]:
    root = Path(kb_dir) if kb_dir else KB_DIR
    for path in sorted(root.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        class_key = payload["class_key"]
        class_name = payload["class_name"]
        for doc in payload["documents"]:
            for i, excerpt in enumerate(doc["excerpts"]):
                text = excerpt.strip()
                if not text:
                    continue
                yield Chunk(
                    chunk_id=f"{doc['doc_id']}#{i}",
                    class_key=class_key,
                    class_name=class_name,
                    doc_id=doc["doc_id"],
                    title=doc["title"],
                    organization=doc["organization"],
                    url=doc["url"],
                    retrieved_date=doc["retrieved_date"],
                    text=text,
                )


def load_chunks(kb_dir: Path | None = None) -> list[Chunk]:
    return list(iter_chunks(kb_dir))
