"""Retrieve-then-generate advice with safe fallbacks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from skinai.advice.index import DEFAULT_INDEX_DIR, AdviceIndex
from skinai.advice.providers import AdviceProvider, get_provider

SAFE_FALLBACK = (
    "I could not retrieve reliable reference text for this result, so no tailored suggestions "
    "are provided. Please see a qualified clinician for personal advice.\n\n"
    "Disclaimer: This is educational information only and not a medical diagnosis or treatment "
    "plan. See a qualified clinician for personal advice."
)

LLM_FAIL_FALLBACK = (
    "Advice generation failed, so no automated suggestions are shown. "
    "Please see a qualified clinician for personal advice.\n\n"
    "Disclaimer: This is educational information only and not a medical diagnosis or treatment "
    "plan. See a qualified clinician for personal advice."
)

ABSTAIN_OR_OOD_MESSAGE = (
    "Automated advice is disabled because the classifier result is uncertain or the image "
    "appears out of distribution. Please see a qualified clinician.\n\n"
    "Disclaimer: This is educational information only and not a medical diagnosis or treatment "
    "plan. See a qualified clinician for personal advice."
)


@dataclass
class AdviceResult:
    text: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    provider: str = ""
    used_fallback: bool = False
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_prompt(predicted_class: str, numbered_chunks: list[tuple[int, Any]]) -> str:
    context_lines = []
    for n, (chunk, score) in numbered_chunks:
        context_lines.append(
            f"[{n}] ({chunk.organization} — {chunk.title})\n"
            f"URL: {chunk.url}\n"
            f"Excerpt: {chunk.text}\n"
        )
    context = "\n".join(context_lines)
    return (
        f"Classifier category label (for retrieval only, NOT a diagnosis): {predicted_class}\n\n"
        f"Retrieved excerpts:\n{context}\n\n"
        "Write short, plain-language educational self-care points and when to seek care, "
        "using only the excerpts above. Cite sources with [n]. Do not invent details."
    )


def generate_advice(
    predicted_class: str | None,
    *,
    abstain: bool = False,
    ood: bool = False,
    provider: AdviceProvider | str | None = "gemini",
    index: AdviceIndex | None = None,
    index_dir: Path | None = None,
    top_k: int = 4,
) -> AdviceResult:
    """Generate grounded advice, or a safe fallback when retrieval/LLM is unavailable."""
    if ood or abstain or not predicted_class:
        return AdviceResult(
            text=ABSTAIN_OR_OOD_MESSAGE,
            provider=getattr(provider, "name", str(provider or "")),
            used_fallback=True,
            fallback_reason="abstain_or_ood_or_missing_class",
        )

    if index is None:
        idx_path = Path(index_dir) if index_dir else DEFAULT_INDEX_DIR
        if not (idx_path / "chunks.json").is_file():
            return AdviceResult(
                text=SAFE_FALLBACK,
                used_fallback=True,
                fallback_reason="index_missing",
            )
        index = AdviceIndex.load(idx_path)

    hits = index.retrieve(predicted_class, top_k=top_k)
    if not hits:
        return AdviceResult(
            text=SAFE_FALLBACK,
            used_fallback=True,
            fallback_reason="no_retrieval_hits",
        )

    numbered = list(enumerate(hits, start=1))
    citations = []
    retrieved = []
    for n, (chunk, score) in numbered:
        citations.append(
            {
                "n": n,
                "title": chunk.title,
                "organization": chunk.organization,
                "url": chunk.url,
                "retrieved_date": chunk.retrieved_date,
                "score": score,
            }
        )
        retrieved.append({**chunk.to_dict(), "score": score, "n": n})

    if isinstance(provider, str) or provider is None:
        provider_name = provider or "gemini"
        try:
            provider = get_provider(provider_name)
        except Exception as exc:  # noqa: BLE001
            return AdviceResult(
                text=LLM_FAIL_FALLBACK,
                citations=citations,
                retrieved_chunks=retrieved,
                provider=provider_name,
                used_fallback=True,
                fallback_reason=f"provider_init_failed:{exc}",
            )

    prompt = _build_prompt(predicted_class, numbered)
    try:
        text = provider.generate(prompt)
    except Exception as exc:  # noqa: BLE001
        return AdviceResult(
            text=LLM_FAIL_FALLBACK,
            citations=citations,
            retrieved_chunks=retrieved,
            provider=provider.name,
            used_fallback=True,
            fallback_reason=f"llm_failed:{exc}",
        )

    # Ensure disclaimer present even if model omits it
    if "Disclaimer:" not in text:
        text = (
            text.rstrip()
            + "\n\nDisclaimer: This is educational information only and not a medical "
            "diagnosis or treatment plan. See a qualified clinician for personal advice."
        )

    return AdviceResult(
        text=text,
        citations=citations,
        retrieved_chunks=retrieved,
        provider=provider.name,
        used_fallback=False,
        fallback_reason=None,
    )
