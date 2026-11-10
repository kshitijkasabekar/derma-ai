from __future__ import annotations

import pytest

from skinai.advice.generate import (
    ABSTAIN_OR_OOD_MESSAGE,
    LLM_FAIL_FALLBACK,
    SAFE_FALLBACK,
    generate_advice,
)
from skinai.advice.providers import AdviceProvider
from skinai.constants import CLASS_NAMES


class _FailProvider(AdviceProvider):
    name = "fail"

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        raise RuntimeError("boom")


class _OkProvider(AdviceProvider):
    name = "ok"

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return (
            "Wash gently twice daily [1]. See a clinician if it worsens [2].\n\n"
            "Disclaimer: This is educational information only and not a medical diagnosis "
            "or treatment plan. See a qualified clinician for personal advice."
        )


def test_advice_fallback_on_abstain_or_ood():
    r = generate_advice(CLASS_NAMES[0], abstain=True, ood=False, provider="static")
    assert r.used_fallback is True
    assert r.text == ABSTAIN_OR_OOD_MESSAGE

    r2 = generate_advice(CLASS_NAMES[0], abstain=False, ood=True, provider="static")
    assert r2.used_fallback is True
    assert r2.text == ABSTAIN_OR_OOD_MESSAGE


def test_advice_fallback_when_llm_fails(monkeypatch):
    # Build / load a real index if present; otherwise skip retrieval-dependent path
    from skinai.advice.index import DEFAULT_INDEX_DIR, AdviceIndex, build_index
    from skinai.advice.kb import KB_DIR

    if not (DEFAULT_INDEX_DIR / "chunks.json").is_file():
        if not any(KB_DIR.glob("*.json")):
            pytest.skip("knowledge base missing")
        build_index()

    index = AdviceIndex.load(DEFAULT_INDEX_DIR)
    result = generate_advice(
        CLASS_NAMES[0],
        abstain=False,
        ood=False,
        provider=_FailProvider(),
        index=index,
    )
    assert result.used_fallback is True
    assert result.text == LLM_FAIL_FALLBACK
    assert result.citations  # retrieval still happened


def test_advice_fallback_when_index_missing(tmp_path):
    result = generate_advice(
        CLASS_NAMES[0],
        provider=_OkProvider(),
        index_dir=tmp_path / "missing_index",
    )
    assert result.used_fallback is True
    assert result.text == SAFE_FALLBACK
