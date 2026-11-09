"""LLM providers behind a small AdviceProvider interface."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any


SYSTEM_RULES = """You are a patient-education assistant for an educational skin-image project.
You do NOT diagnose. You only summarize retrieved reference excerpts.

Hard rules:
- Use ONLY the retrieved excerpts. Do not add medical facts that are not supported by them.
- Do NOT prescribe medication doses, drug names as treatment plans, or claim a diagnosis.
- Do NOT override or second-guess the classifier label; treat it as a category label for retrieval only.
- Include inline citations like [1], [2] matching the numbered sources.
- End with this exact disclaimer line:
  "Disclaimer: This is educational information only and not a medical diagnosis or treatment plan. See a qualified clinician for personal advice."
- If the excerpts are insufficient, say so briefly and recommend seeing a clinician.
"""


class AdviceProvider(ABC):
    name: str

    @abstractmethod
    def generate(self, prompt: str, *, system: str | None = None) -> str:
        raise NotImplementedError


class GeminiAdviceProvider(AdviceProvider):
    name = "gemini"

    def __init__(self, model: str = "gemini-flash-lite-latest", api_key: str | None = None) -> None:
        import google.generativeai as genai

        key = api_key or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GOOGLE_API_KEY is not set")
        genai.configure(api_key=key)
        self._model = genai.GenerativeModel(model)

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        sys_text = SYSTEM_RULES if system is None else system
        response = self._model.generate_content(f"{sys_text}\n\n{prompt}" if sys_text else prompt)
        text = None
        try:
            text = getattr(response, "text", None)
        except Exception:
            # Multi-part / safety-filtered responses break the .text accessor
            parts: list[str] = []
            for cand in getattr(response, "candidates", None) or []:
                content = getattr(cand, "content", None)
                for part in getattr(content, "parts", None) or []:
                    value = getattr(part, "text", None)
                    if value:
                        parts.append(value)
            text = "\n".join(parts) if parts else None
        if not text:
            raise RuntimeError("Gemini returned empty response")
        return text.strip()


class OpenAIAdviceProvider(AdviceProvider):
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None) -> None:
        from openai import OpenAI

        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._client = OpenAI(api_key=key)
        self._model = model

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        sys_text = SYSTEM_RULES if system is None else system
        messages = []
        if sys_text:
            messages.append({"role": "system", "content": sys_text})
        messages.append({"role": "user", "content": prompt})
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=0.2,
        )
        text = response.choices[0].message.content
        if not text:
            raise RuntimeError("OpenAI returned empty response")
        return text.strip()


class StaticFallbackProvider(AdviceProvider):
    """Used only for tests / offline demos; not for real advice generation."""

    name = "static"

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return (
            "I could not generate model advice in this offline mode. "
            "Please see a clinician for personal guidance.\n\n"
            "Disclaimer: This is educational information only and not a medical diagnosis "
            "or treatment plan. See a qualified clinician for personal advice."
        )


def get_provider(name: str = "gemini", **kwargs: Any) -> AdviceProvider:
    key = (name or "gemini").lower()
    if key in {"gemini", "google"}:
        return GeminiAdviceProvider(**kwargs)
    if key in {"openai", "gpt"}:
        return OpenAIAdviceProvider(**kwargs)
    if key == "static":
        return StaticFallbackProvider()
    raise ValueError(f"Unknown advice provider: {name}")
