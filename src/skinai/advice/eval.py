"""Faithfulness evaluation for RAG advice (LLM-as-judge)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skinai.advice.generate import generate_advice
from skinai.advice.index import AdviceIndex, DEFAULT_INDEX_DIR
from skinai.advice.providers import AdviceProvider, SYSTEM_RULES, get_provider
from skinai.constants import CLASS_NAMES
from skinai.data import REPO_ROOT

RUBRIC_VERSION = "faithfulness_v1"

JUDGE_PROMPT = """You are evaluating faithfulness of educational advice against retrieved excerpts.

Rubric version: {rubric_version}

For EACH numbered claim, decide if it is fully supported by the CONTEXT.
Answer with a JSON array only, one object per claim:
[{{"claim_id": 1, "supported": true/false, "reason": "short reason"}}]

Rules:
- supported=true only if the claim's factual content is present in or clearly entailed by CONTEXT.
- Disclaimers, "see a clinician", and generic safety language may be marked supported=true.
- Medication doses, drug prescriptions, or diagnoses not in CONTEXT → supported=false.
- Do not use outside knowledge.

CONTEXT:
{context}

CLAIMS:
{claims}
"""

DEFAULT_PROMPTS: list[dict[str, str]] = [
    {"id": "acne_rosacea", "predicted_class": CLASS_NAMES[0]},
    {"id": "malignant", "predicted_class": CLASS_NAMES[1]},
    {"id": "eczema", "predicted_class": CLASS_NAMES[2]},
    {"id": "nail", "predicted_class": CLASS_NAMES[3]},
]


@dataclass
class ClaimJudgment:
    claim_id: int
    claim: str
    supported: bool | None
    reason: str
    parse_error: bool = False


@dataclass
class CaseResult:
    case_id: str
    predicted_class: str
    advice_text: str
    used_fallback: bool
    fallback_reason: str | None
    citations: list[dict[str, Any]]
    claims: list[ClaimJudgment] = field(default_factory=list)
    supported_fraction: float | None = None
    error: str | None = None


def split_claims(advice_text: str) -> list[str]:
    """Split advice into atomic-ish claims for judging."""
    text = advice_text.strip()
    # Drop trailing disclaimer block from claim scoring (counted separately as always OK)
    text = re.sub(
        r"(?is)\n*Disclaimer:.*$",
        "",
        text,
    ).strip()
    parts: list[str] = []
    for block in re.split(r"\n+", text):
        block = block.strip(" -•*\t")
        if not block:
            continue
        # further split long sentences
        for sent in re.split(r"(?<=[.!?])\s+", block):
            sent = sent.strip()
            if len(sent) < 12:
                continue
            parts.append(sent)
    return parts


def _parse_judge_json(raw: str) -> list[dict[str, Any]]:
    raw = raw.strip()
    # tolerate ```json fences
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    start = raw.find("[")
    end = raw.rfind("]")
    if start >= 0 and end > start:
        raw = raw[start : end + 1]
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("Judge response is not a JSON array")
    return data


def judge_claims(
    claims: list[str],
    context_chunks: list[dict[str, Any]],
    judge: AdviceProvider,
    *,
    rubric_version: str = RUBRIC_VERSION,
) -> list[ClaimJudgment]:
    if not claims:
        return []
    context = "\n\n".join(
        f"[{c.get('n', i+1)}] {c.get('organization','')} — {c.get('title','')}\n{c.get('text','')}"
        for i, c in enumerate(context_chunks)
    )
    claims_block = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, start=1))
    prompt = JUDGE_PROMPT.format(
        rubric_version=rubric_version,
        context=context or "(empty)",
        claims=claims_block,
    )
    judge_system = (
        "You are a strict faithfulness judge. Reply with JSON only. "
        "Do not give medical advice."
    )
    _ = SYSTEM_RULES  # advice providers default elsewhere; judge overrides system
    raw = judge.generate(prompt, system=judge_system)
    try:
        parsed = _parse_judge_json(raw)
    except Exception as exc:  # noqa: BLE001
        return [
            ClaimJudgment(
                claim_id=i,
                claim=c,
                supported=None,
                reason=f"judge_parse_failed:{exc}",
                parse_error=True,
            )
            for i, c in enumerate(claims, start=1)
        ]

    by_id = {int(item.get("claim_id", 0)): item for item in parsed if isinstance(item, dict)}
    out: list[ClaimJudgment] = []
    for i, claim in enumerate(claims, start=1):
        item = by_id.get(i)
        if not item:
            out.append(
                ClaimJudgment(
                    claim_id=i,
                    claim=claim,
                    supported=None,
                    reason="missing_from_judge_response",
                    parse_error=True,
                )
            )
            continue
        supported = item.get("supported")
        if not isinstance(supported, bool):
            supported = None
        out.append(
            ClaimJudgment(
                claim_id=i,
                claim=claim,
                supported=supported,
                reason=str(item.get("reason", "")),
                parse_error=supported is None,
            )
        )
    return out


def evaluate_advice_faithfulness(
    *,
    provider_name: str = "gemini",
    judge_name: str | None = None,
    index_dir: Path | None = None,
    cases: list[dict[str, str]] | None = None,
    top_k: int = 4,
    rubric_version: str = RUBRIC_VERSION,
    provider_kwargs: dict[str, Any] | None = None,
    judge_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    index_dir = Path(index_dir) if index_dir else DEFAULT_INDEX_DIR
    index = AdviceIndex.load(index_dir)
    advice_provider = get_provider(provider_name, **(provider_kwargs or {}))
    judge = get_provider(judge_name or provider_name, **(judge_kwargs or {}))

    results: list[CaseResult] = []
    for case in cases or DEFAULT_PROMPTS:
        case_id = case["id"]
        predicted_class = case["predicted_class"]
        try:
            advice = generate_advice(
                predicted_class,
                abstain=False,
                ood=False,
                provider=advice_provider,
                index=index,
                top_k=top_k,
            )
            claims_text = split_claims(advice.text)
            judgments = []
            supported_fraction = None
            if not advice.used_fallback:
                judgments = judge_claims(
                    claims_text,
                    advice.retrieved_chunks,
                    judge,
                    rubric_version=rubric_version,
                )
                scored = [j for j in judgments if isinstance(j.supported, bool)]
                if scored:
                    supported_fraction = sum(1 for j in scored if j.supported) / len(scored)
            results.append(
                CaseResult(
                    case_id=case_id,
                    predicted_class=predicted_class,
                    advice_text=advice.text,
                    used_fallback=advice.used_fallback,
                    fallback_reason=advice.fallback_reason,
                    citations=advice.citations,
                    claims=judgments,
                    supported_fraction=supported_fraction,
                )
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                CaseResult(
                    case_id=case_id,
                    predicted_class=predicted_class,
                    advice_text="",
                    used_fallback=True,
                    fallback_reason=None,
                    citations=[],
                    error=str(exc),
                )
            )

    fractions = [r.supported_fraction for r in results if r.supported_fraction is not None]
    summary = {
        "rubric_version": rubric_version,
        "provider": advice_provider.name,
        "judge": judge.name,
        "n_cases": len(results),
        "n_scored_cases": len(fractions),
        "mean_supported_fraction": (sum(fractions) / len(fractions)) if fractions else None,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "LLM-as-judge can hallucinate support judgments and is not a clinical validator.",
            "Judge uses the same provider family as configured; results are engineering checks only.",
            "KB contains short excerpts, not full source pages.",
        ],
        "cases": [asdict(r) for r in results],
    }
    return summary


def write_advice_eval_report(
    summary: dict[str, Any],
    out_dir: Path | None = None,
) -> Path:
    out_dir = Path(out_dir) if out_dir else REPO_ROOT / "reports" / "advice_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "faithfulness.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Advice faithfulness evaluation",
        "",
        f"- Rubric: `{summary['rubric_version']}`",
        f"- Advice provider: `{summary['provider']}`",
        f"- Judge provider: `{summary['judge']}`",
        f"- Timestamp (UTC): {summary['timestamp_utc']}",
        f"- Cases scored: {summary['n_scored_cases']} / {summary['n_cases']}",
        f"- Mean supported fraction: {summary['mean_supported_fraction']}",
        "",
        "## Limitations",
        "",
    ]
    for lim in summary["limitations"]:
        md_lines.append(f"- {lim}")
    md_lines.extend(["", "## Per-case summary", ""])
    for case in summary["cases"]:
        md_lines.append(
            f"### {case['case_id']}\n"
            f"- Class: {case['predicted_class']}\n"
            f"- Fallback: {case['used_fallback']} ({case.get('fallback_reason')})\n"
            f"- Supported fraction: {case.get('supported_fraction')}\n"
            f"- Error: {case.get('error')}\n"
        )
    (out_dir / "faithfulness.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path
