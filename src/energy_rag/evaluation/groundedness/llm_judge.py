"""Groundedness evaluation — the first check in the evaluation layer.

Groundedness asks: does every claim in the answer actually follow from the
retrieved context? It is reference-free — it needs only the context (C) and the
answer (A), not a known-correct answer — so it runs live on every query.

This module is the LLM-as-judge route (Phase 2). A separate NLI route is added
in Phase 4, and the two are compared. Both satisfy the same `GroundednessChecker`
interface so the rest of the system treats them interchangeably.

The judge works in the style of the FActScore / RARR papers: the answer is
broken into atomic claims, and each claim is judged supported / not supported
against the context, with a short reason. The score is the fraction of claims
that are supported.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_JUDGE_MODEL = "openai/gpt-4o-mini"

JUDGE_SYSTEM_PROMPT = (
    "You are a strict fact-checker. You are given a CONTEXT and an ANSWER. "
    "Break the ANSWER into its individual factual claims. For each claim, decide "
    "whether it is fully supported by the CONTEXT alone. A claim is supported only "
    "if the context contains the information; do not use outside knowledge. "
    "Return ONLY valid JSON in this exact shape, with no markdown and no extra text:\n"
    '{"claims": [{"claim": "<text>", "supported": true/false, '
    '"reason": "<short reason>"}]}'
)


@dataclass
class ClaimVerdict:
    """The judgement for one claim extracted from an answer."""

    claim: str
    supported: bool
    reason: str


@dataclass
class GroundednessResult:
    """The result of a groundedness check on one answer.

    Attributes:
        score: Fraction of claims supported by the context, 0.0-1.0.
            1.0 means fully grounded; 0.0 means nothing was supported.
        claims: Per-claim verdicts, for interpretability.
        model: Which judge model was used.
        prompt_tokens: Input tokens (cost).
        completion_tokens: Output tokens (cost).
    """

    score: float
    claims: list[ClaimVerdict]
    model: str
    prompt_tokens: int
    completion_tokens: int


def _parse_judge_json(raw: str) -> list[ClaimVerdict]:
    """Parse the judge's JSON reply into claim verdicts.

    Tolerates the model wrapping JSON in markdown fences. Raises ValueError if
    the text cannot be parsed into the expected shape.
    """
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        # strip a ```json ... ``` fence if present
        cleaned = cleaned.split("```")[1] if "```" in cleaned[3:] else cleaned[3:]
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
        raw_claims = data["claims"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"Could not parse judge output as expected JSON: {exc}") from exc

    verdicts: list[ClaimVerdict] = []
    for item in raw_claims:
        verdicts.append(
            ClaimVerdict(
                claim=str(item["claim"]),
                supported=bool(item["supported"]),
                reason=str(item.get("reason", "")),
            )
        )
    return verdicts


def score_from_claims(claims: list[ClaimVerdict]) -> float:
    """Groundedness score = supported claims / total claims.

    An answer with no claims scores 1.0 by convention: there is nothing
    unsupported in it (e.g. a clean refusal).
    """
    if not claims:
        return 1.0
    supported = sum(1 for c in claims if c.supported)
    return supported / len(claims)


class GroundednessChecker(Protocol):
    """Interface every groundedness route (LLM-judge, NLI, ...) must satisfy."""

    def check(self, answer: str, context: str) -> GroundednessResult:
        """Score how well the answer is grounded in the context."""
        ...


class LLMJudgeGroundedness:
    """Groundedness via an LLM acting as a claim-by-claim fact-checker.

    Args:
        model: Judge model in OpenRouter "provider/model" form.
        api_key: OpenRouter API key. If None, read from OPENROUTER_API_KEY.

    Raises:
        ValueError: If no API key is provided or found in the environment.
    """

    def __init__(self, model: str = DEFAULT_JUDGE_MODEL, api_key: str | None = None) -> None:
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError(
                "No OpenRouter API key. Set OPENROUTER_API_KEY in your .env or pass api_key=..."
            )
        self.model = model
        self._client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=key)

    def check(self, answer: str, context: str) -> GroundednessResult:
        """Judge each claim in the answer against the context.

        If the answer is empty, returns a perfect score with no claims.
        """
        if not answer.strip():
            return GroundednessResult(
                score=1.0,
                claims=[],
                model=self.model,
                prompt_tokens=0,
                completion_tokens=0,
            )

        user_message = f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )

        raw = response.choices[0].message.content or ""
        claims = _parse_judge_json(raw)
        usage = response.usage

        return GroundednessResult(
            score=score_from_claims(claims),
            claims=claims,
            model=self.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )
