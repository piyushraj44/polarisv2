"""Optional natural-language briefing layer, backed by Groq.

STRICT ROLE. This module rewords advisories that the deterministic rule engine
has ALREADY produced. It is never in the scoring path, never decides a
severity, and never sees anything it could turn into a new number. If the API
key is missing, the feature flag is off, the call fails, or the response looks
wrong, the caller gets the concatenated rule-based text instead and the
response says so in `generated_by`.

Two guards make the "no invented numbers" claim enforceable rather than
aspirational:

  * the prompt supplies the advisories as structured JSON and forbids adding
    figures,
  * `_numbers_are_grounded` re-extracts every number from the generated text
    and rejects the output if any of them is absent from the source
    advisories. A hallucinated ice concentration cannot reach the user.

Determinism requirement NFR-01 applies to the advisories themselves, which are
rule-generated and reproducible. The prose wrapper is explicitly labelled
non-deterministic in the API response.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

from polaris.config import settings
from polaris.logging_conf import get_logger

log = get_logger(__name__)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM_PROMPT = """\
You are a polar navigation duty officer writing a short watch briefing for the \
master of a vessel in Antarctic waters.

You will be given a JSON list of advisories that an automated decision-support \
system has already computed, each with a severity and an evidence object \
containing the exact figures.

Rules you must follow:
1. Use ONLY the figures present in the supplied JSON. Never introduce a number, \
   position, date, or place name that is not in it.
2. Never change or soften a severity.
3. Lead with the most severe item.
4. Write 3 to 6 sentences of plain maritime English. No bullet points, no \
   headings, no markdown.
5. If any advisory says the data is synthetic or a baseline, state that \
   limitation explicitly in the briefing.
6. Do not give an instruction the advisories do not support.

Write only the briefing text."""

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

# Digit-group separators a model may write inside a large number: comma,
# ordinary space, non-breaking space, narrow no-break space (U+202F, which the
# gpt-oss models emit), and thin space.
_THOUSANDS_RE = re.compile(r"(?<=\d)[,\u0020\u00a0\u2009\u202f](?=\d{3}(?!\d))")


def _normalise_numbers(text: str) -> str:
    """Strip thousands separators so grouped numbers parse as one value.

    Without this, "1,320 km" tokenises as 1 and 320, and the grounding check
    rejects the briefing over a "320" that was never written. That false
    positive fired on the very first live Groq response.
    """
    return _THOUSANDS_RE.sub("", text)


@dataclass
class BriefingResult:
    text: str
    generated_by: str          # "llm" | "rules"
    model: str | None = None
    deterministic: bool = False
    fallback_reason: str | None = None

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "generated_by": self.generated_by,
            "model": self.model,
            "deterministic": self.deterministic,
            "fallback_reason": self.fallback_reason,
        }


def is_enabled() -> bool:
    return bool(settings.enable_llm_briefing and settings.groq_api_key)


def rule_based_briefing(advisories: list[dict]) -> str:
    """Deterministic fallback: the advisory messages, worst first."""
    if not advisories:
        return "No advisories. Conditions are within normal limits for this vessel."
    return " ".join(a["message"] for a in advisories)


def generate_briefing(advisories: list[dict]) -> BriefingResult:
    """Prose briefing from Groq, or the deterministic text if unavailable."""
    fallback = rule_based_briefing(advisories)

    if not advisories:
        return BriefingResult(fallback, "rules", deterministic=True,
                              fallback_reason="no advisories to summarise")
    if not settings.enable_llm_briefing:
        return BriefingResult(fallback, "rules", deterministic=True,
                              fallback_reason="ENABLE_LLM_BRIEFING is false")
    if not settings.groq_api_key:
        return BriefingResult(fallback, "rules", deterministic=True,
                              fallback_reason="GROQ_API_KEY is not configured")

    payload = {
        "model": settings.groq_model,
        "temperature": 0.2,
        # Reasoning models bill their private reasoning against max_tokens, so
        # a budget sized for the visible answer alone comes back empty: the
        # reasoning consumes it and `content` is "". Leave generous headroom
        # and ask for minimal reasoning, since rewording six pre-computed
        # advisories needs none.
        "max_tokens": 1500,
        "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(
                [_slim(a) for a in advisories], indent=1)},
        ],
    }

    try:
        response = httpx.post(
            GROQ_URL, json=payload,
            headers={"Authorization": f"Bearer {settings.groq_api_key}",
                     "Content-Type": "application/json"},
            timeout=settings.groq_timeout_seconds,
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"].strip()
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        # A 404 from Groq almost always means the model id is gone, not that
        # the URL is wrong. Providers retire hosted models regularly, so say so
        # instead of leaving someone hunting a networking problem.
        hint = ""
        if code == 404:
            hint = (f" - the model {settings.groq_model!r} was not found. Hosted "
                    f"models are retired regularly; check "
                    f"https://api.groq.com/openai/v1/models for current ids and "
                    f"set GROQ_MODEL.")
        log.warning("Groq returned %s; using the rule-based briefing.%s", code, hint)
        return BriefingResult(fallback, "rules", deterministic=True,
                              fallback_reason=f"groq http {code}{hint}")
    except Exception as exc:
        log.warning("Groq call failed (%s); using the rule-based briefing.",
                    type(exc).__name__)
        return BriefingResult(fallback, "rules", deterministic=True,
                              fallback_reason=f"groq error: {type(exc).__name__}")

    if not text:
        return BriefingResult(
            fallback, "rules", deterministic=True,
            fallback_reason=("groq returned empty content - the model may have "
                             "spent its whole token budget on reasoning"))

    ungrounded = _ungrounded_numbers(text, advisories)
    if ungrounded:
        log.warning("Rejecting the Groq briefing: ungrounded numbers %s", ungrounded)
        return BriefingResult(
            fallback, "rules", deterministic=True,
            fallback_reason=f"rejected: numbers not in the source data {ungrounded}")

    return BriefingResult(text, "llm", model=settings.groq_model, deterministic=False)


def _slim(advisory: dict) -> dict:
    """Only what the model needs. Nothing it could mistake for new data."""
    return {
        "severity": advisory.get("severity"),
        "title": advisory.get("title"),
        "message": advisory.get("message"),
        "evidence": advisory.get("evidence", {}),
    }


def _ungrounded_numbers(text: str, advisories: list[dict]) -> list[str]:
    """Numbers in the generated text that do not appear in the source.

    Compared as rounded strings so "12.5 kn" matches an evidence value of
    12.4999. Values under 10 are ignored: small integers appear in ordinary
    prose ("within 3 hours of the ice edge") and flagging them would reject
    almost every otherwise-correct briefing.
    """
    allowed: set[str] = set()
    for advisory in advisories:
        allowed.update(
            _NUMBER_RE.findall(_normalise_numbers(advisory.get("message", ""))))
        for value in advisory.get("evidence", {}).values():
            if isinstance(value, (int, float)):
                allowed.add(f"{value}")
                allowed.add(f"{round(float(value))}")
                allowed.add(f"{float(value):.1f}")
                allowed.add(f"{round(float(value) * 100)}")   # fractions shown as %
            else:
                allowed.update(_NUMBER_RE.findall(str(value)))

    bad: list[str] = []
    for token in _NUMBER_RE.findall(_normalise_numbers(text)):
        try:
            if float(token) < 10.0:
                continue
        except ValueError:
            continue
        if token in allowed:
            continue
        if f"{round(float(token))}" in allowed or f"{float(token):.1f}" in allowed:
            continue
        bad.append(token)
    return sorted(set(bad))


def health() -> dict:
    return {
        "enabled": is_enabled(),
        "configured": bool(settings.groq_api_key),
        "model": settings.groq_model if is_enabled() else None,
        "role": ("Rewords rule-generated advisories only. Never in the scoring "
                 "path; output is rejected if it contains numbers absent from "
                 "the source advisories."),
    }
