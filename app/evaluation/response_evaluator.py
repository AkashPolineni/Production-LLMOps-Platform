"""
Response Evaluator
--------------------
After a fresh LLM response comes back, decide whether it's worth caching:
  - Cacheable?   (not an error, not empty, not opted out)
  - Confidence?  (heuristic score — extend with a real classifier/logprobs)
  - Sensitivity? (contains PII / medical / legal advice -> don't cache)
"""
import re
from dataclasses import dataclass

from app.config import settings

_PII_PATTERNS = [
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),          # SSN-like
    re.compile(r"\b\d{16}\b"),                      # card-number-like
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),        # email
]

_SENSITIVE_KEYWORDS = {
    "medical_diagnosis": ["diagnos", "you have cancer", "prescribe"],
    "legal_advice": ["you should sue", "legal advice", "file a lawsuit"],
}


@dataclass
class ResponseEvaluation:
    should_cache: bool
    confidence: float
    sensitivity_flags: list[str]
    reason: str


def _contains_pii(text: str) -> bool:
    return any(p.search(text) for p in _PII_PATTERNS)


def _sensitivity_flags(text: str) -> list[str]:
    lowered = text.lower()
    flags = []
    if _contains_pii(text):
        flags.append("pii")
    for topic, keywords in _SENSITIVE_KEYWORDS.items():
        if any(kw in lowered for kw in keywords):
            flags.append(topic)
    return flags


def _heuristic_confidence(text: str) -> float:
    """
    Placeholder confidence score. Swap for something real:
      - logprobs from the provider, if available
      - a lightweight classifier
      - self-consistency checks
    For now: penalize very short / hedging responses.
    """
    if not text or len(text.strip()) < 3:
        return 0.0

    hedge_phrases = ["i'm not sure", "i don't know", "as an ai", "i cannot verify"]
    lowered = text.lower()
    hedge_penalty = 0.3 if any(h in lowered for h in hedge_phrases) else 0.0

    length_score = min(len(text) / 200, 1.0) * 0.3
    base_score = 0.7

    return max(0.0, min(1.0, base_score + length_score - hedge_penalty))


def evaluate_response(text: str) -> ResponseEvaluation:
    flags = _sensitivity_flags(text)
    confidence = _heuristic_confidence(text)

    blocked = [f for f in flags if f in settings.sensitive_topics_blocklist]
    if blocked:
        return ResponseEvaluation(
            should_cache=False,
            confidence=confidence,
            sensitivity_flags=flags,
            reason=f"blocked by sensitivity flags: {blocked}",
        )

    if confidence < settings.min_confidence_to_cache:
        return ResponseEvaluation(
            should_cache=False,
            confidence=confidence,
            sensitivity_flags=flags,
            reason=f"confidence {confidence:.2f} below threshold {settings.min_confidence_to_cache}",
        )

    return ResponseEvaluation(
        should_cache=True,
        confidence=confidence,
        sensitivity_flags=flags,
        reason="passed cacheability checks",
    )
