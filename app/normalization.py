"""
Prompt Normalization
---------------------
Cleans and canonicalizes incoming prompts before they hit the cache lookup
or embedding stage. Also produces the hash used for exact-match caching.

Pipeline: remove noise -> canonicalize whitespace/case -> detect language
-> hash.
"""
import hashlib
import re
import unicodedata
from dataclasses import dataclass

try:
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = 0
    _HAS_LANGDETECT = True
except ImportError:
    _HAS_LANGDETECT = False


_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class NormalizedPrompt:
    raw: str
    canonical: str
    language: str
    exact_hash: str


def _strip_noise(text: str) -> str:
    """Remove control chars, zero-width chars, normalize unicode."""
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return text.strip()


def _canonicalize(text: str) -> str:
    """
    Lowercase + collapse whitespace + strip trailing punctuation noise.
    NOTE: canonical form is used for hashing / exact match only.
    The raw text (not canonical) is what actually gets embedded and
    sent to the LLM, so we don't destroy meaning/casing for the model.
    """
    text = text.lower()
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def _detect_language(text: str) -> str:
    if not text:
        return "unknown"
    if _HAS_LANGDETECT:
        try:
            return detect(text)
        except Exception:
            return "unknown"
    return "unknown"


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_prompt(raw_prompt: str) -> NormalizedPrompt:
    cleaned = _strip_noise(raw_prompt)
    canonical = _canonicalize(cleaned)
    language = _detect_language(cleaned)
    exact_hash = _hash(canonical)

    return NormalizedPrompt(
        raw=cleaned,
        canonical=canonical,
        language=language,
        exact_hash=exact_hash,
    )
