"""
Similarity Evaluator + Adaptive Threshold
-------------------------------------------
Decides whether a top-k semantic candidate is "close enough" to count as
a cache hit. The threshold adapts per-domain based on recent hit/miss
feedback, rather than using one static cutoff for everything.

Idea: a domain where false-cache-hits are cheap (e.g. general trivia) can
tolerate a lower threshold; a domain where a wrong cached answer is costly
(e.g. code, medical) should demand near-exact matches.
"""
from collections import defaultdict, deque
from dataclasses import dataclass

from app.cache.semantic_cache import SemanticCandidate
from app.config import settings


@dataclass
class EvaluationResult:
    is_hit: bool
    best_candidate: SemanticCandidate | None
    threshold_used: float
    reason: str


class AdaptiveThresholdTracker:
    """
    Tracks recent accept/reject feedback per domain and nudges the
    threshold up or down within [min, max] bounds.

    This is intentionally simple (EMA-style nudge) — swap for a bandit
    or Bayesian approach later if needed.
    """

    def __init__(self, window: int = 200, step: float = 0.005):
        self._window = window
        self._step = step
        self._feedback: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self._thresholds: dict[str, float] = defaultdict(lambda: settings.similarity_base_threshold)

    def get_threshold(self, domain: str) -> float:
        return self._thresholds[domain]

    def record_feedback(self, domain: str, was_correct_hit: bool):
        """
        Call this when downstream feedback confirms whether a cache hit
        was actually a good answer (e.g. user didn't immediately re-ask,
        or an explicit thumbs up/down).
        """
        self._feedback[domain].append(was_correct_hit)
        recent = self._feedback[domain]
        if len(recent) < 10:
            return  # not enough signal yet

        accuracy = sum(recent) / len(recent)
        current = self._thresholds[domain]

        if accuracy < 0.9:
            # too many bad hits -> raise the bar
            new_threshold = min(current + self._step, settings.similarity_max_threshold)
        elif accuracy > 0.98:
            # very safe -> loosen slightly to catch more hits
            new_threshold = max(current - self._step, settings.similarity_min_threshold)
        else:
            new_threshold = current

        self._thresholds[domain] = new_threshold


adaptive_threshold_tracker = AdaptiveThresholdTracker()


def evaluate_candidates(
    candidates: list[SemanticCandidate], domain: str = "general_knowledge"
) -> EvaluationResult:
    if not candidates:
        return EvaluationResult(
            is_hit=False,
            best_candidate=None,
            threshold_used=adaptive_threshold_tracker.get_threshold(domain),
            reason="no_candidates",
        )

    best = max(candidates, key=lambda c: c.score)
    threshold = adaptive_threshold_tracker.get_threshold(domain)

    if best.score >= threshold:
        return EvaluationResult(
            is_hit=True,
            best_candidate=best,
            threshold_used=threshold,
            reason=f"score {best.score:.4f} >= threshold {threshold:.4f}",
        )

    return EvaluationResult(
        is_hit=False,
        best_candidate=best,
        threshold_used=threshold,
        reason=f"score {best.score:.4f} < threshold {threshold:.4f}",
    )
