from app.cache.semantic_cache import SemanticCandidate
from app.evaluation.similarity_evaluator import AdaptiveThresholdTracker, evaluate_candidates


def _candidate(score: float) -> SemanticCandidate:
    return SemanticCandidate(
        id="abc",
        score=score,
        prompt="test prompt",
        response="test response",
        metadata={},
        cached_at=0.0,
        domain="general_knowledge",
    )


def test_no_candidates_is_miss():
    result = evaluate_candidates([])
    assert result.is_hit is False
    assert result.reason == "no_candidates"


def test_score_above_threshold_is_hit():
    result = evaluate_candidates([_candidate(0.99)], domain="unit_test_domain_a")
    assert result.is_hit is True


def test_score_below_threshold_is_miss():
    result = evaluate_candidates([_candidate(0.5)], domain="unit_test_domain_b")
    assert result.is_hit is False


def test_adaptive_threshold_raises_on_bad_feedback():
    tracker = AdaptiveThresholdTracker(window=20, step=0.01)
    domain = "flaky_domain"
    start = tracker.get_threshold(domain)

    for _ in range(15):
        tracker.record_feedback(domain, was_correct_hit=False)

    assert tracker.get_threshold(domain) > start


def test_adaptive_threshold_lowers_on_great_feedback():
    tracker = AdaptiveThresholdTracker(window=20, step=0.01)
    domain = "reliable_domain"
    start = tracker.get_threshold(domain)

    for _ in range(15):
        tracker.record_feedback(domain, was_correct_hit=True)

    assert tracker.get_threshold(domain) < start
