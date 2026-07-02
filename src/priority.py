"""Priority scoring based on sentiment classification."""

SENTIMENT_PRIORITY = {
    "Critical": 1.0,
    "Negative": 0.7,
    "Neutral": 0.4,
    "Positive": 0.2,
}

SENTIMENT_LABELS = list(SENTIMENT_PRIORITY.keys())


def compute_priority_score(sentiment: str, confidence: float = 1.0) -> float:
    """
    Map sentiment label to a 0-1 priority score.
    Critical issues get highest priority; confidence scales the score.
    """
    base = SENTIMENT_PRIORITY.get(sentiment, 0.5)
    return round(min(1.0, base * (0.7 + 0.3 * confidence)), 3)


def priority_tier(score: float) -> str:
    if score >= 0.85:
        return "IMMEDIATE"
    if score >= 0.65:
        return "HIGH"
    if score >= 0.45:
        return "MEDIUM"
    return "LOW"
