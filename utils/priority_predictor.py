"""Hybrid rule-based and machine-learning ticket priority assignment."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from utils.feature_engineering import build_vectorizer


HIGH_PRIORITY_PATTERNS = {
    "service outage": 5,
    "server down": 5,
    "system down": 5,
    "cannot access": 3,
    "payment failed": 4,
    "payment gateway": 4,
    "security breach": 6,
    "data loss": 6,
    "fraud": 5,
    "hacked": 5,
    "urgent": 3,
    "critical": 4,
    "production": 3,
    "blocked": 2,
    "multiple customers": 3,
    "cannot complete": 3,
}

MEDIUM_PRIORITY_PATTERNS = {
    "refund": 2,
    "charged twice": 3,
    "incorrect charge": 3,
    "not working": 2,
    "error": 1,
    "complaint": 2,
    "delivery delayed": 2,
    "subscription": 1,
    "account locked": 2,
    "unable to": 2,
}

LOW_PRIORITY_PATTERNS = {
    "password reset": -2,
    "how to": -2,
    "feature request": -2,
    "general question": -2,
    "update details": -1,
    "information": -1,
}


@dataclass
class PriorityResult:
    priority: str
    risk_score: int
    matched_keywords: list[str]
    urgency: str
    reason: str


def predict_priority_rule_based(text: str) -> PriorityResult:
    """Assign priority using transparent, weighted operational rules."""
    normalized = re.sub(r"\s+", " ", str(text).lower()).strip()
    score = 0
    matches: list[str] = []

    for phrase, weight in HIGH_PRIORITY_PATTERNS.items():
        if phrase in normalized:
            score += weight
            matches.append(phrase)
    for phrase, weight in MEDIUM_PRIORITY_PATTERNS.items():
        if phrase in normalized:
            score += weight
            matches.append(phrase)
    for phrase, weight in LOW_PRIORITY_PATTERNS.items():
        if phrase in normalized:
            score += weight
            matches.append(phrase)

    if re.search(r"\b(asap|immediately|emergency|severe)\b", normalized):
        score += 3
        matches.append("urgent language")
    if re.search(r"\b(all|everyone|entire|many)\b", normalized):
        score += 2
        matches.append("broad impact")

    if score >= 4:
        priority, urgency = "High", "Immediate response recommended (0-2 hours)"
    elif score >= 1:
        priority, urgency = "Medium", "Respond within the standard business window (4-8 hours)"
    else:
        priority, urgency = "Low", "Respond through the normal queue (within 24 hours)"

    reason = (
        f"Matched operational signals: {', '.join(dict.fromkeys(matches))}."
        if matches
        else "No critical operational or urgency signals were detected."
    )
    return PriorityResult(priority, max(0, min(score * 12 + 25, 100)), matches, urgency, reason)


def train_priority_model(texts, priorities) -> Pipeline:
    """Train an optional supervised priority classifier."""
    model = Pipeline(
        [
            ("tfidf", build_vectorizer(max_features=4000, ngram_range=(1, 2))),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    model.fit(texts, priorities)
    return model


def enrich_priorities(dataframe, text_column: str = "ticket_text"):
    """Populate missing priorities while preserving supplied business labels."""
    enriched = dataframe.copy()
    generated = enriched[text_column].map(lambda text: predict_priority_rule_based(text).priority)
    if "priority" not in enriched:
        enriched["priority"] = generated
    else:
        normalized = enriched["priority"].astype("string").str.title()
        enriched["priority"] = normalized.where(normalized.isin(["High", "Medium", "Low"]), generated)
    return enriched
