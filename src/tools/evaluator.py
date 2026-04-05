"""
src/tools/evaluator.py
═══════════════════════════════════════════════════════════════════════════════
Shared answer evaluation utilities used by all agents.

Provides deterministic (rule-based) scoring as a fallback when the LLM
evaluator fails, and helper functions for score aggregation.
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import re
from typing import Optional


# ── Deterministic heuristics (fallback scoring) ───────────────────────────────

def heuristic_score(answer: str) -> dict[str, float]:
    """
    Rule-based scoring when LLM evaluation is unavailable.

    Scores: clarity, relevance, confidence (each 1–10)
    These are conservative estimates — real scoring happens via LLM.
    """
    if not answer or len(answer.strip()) < 10:
        return {"clarity": 1.0, "relevance": 1.0, "confidence": 1.0}

    words = answer.split()
    word_count = len(words)

    # Clarity: penalise very short or very rambling answers
    if word_count < 20:
        clarity = 4.0
    elif word_count > 400:
        clarity = 5.5  # Too verbose
    else:
        clarity = min(8.0, 5.0 + (word_count / 80))

    # Confidence: look for hedging language
    hedges = len(re.findall(
        r'\b(maybe|perhaps|i think|i guess|sort of|kind of|not sure|i believe)\b',
        answer.lower()
    ))
    confidence = max(3.0, 8.0 - hedges * 1.2)

    # Relevance: look for STAR-framework signals
    star_signals = 0
    if re.search(r'\b(situation|context|background)\b', answer.lower()): star_signals += 1
    if re.search(r'\b(task|goal|objective|challenge)\b', answer.lower()): star_signals += 1
    if re.search(r'\b(action|decided|implemented|built|led)\b', answer.lower()): star_signals += 1
    if re.search(r'\b(result|outcome|impact|achieved|reduced|increased)\b', answer.lower()): star_signals += 1
    relevance = 4.0 + star_signals * 1.5

    return {
        "clarity":    round(min(10.0, clarity), 1),
        "relevance":  round(min(10.0, relevance), 1),
        "confidence": round(min(10.0, confidence), 1),
    }


def aggregate_scores(round_scores: list[dict]) -> dict:
    """
    Aggregate multiple round scores into an overall performance summary.

    Args:
        round_scores: List of dicts each with keys: clarity, relevance, confidence, overall

    Returns:
        Dict with overall, breakdown, and grade
    """
    if not round_scores:
        return {"overall": 0.0, "grade": "N/A", "breakdown": {}}

    valid = [s for s in round_scores if isinstance(s, dict) and "overall" in s]
    if not valid:
        return {"overall": 0.0, "grade": "N/A", "breakdown": {}}

    overall = round(sum(s["overall"] for s in valid) / len(valid), 1)

    grade = score_to_grade(overall)

    return {
        "overall": overall,
        "grade": grade,
        "breakdown": {
            "clarity":    round(sum(s.get("clarity", 5) for s in valid) / len(valid), 1),
            "relevance":  round(sum(s.get("relevance", 5) for s in valid) / len(valid), 1),
            "confidence": round(sum(s.get("confidence", 5) for s in valid) / len(valid), 1),
        },
    }


def score_to_grade(score: float) -> str:
    """Convert numeric score (1–10) to letter grade."""
    if score >= 9.0: return "A+"
    if score >= 8.0: return "A"
    if score >= 7.0: return "B+"
    if score >= 6.0: return "B"
    if score >= 5.0: return "C"
    if score >= 4.0: return "D"
    return "F"


def score_to_label(score: float) -> str:
    """Convert score to human-readable label."""
    if score >= 8.5: return "Excellent"
    if score >= 7.0: return "Good"
    if score >= 5.5: return "Average"
    if score >= 4.0: return "Below average"
    return "Needs significant improvement"
