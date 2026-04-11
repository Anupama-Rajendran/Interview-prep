"""
evals/graders.py
═══════════════════════════════════════════════════════════════════════════════
Graders — functions that take an LLM output and return a pass/fail result
with a score, explanation, and any observed issues.

Two types of graders:
  Heuristic graders  — fast, deterministic, no API call
  LLM graders        — use Claude to judge output quality (slower, more nuanced)

All graders return an EvalResult dataclass.
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvalResult:
    """Result of a single eval check."""
    eval_id:     str
    passed:      bool
    score:       float          # 0.0 – 1.0
    description: str
    details:     dict = field(default_factory=dict)
    error:       str | None = None


# ── Heuristic graders ──────────────────────────────────────────────────────────

def grade_role_relevance(
    eval_id: str,
    description: str,
    question: str,
    required_context: list[str],
    forbidden_keywords: list[str],
    min_required_matches: int = 1,
) -> EvalResult:
    """
    Check that a generated question:
    - Contains at least `min_required_matches` words from `required_context`
    - Does NOT contain any word from `forbidden_keywords`
    """
    q_lower = question.lower()

    matched = [kw for kw in required_context if kw.lower() in q_lower]
    forbidden_found = [kw for kw in forbidden_keywords if kw.lower() in q_lower]

    relevance_ok  = len(matched) >= min_required_matches
    no_forbidden  = len(forbidden_found) == 0
    passed        = relevance_ok and no_forbidden

    score = 0.0
    if relevance_ok:
        score += 0.6
    if no_forbidden:
        score += 0.4

    return EvalResult(
        eval_id=eval_id,
        passed=passed,
        score=score,
        description=description,
        details={
            "question":         question[:200],
            "matched_context":  matched,
            "forbidden_found":  forbidden_found,
            "required_matches": min_required_matches,
        },
    )


def grade_anti_repetition(
    eval_id: str,
    description: str,
    new_question: str,
    already_asked: list[str],
    similarity_threshold: float = 0.6,
) -> EvalResult:
    """
    Check that a new question is not a near-duplicate of already-asked questions.
    Uses word-overlap Jaccard similarity.
    """
    def jaccard(a: str, b: str) -> float:
        set_a = set(re.findall(r"\w+", a.lower()))
        set_b = set(re.findall(r"\w+", b.lower()))
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    similarities = [
        {"asked": q[:100], "similarity": round(jaccard(new_question, q), 3)}
        for q in already_asked
    ]
    max_sim = max((s["similarity"] for s in similarities), default=0.0)
    passed  = max_sim < similarity_threshold

    return EvalResult(
        eval_id=eval_id,
        passed=passed,
        score=1.0 - max_sim,
        description=description,
        details={
            "new_question":   new_question[:200],
            "max_similarity": max_sim,
            "threshold":      similarity_threshold,
            "comparisons":    similarities,
        },
    )


def grade_rubric_score_ordering(
    eval_id: str,
    description: str,
    strong_eval: dict,
    weak_eval: dict,
    score_key: str = "clarity_score",
    min_gap: float = 2.0,
) -> EvalResult:
    """
    Check that the strong answer scored at least `min_gap` higher than the weak answer
    on the given score dimension.
    """
    strong_score = strong_eval.get(score_key, 5)
    weak_score   = weak_eval.get(score_key, 5)
    gap          = strong_score - weak_score
    passed       = gap >= min_gap

    return EvalResult(
        eval_id=eval_id,
        passed=passed,
        score=min(1.0, max(0.0, gap / (min_gap * 2))),
        description=description,
        details={
            "score_key":    score_key,
            "strong_score": strong_score,
            "weak_score":   weak_score,
            "gap":          gap,
            "required_gap": min_gap,
        },
    )


def grade_mode_awareness(
    eval_id: str,
    description: str,
    feedback_report: dict,
    forbidden_in_feedback: list[str],
    required_in_feedback: list[str],
) -> EvalResult:
    """
    Check that a feedback report:
    - Does NOT contain mode-inappropriate terms (e.g. STAR tips in HR-only)
    - DOES contain mode-appropriate terms
    """
    # Flatten the entire report to a single text blob
    report_text = json.dumps(feedback_report).lower()

    forbidden_found = [kw for kw in forbidden_in_feedback if kw.lower() in report_text]
    required_found  = [kw for kw in required_in_feedback  if kw.lower() in report_text]

    no_forbidden   = len(forbidden_found) == 0
    has_required   = len(required_found) >= max(1, len(required_in_feedback) // 2)
    passed         = no_forbidden and has_required

    score = 0.0
    if no_forbidden:
        score += 0.6
    if has_required:
        score += 0.4

    return EvalResult(
        eval_id=eval_id,
        passed=passed,
        score=score,
        description=description,
        details={
            "forbidden_found":  forbidden_found,
            "required_found":   required_found,
            "required_missing": [kw for kw in required_in_feedback if kw not in required_found],
        },
    )


def grade_feedback_specificity(
    eval_id: str,
    description: str,
    feedback_report: dict,
    must_not_contain: list[str],
) -> EvalResult:
    """
    Check that feedback is not the hardcoded generic fallback.
    The fallback phrases should not appear in a real LLM-generated report.
    """
    report_text = json.dumps(feedback_report).lower()
    found = [phrase for phrase in must_not_contain if phrase.lower() in report_text]
    passed = len(found) == 0

    return EvalResult(
        eval_id=eval_id,
        passed=passed,
        score=1.0 if passed else 0.0,
        description=description,
        details={
            "generic_phrases_found": found,
            "recommendation_reason": feedback_report.get("recommendation_reason", "")[:200],
            "top_strengths":         feedback_report.get("top_strengths", []),
        },
    )


def grade_weighted_score(
    eval_id: str,
    description: str,
    report_overall: float,
    scores: dict,
    mode: str,
) -> EvalResult:
    """
    Verify the overall score in the feedback report matches the weighted formula.
    Full panel: Tech 40% + Behavioral 40% + HR 20%
    Single round: 100% that round's score.
    """
    weights = {
        "full": {
            "hr_specialist":    0.20,
            "hiring_manager":   0.40,
            "technical_expert": 0.40,
        },
    }
    if mode == "full":
        wts = weights["full"]
    else:
        agent_map = {"hr": "hr_specialist", "hm": "hiring_manager", "tech": "technical_expert"}
        agent_key = agent_map.get(mode, "hr_specialist")
        wts = {agent_key: 1.0}

    expected = 0.0
    total_w  = 0.0
    for agent, w in wts.items():
        if agent in scores:
            expected  += scores[agent].get("overall", 0) * w
            total_w   += w

    expected = round(expected / total_w, 1) if total_w else 5.0
    tolerance = 0.2
    passed    = abs(report_overall - expected) <= tolerance

    return EvalResult(
        eval_id=eval_id,
        passed=passed,
        score=1.0 if passed else max(0.0, 1.0 - abs(report_overall - expected) / 2),
        description=description,
        details={
            "report_overall":  report_overall,
            "expected_score":  expected,
            "difference":      round(abs(report_overall - expected), 2),
            "tolerance":       tolerance,
            "mode":            mode,
            "weights_applied": wts,
        },
    )


def grade_pipeline_routing(
    eval_id: str,
    description: str,
    actual_route: str,
    expected_route: str,
) -> EvalResult:
    """Check the conditional edge routes to the expected next node."""
    passed = actual_route == expected_route
    return EvalResult(
        eval_id=eval_id,
        passed=passed,
        score=1.0 if passed else 0.0,
        description=description,
        details={
            "expected": expected_route,
            "actual":   actual_route,
        },
    )


def grade_company_context_usage(
    eval_id: str,
    description: str,
    system_prompt: str,
    company_name: str,
) -> EvalResult:
    """
    Check the system prompt includes the company name or context hints.
    """
    prompt_lower    = system_prompt.lower()
    company_lower   = company_name.lower()
    company_present = company_lower in prompt_lower
    context_present = "company context" in prompt_lower or "culture" in prompt_lower

    passed = company_present or context_present

    return EvalResult(
        eval_id=eval_id,
        passed=passed,
        score=1.0 if passed else 0.0,
        description=description,
        details={
            "company_name_in_prompt":  company_present,
            "context_block_in_prompt": context_present,
            "prompt_excerpt":          system_prompt[:300],
        },
    )
