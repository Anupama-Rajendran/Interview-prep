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


# ── LLM graders ────────────────────────────────────────────────────────────────

def grade_score_calibration(
    eval_id: str,
    description: str,
    actual_score: float,
    expected_tier: str,
    answer_label: str = "",
) -> EvalResult:
    """
    Check that an evaluated answer lands in the expected rubric tier.

    Tiers (based on HR / HM / Tech rubrics, widened by ±1.5 to absorb LLM variance):
      superior        →  7.5 – 10.0   (rubric: 9-10)
      satisfactory    →  5.0 –  8.5   (rubric: 6-8)
      needs_work      →  2.5 –  6.0   (rubric: 3-5)
      unsatisfactory  →  1.0 –  3.5   (rubric: 1-2)

    Score is 1.0 when inside the range; decays linearly as the miss grows.
    """
    TIER_RANGES: dict[str, tuple[float, float]] = {
        "superior":      (7.5, 10.0),
        "satisfactory":  (5.0,  8.5),
        "needs_work":    (2.5,  6.0),
        "unsatisfactory":(1.0,  3.5),
    }
    lo, hi = TIER_RANGES.get(expected_tier, (1.0, 10.0))
    in_range = lo <= actual_score <= hi

    if in_range:
        partial = 1.0
    else:
        miss = min(abs(actual_score - lo), abs(actual_score - hi))
        partial = max(0.0, 1.0 - miss / 3.0)   # ±3 points beyond range = score 0

    return EvalResult(
        eval_id=eval_id,
        passed=in_range,
        score=round(partial, 3),
        description=description,
        details={
            "actual_score":   actual_score,
            "expected_tier":  expected_tier,
            "expected_range": [lo, hi],
            "answer_label":   answer_label,
            "in_range":       in_range,
        },
    )


def grade_faithfulness(
    eval_id: str,
    description: str,
    feedback_report: dict,
    conversation_history: list[dict],
    fast: bool = False,
    anthropic_client: Any = None,
) -> EvalResult:
    """
    Check that claims in the feedback report are grounded in the interview transcript.

    A "claim" is any verifiable statement in:
      - top_strengths          (list of strings)
      - improvement_areas[].observation
      - recommendation_reason

    Fast mode  — word-overlap heuristic: a claim is supported when >= 25% of its
                 distinctive words (length >= 5) appear in the transcript.
    Full mode  — LLM-as-judge: Claude rates each claim SUPPORTED / PARTIAL / UNSUPPORTED.

    Returns score = fraction of claims that are supported (0.0 – 1.0).
    passed = True when score >= 0.6 (at least 60% of claims are grounded).
    """
    # ── Extract verifiable claims ─────────────────────────────────────────────
    claims: list[tuple[str, str]] = []   # (type, text)
    for s in feedback_report.get("top_strengths", []):
        if isinstance(s, str) and len(s) > 10:
            claims.append(("strength", s))
    for area in feedback_report.get("improvement_areas", []):
        obs = area.get("observation", "")
        if isinstance(obs, str) and len(obs) > 10:
            claims.append(("observation", obs))
    reason = feedback_report.get("recommendation_reason", "")
    if isinstance(reason, str) and len(reason) > 10:
        claims.append(("recommendation", reason))

    if not claims:
        return EvalResult(
            eval_id=eval_id, passed=True, score=1.0,
            description=description,
            details={"note": "No verifiable claims found in feedback report"},
        )

    # ── Build a flat transcript string ────────────────────────────────────────
    transcript = " ".join(
        msg.get("content", "")
        for msg in conversation_history
        if msg.get("role") != "system"
    ).lower()

    # ── Fast: word-overlap heuristic ─────────────────────────────────────────
    if fast:
        STOPWORDS = {
            "about", "their", "which", "where", "there", "could", "would",
            "should", "these", "those", "other", "after", "while", "since",
            "being", "during", "before", "through", "between", "answer",
            "candidate", "question", "interview",
        }

        supported: list[dict] = []
        unsupported: list[dict] = []

        for claim_type, claim_text in claims:
            words = {
                w for w in re.findall(r"\b[a-z]{5,}\b", claim_text.lower())
                if w not in STOPWORDS
            }
            if not words:
                supported.append({"claim": claim_text[:80], "type": claim_type,
                                   "note": "no_distinctive_words"})
                continue
            overlap = sum(1 for w in words if w in transcript)
            ratio   = overlap / len(words)
            entry   = {"claim": claim_text[:80], "type": claim_type,
                       "overlap_ratio": round(ratio, 2), "words_checked": sorted(words)}
            if ratio >= 0.25:
                supported.append(entry)
            else:
                unsupported.append(entry)

        faithfulness_score = len(supported) / len(claims)
        passed = faithfulness_score >= 0.6

        return EvalResult(
            eval_id=eval_id,
            passed=passed,
            score=round(faithfulness_score, 3),
            description=description,
            details={
                "method":             "word_overlap_heuristic",
                "total_claims":       len(claims),
                "faithfulness_score": round(faithfulness_score, 3),
                "supported_claims":   supported,
                "unsupported_claims": unsupported,
            },
        )

    # ── Full: LLM-as-judge ────────────────────────────────────────────────────
    try:
        import anthropic as _anthropic
        client = anthropic_client or _anthropic.Anthropic()

        claims_text = "\n".join(
            f"{i + 1}. [{ctype}] {ctext}"
            for i, (ctype, ctext) in enumerate(claims)
        )

        judge_prompt = f"""You are an objective evaluator checking whether feedback claims are grounded in an interview transcript.

INTERVIEW TRANSCRIPT:
{transcript[:4000]}

FEEDBACK CLAIMS TO VERIFY:
{claims_text}

For each claim determine if it is:
- SUPPORTED   : The transcript contains clear evidence (candidate actually said or demonstrated this)
- PARTIAL     : The transcript partially supports the claim
- UNSUPPORTED : The claim references something not present in the transcript (hallucination)

Return ONLY this JSON — no markdown fences, no explanation:
{{
  "faithfulness_score": <0.0 to 1.0, fraction of claims rated SUPPORTED or PARTIAL>,
  "verdicts": [
    {{"claim_index": 1, "verdict": "SUPPORTED"|"PARTIAL"|"UNSUPPORTED", "evidence": "<brief quote or note>"}}
  ],
  "summary": "<one sentence overall assessment>"
}}"""

        response = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=1024,
            messages=[{"role": "user", "content": judge_prompt}],
        )
        raw = response.content[0].text.strip()

        # Strip possible markdown fences
        fence = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", raw)
        if fence:
            raw = fence.group(1)
        obj_s, obj_e = raw.find("{"), raw.rfind("}")
        if obj_s != -1 and obj_e > obj_s:
            raw = raw[obj_s: obj_e + 1]

        result_json      = json.loads(raw)
        faithfulness_score = float(result_json.get("faithfulness_score", 0.5))
        verdicts           = result_json.get("verdicts", [])
        unsupported_v      = [v for v in verdicts if v.get("verdict") == "UNSUPPORTED"]
        passed             = faithfulness_score >= 0.6

        return EvalResult(
            eval_id=eval_id,
            passed=passed,
            score=round(faithfulness_score, 3),
            description=description,
            details={
                "method":             "llm_judge (claude-3-haiku)",
                "total_claims":       len(claims),
                "faithfulness_score": faithfulness_score,
                "unsupported_claims": unsupported_v,
                "all_verdicts":       verdicts,
                "summary":            result_json.get("summary", ""),
            },
        )

    except Exception as exc:
        return EvalResult(
            eval_id=eval_id, passed=False, score=0.0,
            description=description, error=str(exc),
        )
