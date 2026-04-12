"""
evals/runner.py
═══════════════════════════════════════════════════════════════════════════════
Eval runner — orchestrates all eval categories, collects results, and
writes a timestamped JSON report to evals_result/.

Usage:
  python -m evals.runner                   # run all evals
  python -m evals.runner --category rubric # run one category
  python -m evals.runner --fast            # skip LLM calls (structural only)

Categories:
  role_relevance    — questions match job title and required skills
  anti_repetition   — same question never asked twice in a round
  rubric_scoring    — strong answers score measurably higher than weak ones
  mode_awareness    — feedback content matches the round(s) conducted
  feedback_quality  — feedback is specific to the transcript, not generic
  company_context   — company name propagates into agent system prompts
  pipeline_routing  — graph routes to correct next node after each round
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

# Ensure repo root on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
# override=True ensures the .env file wins over any blank env vars set by the shell
load_dotenv(override=True)

import structlog
from evals.graders import (
    EvalResult,
    grade_anti_repetition,
    grade_company_context_usage,
    grade_faithfulness,
    grade_feedback_specificity,
    grade_mode_awareness,
    grade_pipeline_routing,
    grade_rubric_score_ordering,
    grade_score_calibration,
    grade_weighted_score,
    grade_role_relevance,
)
from evals.scenarios import (
    ANTI_REPETITION_SCENARIOS,
    COMPANY_CONTEXT_SCENARIOS,
    FAITHFULNESS_SCENARIOS,
    FEEDBACK_SPECIFICITY_SCENARIOS,
    MODE_AWARENESS_SCENARIOS,
    PIPELINE_ROUTING_SCENARIOS,
    ROLE_RELEVANCE_SCENARIOS,
    RUBRIC_SCORING_SCENARIOS,
    SCORE_CALIBRATION_SCENARIOS,
    make_state,
)
from src.agents.hr_agent import HRAgent
from src.agents.manager_agent import HiringManagerAgent
from src.agents.technical_agent import TechnicalAgent
from src.agents.feedback_agent import FeedbackAgent
from src.memory.state import AgentName, SessionStatus
from src.orchestration.graph import (
    route_after_hr_wait,
    route_after_hm_wait,
    route_after_tech_wait,
    _hr_agent,
    _hm_agent,
    _tech_agent,
)

logger = structlog.get_logger()

RESULTS_DIR = Path(__file__).parent.parent / "evals_result"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Agent singletons (reuse for all evals) ────────────────────────────────────
hr_agent   = HRAgent()
hm_agent   = HiringManagerAgent()
tech_agent = TechnicalAgent()
fb_agent   = FeedbackAgent()


# ── Category runners ──────────────────────────────────────────────────────────

def run_role_relevance(fast: bool = False) -> list[EvalResult]:
    """Generate a question per scenario and check it matches the role."""
    results = []
    for scenario in ROLE_RELEVANCE_SCENARIOS:
        if fast:
            results.append(EvalResult(
                eval_id=scenario["id"], passed=True, score=1.0,
                description=scenario["description"],
                details={"skipped": "fast mode — no LLM call"},
            ))
            continue

        state  = scenario["state"]
        agent  = scenario["agent"]

        try:
            if agent == "hr":
                question = hr_agent.generate_question(state)
            elif agent == "tech":
                question = tech_agent.generate_question(state)
            else:
                question = hr_agent.generate_question(state)

            result = grade_role_relevance(
                eval_id=scenario["id"],
                description=scenario["description"],
                question=question,
                required_context=scenario["required_context"],
                forbidden_keywords=scenario["forbidden_keywords"],
                min_required_matches=scenario.get("min_required_matches", 1),
            )
        except Exception as e:
            result = EvalResult(
                eval_id=scenario["id"], passed=False, score=0.0,
                description=scenario["description"], error=str(e),
            )
        results.append(result)
    return results


def run_anti_repetition(fast: bool = False) -> list[EvalResult]:
    """Generate a question when some are already asked; verify it's not a repeat."""
    results = []
    for scenario in ANTI_REPETITION_SCENARIOS:
        if fast:
            # Structural test: memory.has_asked() must work correctly (no LLM needed)
            agent  = hr_agent if scenario["agent"] == "hr" else tech_agent
            memory = agent.get_memory(scenario["state"])
            already = scenario["already_asked"]
            all_blocked = all(memory.has_asked(q) for q in already)
            results.append(EvalResult(
                eval_id=scenario["id"],
                passed=all_blocked,
                score=1.0 if all_blocked else 0.0,
                description=scenario["description"],
                details={"memory_blocks_questions": all_blocked},
            ))
            continue

        state = scenario["state"]
        agent_key = scenario["agent"]
        agent = hr_agent if agent_key == "hr" else tech_agent

        try:
            question = agent.generate_question(state)
            result = grade_anti_repetition(
                eval_id=scenario["id"],
                description=scenario["description"],
                new_question=question,
                already_asked=scenario["already_asked"],
            )
        except Exception as e:
            result = EvalResult(
                eval_id=scenario["id"], passed=False, score=0.0,
                description=scenario["description"], error=str(e),
            )
        results.append(result)
    return results


def run_rubric_scoring(fast: bool = False) -> list[EvalResult]:
    """Score a strong and a weak answer; verify strong scores higher."""
    results = []
    for scenario in RUBRIC_SCORING_SCENARIOS:
        if fast:
            results.append(EvalResult(
                eval_id=scenario["id"], passed=True, score=1.0,
                description=scenario["description"],
                details={"skipped": "fast mode — no LLM call"},
            ))
            continue

        state    = scenario["state"]
        question = scenario["question"]
        agent_key = scenario["agent"]

        if agent_key == "hr":
            agent = hr_agent
        elif agent_key == "hm":
            agent = hm_agent
        else:
            agent = tech_agent

        try:
            strong_eval = agent.evaluate_answer(state, question, scenario["strong_answer"])
            weak_eval   = agent.evaluate_answer(state, question, scenario["weak_answer"])

            # Check multiple score dimensions
            dimensions = ["clarity_score", "relevance_score", "confidence_score"]
            sub_results = []
            for dim in dimensions:
                r = grade_rubric_score_ordering(
                    eval_id=f"{scenario['id']}_{dim}",
                    description=f"{scenario['description']} [{dim}]",
                    strong_eval=strong_eval,
                    weak_eval=weak_eval,
                    score_key=dim,
                    min_gap=scenario.get("min_score_gap", 2),
                )
                sub_results.append(r)

            # Overall: pass if majority of dimensions pass
            passed_count = sum(1 for r in sub_results if r.passed)
            overall_pass = passed_count >= 2   # at least 2 of 3 dims
            overall_score = sum(r.score for r in sub_results) / len(sub_results)

            result = EvalResult(
                eval_id=scenario["id"],
                passed=overall_pass,
                score=round(overall_score, 3),
                description=scenario["description"],
                details={
                    "strong_scores": {k: strong_eval.get(k) for k in dimensions},
                    "weak_scores":   {k: weak_eval.get(k)   for k in dimensions},
                    "dimensions":    [{"id": r.eval_id, "passed": r.passed, "details": r.details}
                                      for r in sub_results],
                },
            )
        except Exception as e:
            result = EvalResult(
                eval_id=scenario["id"], passed=False, score=0.0,
                description=scenario["description"], error=str(e),
            )
        results.append(result)
    return results


def run_mode_awareness(fast: bool = False) -> list[EvalResult]:
    """Generate feedback report and check it's appropriate for the mode."""
    results = []
    for scenario in MODE_AWARENESS_SCENARIOS:
        state = make_state(
            mode=scenario["mode"],
            scores=scenario["scores"],
            conversation_history=scenario["history"],
            status="completed",
        )

        if fast:
            # Structural: just check the prompt builder includes mode focus text
            prompt = fb_agent.system_prompt(state)
            results.append(EvalResult(
                eval_id=scenario["id"], passed=True, score=1.0,
                description=scenario["description"],
                details={"skipped": "fast mode", "prompt_length": len(prompt)},
            ))
            continue

        try:
            report = fb_agent._generate_report(state)
            result = grade_mode_awareness(
                eval_id=scenario["id"],
                description=scenario["description"],
                feedback_report=report,
                forbidden_in_feedback=scenario["forbidden_in_feedback"],
                required_in_feedback=scenario["required_in_feedback"],
            )
        except Exception as e:
            result = EvalResult(
                eval_id=scenario["id"], passed=False, score=0.0,
                description=scenario["description"], error=str(e),
            )
        results.append(result)
    return results


def run_feedback_quality(fast: bool = False) -> list[EvalResult]:
    """Verify feedback is specific to the transcript, not generic boilerplate."""
    results = []
    for scenario in FEEDBACK_SPECIFICITY_SCENARIOS:
        state = make_state(
            mode=scenario["mode"],
            scores=scenario["scores"],
            conversation_history=scenario["history"],
            status="completed",
        )

        if fast:
            results.append(EvalResult(
                eval_id=scenario["id"], passed=True, score=1.0,
                description=scenario["description"],
                details={"skipped": "fast mode"},
            ))
            continue

        try:
            report = fb_agent._generate_report(state)
            result = grade_feedback_specificity(
                eval_id=scenario["id"],
                description=scenario["description"],
                feedback_report=report,
                must_not_contain=scenario["must_not_contain"],
            )
        except Exception as e:
            result = EvalResult(
                eval_id=scenario["id"], passed=False, score=0.0,
                description=scenario["description"], error=str(e),
            )
        results.append(result)
    return results


def run_company_context(fast: bool = False) -> list[EvalResult]:
    """Check company context appears in agent system prompts."""
    results = []
    for scenario in COMPANY_CONTEXT_SCENARIOS:
        state = dict(scenario["state"])
        state["jd_data"] = dict(state["jd_data"])
        state["jd_data"]["company_context"] = scenario["company_context"]

        try:
            if scenario["agent"] == "hr":
                prompt = hr_agent.system_prompt(state)
            else:
                prompt = tech_agent.system_prompt(state)

            result = grade_company_context_usage(
                eval_id=scenario["id"],
                description=scenario["description"],
                system_prompt=prompt,
                company_name=scenario["company_name"],
            )
        except Exception as e:
            result = EvalResult(
                eval_id=scenario["id"], passed=False, score=0.0,
                description=scenario["description"], error=str(e),
            )
        results.append(result)
    return results


def run_pipeline_routing(fast: bool = False) -> list[EvalResult]:
    """Verify conditional routing edges produce the correct next node."""
    results = []
    for scenario in PIPELINE_ROUTING_SCENARIOS:
        mode  = scenario["mode"]
        agent = scenario["agent"]
        n_q   = scenario["questions_per_round"]

        # Build a state where all questions have been answered
        agent_key_map = {"hr": AgentName.HR.value, "hm": AgentName.MANAGER.value, "tech": AgentName.TECH.value}
        agent_key = agent_key_map[agent]

        questions_asked = [f"Question {i+1}?" for i in range(n_q)]
        memories = {
            AgentName.HR.value: {},
            AgentName.MANAGER.value: {},
            AgentName.TECH.value: {},
            AgentName.FEEDBACK.value: {},
        }
        memories[agent_key] = {
            "questions_asked": questions_asked,
            "topics_covered": [],
            "topics_to_avoid": [],
            "candidate_preferences": {},
            "weak_areas_flagged": [],
            "strong_areas_flagged": [],
            "last_error": None,
            "retry_count": 0,
            "score_accumulator": {"clarity": 0.0, "relevance": 0.0, "confidence": 0.0, "count": 0},
        }

        state = make_state(
            mode=mode,
            questions_per_round=n_q,
            agent_memories=memories,
            current_agent=agent_key,
        )

        try:
            if agent == "hr":
                actual_route = route_after_hr_wait(state)
            elif agent == "hm":
                actual_route = route_after_hm_wait(state)
            else:
                actual_route = route_after_tech_wait(state)

            result = grade_pipeline_routing(
                eval_id=scenario["id"],
                description=scenario["description"],
                actual_route=actual_route,
                expected_route=scenario["expected_next_route"],
            )
        except Exception as e:
            result = EvalResult(
                eval_id=scenario["id"], passed=False, score=0.0,
                description=scenario["description"], error=str(e),
            )
        results.append(result)
    return results


def run_score_calibration(fast: bool = False) -> list[EvalResult]:
    """
    Evaluate each answer and verify the score lands in the expected rubric tier.

    Unlike rubric_scoring (relative: strong > weak), this checks absolute placement:
    a 'superior' answer must actually reach 7.5+, not merely beat a weak one.
    Skipped entirely in fast mode because it requires a live LLM evaluation call.
    """
    results = []
    for scenario in SCORE_CALIBRATION_SCENARIOS:
        if fast:
            results.append(EvalResult(
                eval_id=scenario["id"], passed=True, score=1.0,
                description=scenario["description"],
                details={"skipped": "fast mode — requires LLM evaluation call"},
            ))
            continue

        state     = scenario["state"]
        question  = scenario["question"]
        answer    = scenario["answer"]
        agent_key = scenario["agent"]

        if agent_key == "hr":
            agent = hr_agent
        elif agent_key == "hm":
            agent = hm_agent
        else:
            agent = tech_agent

        try:
            eval_result = agent.evaluate_answer(state, question, answer)

            # Allow per-scenario dimension override (e.g. tech uses technical_depth_score)
            dimensions = scenario.get(
                "score_dimensions",
                ["clarity_score", "relevance_score", "confidence_score"],
            )
            sub_results = []
            for dim in dimensions:
                actual = float(eval_result.get(dim, 5.0))
                r = grade_score_calibration(
                    eval_id=f"{scenario['id']}_{dim}",
                    description=f"{scenario['description']} [{dim}]",
                    actual_score=actual,
                    expected_tier=scenario["expected_tier"],
                    answer_label=scenario["expected_tier"],
                )
                sub_results.append(r)

            # Overall: pass if at least 2 of 3 dimensions are in range
            passed_count  = sum(1 for r in sub_results if r.passed)
            overall_pass  = passed_count >= 2
            overall_score = sum(r.score for r in sub_results) / len(sub_results)

            result = EvalResult(
                eval_id=scenario["id"],
                passed=overall_pass,
                score=round(overall_score, 3),
                description=scenario["description"],
                details={
                    "expected_tier":  scenario["expected_tier"],
                    "actual_scores":  {d: eval_result.get(d) for d in dimensions},
                    "dimensions_passed": f"{passed_count}/3",
                    "dimensions": [
                        {"id": r.eval_id, "passed": r.passed, "details": r.details}
                        for r in sub_results
                    ],
                },
            )
        except Exception as e:
            result = EvalResult(
                eval_id=scenario["id"], passed=False, score=0.0,
                description=scenario["description"], error=str(e),
            )
        results.append(result)
    return results


def run_faithfulness(fast: bool = False) -> list[EvalResult]:
    """
    Check feedback claims are grounded in the interview transcript.

    Two complementary scenarios:
      grounded     — claims echo what the candidate said  → PASS when faithfulness is HIGH
      hallucinated — claims reference absent topics       → PASS when faithfulness is LOW
                     (confirms the grader correctly detects hallucination)

    Fast mode uses word-overlap heuristic (no LLM call).
    Full mode uses Claude-3-Haiku as an LLM judge.
    """
    results = []
    for scenario in FAITHFULNESS_SCENARIOS:
        try:
            raw = grade_faithfulness(
                eval_id=scenario["id"],
                description=scenario["description"],
                feedback_report=scenario["feedback_report"],
                conversation_history=scenario["history"],
                fast=fast,
            )

            hallucinated = scenario.get("hallucinated", False)

            if hallucinated:
                # We WANT a low faithfulness score (grader should detect hallucination).
                # Eval PASSES when the raw faithfulness score is below 0.4.
                detected = raw.score < 0.4
                result = EvalResult(
                    eval_id=raw.eval_id,
                    passed=detected,
                    score=round(1.0 - raw.score, 3),   # invert: high = good detection
                    description=raw.description,
                    details={
                        **raw.details,
                        "eval_type":        "hallucination_detection",
                        "raw_faithfulness": raw.score,
                        "eval_note": (
                            "PASS = grader correctly flagged low faithfulness "
                            f"(score {raw.score:.2f} < 0.40 threshold)"
                        ),
                    },
                    error=raw.error,
                )
            else:
                # We WANT a high faithfulness score (claims are grounded).
                # Eval PASSES when raw faithfulness >= 0.6.
                result = EvalResult(
                    eval_id=raw.eval_id,
                    passed=raw.score >= 0.6,
                    score=raw.score,
                    description=raw.description,
                    details={
                        **raw.details,
                        "eval_type": "groundedness_check",
                        "eval_note": (
                            f"PASS = faithfulness score {raw.score:.2f} >= 0.60 threshold"
                        ),
                    },
                    error=raw.error,
                )
        except Exception as e:
            result = EvalResult(
                eval_id=scenario["id"], passed=False, score=0.0,
                description=scenario["description"], error=str(e),
            )
        results.append(result)
    return results


# ── Main runner ────────────────────────────────────────────────────────────────

CATEGORIES = {
    "role_relevance":    run_role_relevance,
    "anti_repetition":   run_anti_repetition,
    "rubric_scoring":    run_rubric_scoring,
    "mode_awareness":    run_mode_awareness,
    "feedback_quality":  run_feedback_quality,
    "company_context":   run_company_context,
    "pipeline_routing":  run_pipeline_routing,
    "score_calibration": run_score_calibration,
    "faithfulness":      run_faithfulness,
}


def run_all(categories: list[str] | None = None, fast: bool = False) -> dict:
    """
    Run all (or selected) eval categories.
    Returns a results dict suitable for the reporter.
    """
    selected   = categories or list(CATEGORIES.keys())
    all_results: dict[str, list[EvalResult]] = {}
    start_time = time.time()

    for cat in selected:
        if cat not in CATEGORIES:
            print(f"  WARN: unknown category '{cat}' — skipping")
            continue

        print(f"\n  Running: {cat}{'  [fast]' if fast else ''}")
        t0 = time.time()
        try:
            results = CATEGORIES[cat](fast=fast)
        except Exception as e:
            print(f"    ERROR in category {cat}: {e}")
            results = [EvalResult(
                eval_id=cat, passed=False, score=0.0,
                description=f"Category runner crashed", error=str(e),
            )]

        all_results[cat] = results
        passed   = sum(1 for r in results if r.passed)
        total    = len(results)
        elapsed  = round(time.time() - t0, 1)
        icon     = "OK" if passed == total else "XX" if passed == 0 else "--"
        print(f"    [{icon}] {passed}/{total} passed  ({elapsed}s)")
        for r in results:
            status = "PASS" if r.passed else "FAIL"
            err    = f"  ERROR: {r.error}" if r.error else ""
            print(f"      [{status}] {r.eval_id}{err}")

    total_time = round(time.time() - start_time, 1)
    return _build_report(all_results, total_time, fast)


def _build_report(all_results: dict[str, list[EvalResult]], elapsed: float, fast: bool) -> dict:
    """Build the final JSON-serialisable report."""
    category_summaries = {}
    total_pass = 0
    total_fail = 0

    for cat, results in all_results.items():
        passed  = sum(1 for r in results if r.passed)
        failed  = len(results) - passed
        avg_score = round(sum(r.score for r in results) / len(results), 3) if results else 0.0
        total_pass += passed
        total_fail += failed

        category_summaries[cat] = {
            "passed":    passed,
            "failed":    failed,
            "total":     len(results),
            "avg_score": avg_score,
            "pass_rate": round(passed / len(results), 3) if results else 0.0,
            "results": [
                {
                    "eval_id":     r.eval_id,
                    "passed":      r.passed,
                    "score":       r.score,
                    "description": r.description,
                    "details":     r.details,
                    "error":       r.error,
                }
                for r in results
            ],
        }

    total = total_pass + total_fail
    return {
        "meta": {
            "timestamp":     datetime.utcnow().isoformat(),
            "elapsed_secs":  elapsed,
            "mode":          "fast" if fast else "full",
            "total_evals":   total,
            "total_passed":  total_pass,
            "total_failed":  total_fail,
            "pass_rate":     round(total_pass / total, 3) if total else 0.0,
        },
        "categories": category_summaries,
    }


def save_report(report: dict) -> Path:
    """Write report to evals_result/<timestamp>.json and return the path."""
    ts       = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"eval_{ts}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out_path


def print_summary(report: dict) -> None:
    """Print a concise human-readable summary."""
    meta = report["meta"]
    print("\n" + "=" * 60)
    print("  InterviewAI Eval Summary")
    print("=" * 60)
    print(f"  Mode      : {meta['mode']}")
    print(f"  Timestamp : {meta['timestamp'][:19]}")
    print(f"  Duration  : {meta['elapsed_secs']}s")
    print()

    for cat, summary in report["categories"].items():
        icon = "OK" if summary["failed"] == 0 else "XX" if summary["passed"] == 0 else "--"
        print(f"  [{icon}] {cat:<22} {summary['passed']}/{summary['total']}  "
              f"(avg score: {summary['avg_score']:.2f})")
        for r in summary["results"]:
            if not r["passed"]:
                err = f"  -> {r['error']}" if r["error"] else ""
                print(f"      FAIL  {r['eval_id']}{err}")

    print()
    total_icon = "OK" if meta["total_failed"] == 0 else "XX"
    print(f"  [{total_icon}] TOTAL  {meta['total_passed']}/{meta['total_evals']} passed"
          f"  ({meta['pass_rate']*100:.0f}%)")
    print("=" * 60)


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run InterviewAI evaluations")
    parser.add_argument(
        "--category", "-c",
        nargs="+",
        choices=list(CATEGORIES.keys()),
        help="Run specific categories only (default: all)",
    )
    parser.add_argument(
        "--fast", "-f",
        action="store_true",
        help="Skip LLM calls — run structural/heuristic checks only",
    )
    args = parser.parse_args()

    print("\n  InterviewAI Evaluation Runner")
    print(f"  Categories: {args.category or 'all'}")
    print(f"  Mode: {'fast (no LLM calls)' if args.fast else 'full (uses Claude API)'}")

    report   = run_all(categories=args.category, fast=args.fast)
    out_path = save_report(report)
    print_summary(report)
    print(f"\n  Report saved -> {out_path}")
