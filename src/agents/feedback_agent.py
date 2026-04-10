"""
src/agents/feedback_agent.py
═══════════════════════════════════════════════════════════════════════════════
Feedback Coach Agent

Persona  : Encouraging, honest, action-oriented
Focus    : Full-session debrief, scoring, gap analysis, coaching tips
Memory   : Reads entire transcript + all per-round scores
Output   : Structured FeedbackReport dict stored in state["feedback_report"]
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import structlog

from src.agents.base_agent import BaseAgent
from src.memory.state import AgentName, InterviewState
from src.memory.chat_history import append_message, to_anthropic_messages

logger = structlog.get_logger()

TEMPLATE_PATH = Path(__file__).parent.parent.parent / "templates" / "feedback_system_prompt.txt"


class FeedbackAgent(BaseAgent):
    """
    Feedback Coach — final agent in the pipeline.

    Reads the full transcript and all round scores to produce:
    - An overall score (weighted average)
    - Per-round breakdown
    - Top 3 improvement areas with actionable tips
    - Model answers for the weakest responses
    - A "hire recommendation" summary

    This agent does NOT ask questions — it only analyses and reports.
    """

    agent_name = AgentName.FEEDBACK.value

    def system_prompt(self, state: InterviewState) -> str:
        if TEMPLATE_PATH.exists():
            return TEMPLATE_PATH.read_text()
        return """You are an expert interview coach providing honest, constructive feedback.
Your goal is to help the candidate improve, not to discourage them.
Be specific, actionable, and encouraging. Reference actual moments from their answers."""

    def generate_question(self, state: InterviewState) -> str:
        # Feedback agent does not ask questions
        return "[FEEDBACK_AGENT_NO_QUESTIONS]"

    def evaluate_answer(self, state: InterviewState, question: str, answer: str) -> dict[str, Any]:
        # Not used by Feedback agent
        return {}

    # ── Mode metadata ──────────────────────────────────────────────────────────

    _MODE_AGENTS = {
        "full": ["hr_specialist", "hiring_manager", "technical_expert"],
        "hr":   ["hr_specialist"],
        "hm":   ["hiring_manager"],
        "tech": ["technical_expert"],
    }

    # Weights used when computing the overall score for a full interview.
    # Single-round modes use weight 1.0 for their own agent.
    _ROUND_WEIGHTS = {
        "hr_specialist":   0.20,
        "hiring_manager":  0.40,
        "technical_expert": 0.40,
    }

    _MODE_FOCUS = {
        "full": (
            "All three rounds were conducted: HR Screening (20% weight), "
            "Hiring Manager Behavioral (40% weight), and Technical (40% weight). "
            "Apply the weighted formula when computing the overall score."
        ),
        "hr": (
            "Only the HR Screening round was conducted (100% weight). "
            "Focus feedback solely on: communication clarity, professionalism, "
            "self-presentation, cultural fit, and logistics fit (availability, motivation, salary). "
            "Do NOT mention STAR framework, technical skills, leadership, or coding — "
            "those were not assessed in this session."
        ),
        "hm": (
            "Only the Hiring Manager Behavioral round was conducted (100% weight). "
            "Focus on: STAR storytelling quality, leadership signals, conflict resolution, "
            "collaboration, and strategic thinking. "
            "Do NOT mention technical skills or HR logistics."
        ),
        "tech": (
            "Only the Technical round was conducted (100% weight). "
            "Focus on: technical depth, problem-solving approach, system design, "
            "and practical application of skills. "
            "Do NOT mention HR logistics or behavioral/leadership topics."
        ),
    }

    _RUBRIC_TEXT = {
        "hr_specialist": """HR Screening Rubric (1-10):
  9-10 Superior  : Enthusiastic, researched company, values-aligned, clear career goals, professional.
  6-8  Satisfactory: Meets basics, professional, understands the role.
  3-5  Needs work : Vague, limited prep, unclear motivation.
  1-2  Unsatisfactory: Unprepared, unprofessional, unrealistic expectations.""",

        "hiring_manager": """Behavioral Round Rubric — STAR Method (1-10):
  9-10 Superior  : Concrete STAR examples, demonstrates empathy/resilience/proactiveness, measurable results.
  6-8  Satisfactory: Relevant examples with most STAR elements, basic problem-solving shown.
  3-5  Needs work : Vague, missing STAR structure, only partially relevant.
  1-2  Unsatisfactory: No real examples, blames others, no self-awareness.""",

        "technical_expert": """Technical Round Rubric (1-10):
  9-10 Superior  : Deep understanding, excellent solutions, clear trade-off reasoning, edge-case awareness.
  6-8  Satisfactory: Core concepts understood, applies knowledge with minor gaps.
  3-5  Needs work : Surface-level, cannot explain 'why', some factual errors.
  1-2  Unsatisfactory: Little or no knowledge of fundamentals, incorrect/irrelevant answers.""",
    }

    def _extract_json(self, raw: str) -> dict:
        """
        Parse JSON from a raw LLM response.
        Claude sometimes wraps the JSON in markdown fences (```json ... ```).
        This method strips the fences before parsing.
        """
        import re
        text = raw.strip()

        # Strip ```json ... ``` or ``` ... ``` fences
        fence_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
        if fence_match:
            text = fence_match.group(1).strip()

        # Find the outermost JSON object in case there's preamble text
        obj_start = text.find("{")
        obj_end   = text.rfind("}")
        if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
            text = text[obj_start : obj_end + 1]

        return json.loads(text)

    def _compute_weighted_score(self, scores: dict, mode: str, active_agents: list) -> float:
        """
        Compute the overall score using mode-appropriate weights.

        Full panel: Technical 40% + Behavioral 40% + HR 20%
        Single-round modes: 100% weight on that round's score.
        """
        if mode == "full":
            weights = self._ROUND_WEIGHTS
        else:
            # Single-round: weight is 1.0 for the only conducted agent
            weights = {agent: 1.0 for agent in active_agents}

        total_weight = 0.0
        weighted_sum = 0.0
        for agent in active_agents:
            if agent in scores and isinstance(scores[agent], dict):
                agent_score = scores[agent].get("overall", 0)
                w = weights.get(agent, 1.0 / len(active_agents))
                weighted_sum += agent_score * w
                total_weight  += w

        if total_weight == 0:
            return 5.0
        return round(weighted_sum / total_weight, 1)

    def _generate_report(self, state: InterviewState) -> dict:
        """
        Generate a mode-aware, rubric-grounded feedback report using Claude.

        The prompt includes the exact scoring rubric for each conducted round
        so Claude's qualitative feedback aligns with the numeric scores.
        Weighted overall score: Technical 40%, Behavioral 40%, HR 20% (full mode).
        """
        mode          = state.get("mode", "full")
        scores        = state.get("scores", {})
        history       = state["conversation_history"]
        failed_agents = state.get("failed_agents", [])

        active_agents = self._MODE_AGENTS.get(mode, self._MODE_AGENTS["full"])
        mode_focus    = self._MODE_FOCUS.get(mode, self._MODE_FOCUS["full"])

        # Pre-compute the weighted overall score from the automated evaluators
        weighted_overall = self._compute_weighted_score(scores, mode, active_agents)

        # Build rubric context for each conducted round
        rubric_section = "\n\n".join(
            self._RUBRIC_TEXT[agent]
            for agent in active_agents
            if agent in self._RUBRIC_TEXT
        )

        # Build transcript (skip system messages)
        transcript_lines = []
        for msg in history:
            if msg["role"] == "system":
                continue
            role_label = (msg.get("agent") or "CANDIDATE").upper()
            transcript_lines.append(f"{role_label}: {msg['content']}")
        transcript = "\n\n".join(transcript_lines)

        # Build round_breakdown schema for only the conducted agents
        breakdown_schema = "\n".join(
            f'    "{agent}": {{"score": <1-10 using the rubric above>, "summary": "<2 sentences>", "highlights": ["<specific point from transcript>"]}}'
            for agent in active_agents
        )

        scores_text = json.dumps(
            {k: v for k, v in scores.items() if k in active_agents},
            indent=2
        ) or "No scores recorded."

        report_prompt = f"""Analyse this interview and generate a detailed, rubric-grounded feedback report.

=== SESSION CONTEXT ===
{mode_focus}
Automated weighted overall score (use as reference): {weighted_overall}/10

=== SCORING RUBRICS ===
{rubric_section}

=== INTERVIEW TRANSCRIPT ===
{transcript[:6000]}

=== AUTOMATED ROUND SCORES ===
{scores_text}

=== FAILED/SKIPPED ROUNDS ===
{failed_agents or 'None'}

Generate a JSON feedback report with EXACTLY this structure:
{{
  "overall_score": {weighted_overall},
  "hire_recommendation": "strong_yes" | "yes" | "borderline" | "no",
  "recommendation_reason": "<2-sentence summary citing specific moments from the transcript>",
  "round_breakdown": {{
{breakdown_schema}
  }},
  "top_strengths": [
    "<specific strength observed in the transcript, referencing what was said>",
    "<strength>",
    "<strength>"
  ],
  "improvement_areas": [
    {{
      "area": "<skill or behaviour that needs improvement — relevant only to {mode} interview>",
      "observation": "<what the candidate actually said or did, quoting briefly if helpful>",
      "tip": "<concrete, actionable advice tailored to {mode} interview preparation>",
      "example_better_answer": "<a concise example of how to answer more effectively>"
    }}
  ],
  "communication_score": <1-10, based on transcript clarity and structure>,
  "technical_score": {"<1-10 based on Technical round>" if "technical_expert" in active_agents else "null"},
  "leadership_score": {"<1-10 based on Behavioral round>" if "hiring_manager" in active_agents else "null"},
  "next_steps": [
    "<specific, actionable step for improving {mode} interview performance>",
    "<step>",
    "<step>"
  ]
}}

Critical rules:
- overall_score MUST be {weighted_overall} (already computed with correct weights)
- improvement_areas must have exactly 3 items, all relevant to a {mode} interview
- top_strengths must have exactly 3 items grounded in the actual transcript
- Only include round_breakdown for: {active_agents}
- Do NOT suggest STAR framework tips unless hiring_manager round was conducted
- Do NOT suggest technical prep unless technical_expert round was conducted
- Return ONLY raw JSON — no markdown fences, no explanation text"""

        messages = [{"role": "user", "content": report_prompt}]

        # Bump token cap for this call — feedback JSON can easily exceed 1024 tokens
        original_max  = self.max_tokens
        self.max_tokens = max(self.max_tokens, 2048)
        try:
            raw = self._call_llm(
                system=self.system_prompt(state),
                messages=messages,
                hint="feedback_report",
            )
        finally:
            self.max_tokens = original_max

        try:
            result = self._extract_json(raw)
            # Always enforce the pre-computed weighted overall score
            result["overall_score"] = weighted_overall
            return result
        except Exception as parse_err:
            logger.warning("feedback_report_parse_failed", error=str(parse_err), raw=raw[:300])
            # Mode-relevant fallback — uses the real weighted score and mode-specific tips
            mode_tips = {
                "hr":   [
                    "Prepare a confident, structured 2-minute self-introduction",
                    "Research the company's mission, values, and recent news before the interview",
                    "Be direct about salary expectations and notice period — vagueness raises flags",
                ],
                "hm":   [
                    "Structure every behavioral answer using STAR (Situation → Task → Action → Result)",
                    "Prepare 3–5 strong real-world examples that cover leadership, conflict, and collaboration",
                    "Quantify your results — numbers and outcomes make answers memorable",
                ],
                "tech": [
                    "Practice explaining your thought process out loud as you solve problems",
                    "Study system design fundamentals: scalability, caching, databases, trade-offs",
                    "Review core concepts in the required skills listed in the job description",
                ],
                "full": [
                    "Practice STAR answers for behavioral questions with specific, quantified results",
                    "Deep-dive into the core technical skills listed in the job description",
                    "Prepare concise, honest answers about motivation, availability, and salary",
                ],
            }
            tips = mode_tips.get(mode, mode_tips["full"])

            return {
                "overall_score": weighted_overall,
                "hire_recommendation": "borderline",
                "recommendation_reason": (
                    "The detailed report could not be generated, but automated scores are shown above. "
                    "Review the improvement areas below to guide your preparation."
                ),
                "round_breakdown": {
                    agent: {
                        "score": scores.get(agent, {}).get("overall", "N/A"),
                        "summary": "See automated scores above.",
                        "highlights": [],
                    }
                    for agent in active_agents
                },
                "top_strengths": [
                    "Completed all questions in the interview",
                    "Engaged consistently throughout the session",
                    "Communicated responses to all questions asked",
                ],
                "improvement_areas": [
                    {"area": t, "observation": "Based on session scores.", "tip": t, "example_better_answer": ""}
                    for t in tips
                ],
                "communication_score": scores.get("hr_specialist", {}).get("clarity", 5) if "hr_specialist" in scores else 5,
                "technical_score":     scores.get("technical_expert", {}).get("overall") if "technical_expert" in active_agents else None,
                "leadership_score":    scores.get("hiring_manager",  {}).get("overall") if "hiring_manager"  in active_agents else None,
                "next_steps": tips,
            }

    def _run_round(self, state: InterviewState) -> dict:
        """Generate the feedback report and finalize the session."""
        logger.info("feedback_agent_start", session=state["session_id"])

        report = self._generate_report(state)

        history = append_message(
            state["conversation_history"],
            role="agent",
            content=f"Interview complete! Your overall score is {report.get('overall_score', 'N/A')}/10. "
                    f"Full feedback report has been generated.",
            agent=self.agent_name,
        )

        return {
            "conversation_history": history,
            "feedback_report": report,
            "status": "completed",
            "current_agent": "none",
        }

    def run(self, state: InterviewState) -> dict:
        """LangGraph node entry point. FeedbackAgent has no ask/wait split."""
        try:
            return self._run_round(state)
        except Exception as e:
            logger.exception("feedback_agent_error", error=str(e))
            result = self._build_failure_state(state, str(e))
            # Always mark the session as completed so the UI transitions to
            # the feedback screen even when report generation fails.
            result["status"] = "completed"
            result["current_agent"] = "none"
            return result
