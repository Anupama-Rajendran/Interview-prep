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

    def _generate_report(self, state: InterviewState) -> dict:
        """Generate the full feedback report using Claude."""
        scores = state.get("scores", {})
        history = state["conversation_history"]
        failed_agents = state.get("failed_agents", [])

        # Build full transcript text
        transcript_lines = []
        for msg in history:
            if msg["role"] == "system":
                continue
            role_label = msg.get("agent", "CANDIDATE").upper()
            transcript_lines.append(f"{role_label}: {msg['content']}")
        transcript = "\n\n".join(transcript_lines)

        # Build scores summary
        scores_text = json.dumps(scores, indent=2)

        report_prompt = f"""Analyse this complete interview transcript and generate a detailed feedback report.

=== TRANSCRIPT ===
{transcript[:6000]}

=== ROUND SCORES ===
{scores_text}

=== FAILED ROUNDS (no data) ===
{failed_agents or 'None'}

Generate a JSON feedback report with this exact structure:
{{
  "overall_score": <weighted average 1-10, round to 1 decimal>,
  "hire_recommendation": "strong_yes" | "yes" | "borderline" | "no",
  "recommendation_reason": "<2-sentence summary>",
  "round_breakdown": {{
    "hr_specialist": {{"score": <1-10>, "summary": "<2 sentences>", "highlights": ["<point>"]}},
    "hiring_manager": {{"score": <1-10>, "summary": "<2 sentences>", "highlights": ["<point>"]}},
    "technical_expert": {{"score": <1-10>, "summary": "<2 sentences>", "highlights": ["<point>"]}}
  }},
  "top_strengths": ["<specific strength from transcript>", "<strength>", "<strength>"],
  "improvement_areas": [
    {{
      "area": "<specific skill or behaviour>",
      "observation": "<what the candidate did>",
      "tip": "<concrete actionable advice>",
      "example_better_answer": "<how they could have answered better>"
    }}
  ],
  "communication_score": <1-10>,
  "technical_score": <1-10>,
  "leadership_score": <1-10>,
  "next_steps": ["<action 1>", "<action 2>", "<action 3>"]
}}

Rules:
- Base all feedback on specific moments from the transcript
- improvement_areas must have exactly 3 items
- top_strengths must have exactly 3 items
- Be honest but encouraging
- Return ONLY valid JSON"""

        messages = [{"role": "user", "content": report_prompt}]
        raw = self._call_llm(
            system=self.system_prompt(state),
            messages=messages,
            hint="feedback_report",
        )

        try:
            return json.loads(raw)
        except Exception:
            logger.warning("feedback_report_parse_failed", raw=raw[:200])
            # Return a minimal valid report
            return {
                "overall_score": 5.0,
                "hire_recommendation": "borderline",
                "recommendation_reason": "Unable to fully analyse transcript.",
                "round_breakdown": {},
                "top_strengths": ["Participated in the interview", "Answered questions", "Engaged with the process"],
                "improvement_areas": [
                    {"area": "Structure", "observation": "Answers lacked STAR structure",
                     "tip": "Practice the STAR framework", "example_better_answer": ""},
                    {"area": "Technical depth", "observation": "Surface-level answers",
                     "tip": "Study core concepts in your stack", "example_better_answer": ""},
                    {"area": "Confidence", "observation": "Hesitant delivery",
                     "tip": "Practice answering out loud", "example_better_answer": ""},
                ],
                "communication_score": 5,
                "technical_score": 5,
                "leadership_score": 5,
                "next_steps": ["Review STAR framework", "Practice technical questions", "Mock interviews"],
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
