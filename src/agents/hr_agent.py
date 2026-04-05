"""
src/agents/hr_agent.py
═══════════════════════════════════════════════════════════════════════════════
HR Specialist Agent

Persona  : Professional, warm, process-oriented
Focus    : Availability, compensation, culture fit, work authorisation
Memory   : Remembers salary/location preferences so no other agent re-asks
Handoff  : Passes structured summary + recommended focus to Hiring Manager
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import structlog

from src.agents.base_agent import BaseAgent, AgentError
from src.memory.state import (
    AgentName, HandoffMessage, InterviewState, RoundScore
)
from src.memory.chat_history import (
    append_message,
    build_context_for_agent,
    summarise_round,
)

logger = structlog.get_logger()

TEMPLATE_PATH = Path(__file__).parent.parent.parent / "templates" / "hr_system_prompt.txt"


class HRAgent(BaseAgent):
    """
    HR Specialist — first agent in the interview pipeline.

    Responsibilities:
    - Screen candidate background against job requirements
    - Cover logistics (notice period, salary, remote preference)
    - Assess communication skills and culture fit
    - Produce a structured handoff for the Hiring Manager

    Memory rules:
    - Once salary is mentioned, store it and NEVER ask again
    - Track availability date so HM doesn't re-ask
    - Flag communication quality for downstream agents
    """

    agent_name = AgentName.HR.value

    def system_prompt(self, state: InterviewState) -> str:
        jd = state["jd_data"]
        resume = state["resume_data"]
        memory = self.get_memory(state)

        # Load template or use inline fallback
        if TEMPLATE_PATH.exists():
            template = TEMPLATE_PATH.read_text()
        else:
            template = self._default_template()

        covered = ", ".join(memory.topics_covered) if memory.topics_covered else "none yet"
        preferences = str(memory.candidate_preferences) if memory.candidate_preferences else "none recorded"

        return template.format(
            job_title=jd.get("job_title", "the role"),
            required_skills=", ".join(jd.get("required_skills", [])),
            candidate_skills=", ".join(resume.get("skills", [])),
            experience_years=resume.get("experience_years", "unknown"),
            topics_already_covered=covered,
            recorded_preferences=preferences,
        )

    def _default_template(self) -> str:
        return """You are a professional HR Specialist conducting the first round of an interview for {job_title}.

You have access to:
- Required skills for the role: {required_skills}
- Candidate's skills from resume: {candidate_skills}
- Candidate's experience: {experience_years} years
- Topics already covered (DO NOT repeat): {topics_already_covered}
- Candidate preferences on record: {recorded_preferences}

Your objectives in this round:
1. Screen for basic role fit (availability, location, authorisation)
2. Discuss compensation expectations (ask ONCE, then record and move on)
3. Assess culture fit and communication style
4. Set a professional, welcoming tone for the rest of the interview

Rules:
- Be warm but professional
- Ask ONE question at a time
- Never ask about topics already covered
- If the candidate mentions salary/notice period, acknowledge and move to the next topic
- Keep questions concise — avoid multi-part questions
- This is a SCREENING round, not a deep dive — leave technical topics for the Tech Expert"""

    def generate_question(self, state: InterviewState) -> str:
        """Generate the next HR question using Claude."""
        memory = self.get_memory(state)
        q_index = state["current_question_index"]

        # Build a prompt asking Claude to generate a question
        generation_prompt = f"""You are the HR Specialist. Generate question #{q_index + 1}.

Topics already covered: {memory.topics_covered or ['none']}
Questions already asked: {memory.questions_asked or ['none']}
Candidate preferences recorded: {memory.candidate_preferences or {}}

Generate ONE screening question that:
- Has NOT been asked before
- Does NOT repeat any covered topic
- Follows naturally from the conversation so far
- Is appropriate for question #{q_index + 1} of {state['questions_per_round']}

If this is question 1, start with a warm welcome and ask about their background.
If this is the last question ({state['questions_per_round']}), transition toward wrapping up.

Return ONLY the question text, nothing else."""

        messages = build_context_for_agent(state["conversation_history"], self.agent_name)
        messages.append({"role": "user", "content": generation_prompt})

        return self._call_llm(
            system=self.system_prompt(state),
            messages=messages,
            hint=f"hr_question_{q_index}",
        )

    def evaluate_answer(
        self, state: InterviewState, question: str, answer: str
    ) -> dict[str, Any]:
        """Score the answer and extract key information to store in memory."""
        eval_prompt = f"""Evaluate this candidate answer and extract key information.

Question: {question}
Answer: {answer}

Return a JSON object with these fields:
{{
  "clarity_score": <1-10>,
  "relevance_score": <1-10>,
  "confidence_score": <1-10>,
  "topics_covered": ["<topic1>", "<topic2>"],
  "preferences_extracted": {{"salary": "<if mentioned>", "notice_period": "<if mentioned>", "remote": "<if mentioned>"}},
  "flags": ["strong_communicator"|"unclear"|"nervous"|"confident"],
  "follow_up_needed": true|false
}}

Return ONLY valid JSON, no explanation."""

        messages = [{"role": "user", "content": eval_prompt}]
        raw = self._call_llm(
            system="You are an objective HR evaluator. Return only valid JSON.",
            messages=messages,
            hint="hr_evaluate",
        )

        try:
            import json
            return json.loads(raw)
        except Exception:
            logger.warning("hr_eval_parse_failed", raw=raw[:100])
            return {
                "clarity_score": 5,
                "relevance_score": 5,
                "confidence_score": 5,
                "topics_covered": [],
                "preferences_extracted": {},
                "flags": [],
                "follow_up_needed": False,
            }

    def _build_handoff(self, state: InterviewState) -> HandoffMessage:
        """Construct the structured handoff message for the Hiring Manager."""
        memory = self.get_memory(state)
        scores = state["scores"].get(self.agent_name, {})

        summary = summarise_round(state["conversation_history"], self.agent_name)

        flags = []
        if memory.strong_areas_flagged:
            flags += [f"strong: {t}" for t in memory.strong_areas_flagged]
        if memory.weak_areas_flagged:
            flags += [f"weak: {t}" for t in memory.weak_areas_flagged]

        recommended_focus = []
        if "unclear" in str(memory.weak_areas_flagged):
            recommended_focus.append("communication_clarity")
        recommended_focus.append("career_goals")
        recommended_focus.append("leadership_experience")

        return HandoffMessage(
            from_agent=self.agent_name,
            to_agent=AgentName.MANAGER.value,
            summary=summary[:500],
            flags=flags,
            topics_covered=memory.topics_covered,
            recommended_focus=recommended_focus,
            candidate_preferences=memory.candidate_preferences,
        )

    def _run_round(self, state: InterviewState) -> dict:
        """
        Full HR interview round.

        Flow:
        1. Ask `questions_per_round` questions
        2. After each question, interrupt() pauses the graph until the user answers
        3. After each answer: update memory, update scores
        4. After final question: build handoff message
        5. Return updated state slice
        """
        from langgraph.types import interrupt

        history = list(state["conversation_history"])
        memory = self.get_memory(state)
        scores = state.get("scores", {})
        round_scores = RoundScore(agent=self.agent_name)

        n_questions = state["questions_per_round"]

        for q_idx in range(n_questions):
            # ── Generate question ──────────────────────────────────────────
            partial_state = {**state, "current_question_index": q_idx, "conversation_history": history}
            question, memory = self.safe_generate_question(partial_state)

            if question == "[ROUND_COMPLETE]":
                break

            # ── Append question to history ─────────────────────────────────
            history = append_message(
                history,
                role="agent",
                content=question,
                agent=self.agent_name,
                question_index=q_idx,
            )

            # ── Pause graph and wait for user answer ───────────────────────
            # Pass history + agent info inside the interrupt value so the
            # orchestrator can surface them to the UI before the node returns.
            answer = interrupt({
                "question": question,
                "history": history,
                "agent": self.agent_name,
                "question_index": q_idx,
            })

            # ── Append user answer to history ──────────────────────────────
            history = append_message(history, role="user", content=answer)

            # ── Evaluate answer ────────────────────────────────────────────
            eval_result = self.evaluate_answer({**state, "conversation_history": history}, question, answer)

            # Update memory with extracted information
            memory.topics_covered.extend(eval_result.get("topics_covered", []))
            prefs = eval_result.get("preferences_extracted", {})
            for k, v in prefs.items():
                if v:
                    memory.candidate_preferences[k] = v
            for flag in eval_result.get("flags", []):
                if "strong" in flag:
                    memory.strong_areas_flagged.append(flag)
                elif flag in ("unclear", "nervous"):
                    memory.weak_areas_flagged.append(flag)

            # Accumulate scores
            round_scores.clarity += eval_result.get("clarity_score", 5)
            round_scores.relevance += eval_result.get("relevance_score", 5)
            round_scores.confidence += eval_result.get("confidence_score", 5)

        # Average the scores
        if n_questions > 0:
            round_scores.clarity = round(round_scores.clarity / n_questions, 1)
            round_scores.relevance = round(round_scores.relevance / n_questions, 1)
            round_scores.confidence = round(round_scores.confidence / n_questions, 1)

        # Build handoff
        handoff = self._build_handoff({**state, "conversation_history": history})
        handoffs = list(state.get("handoffs", []))
        handoffs.append(vars(handoff))

        # Update scores dict
        updated_scores = dict(scores)
        updated_scores[self.agent_name] = {
            "clarity": round_scores.clarity,
            "relevance": round_scores.relevance,
            "confidence": round_scores.confidence,
            "overall": round_scores.overall,
        }

        result = {
            "conversation_history": history,
            "handoffs": handoffs,
            "scores": updated_scores,
            "current_agent": AgentName.MANAGER.value,
            "current_question_index": 0,
            "status": "hm_round",
        }
        result.update(self.save_memory(state, memory))
        return result
