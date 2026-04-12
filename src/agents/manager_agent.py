"""
src/agents/manager_agent.py
═══════════════════════════════════════════════════════════════════════════════
Hiring Manager Agent

Persona  : Strategic, direct, focused on real-world impact
Focus    : Behavioral questions (STAR framework), career goals, leadership
Memory   : Reads HR handoff to skip already-covered logistics
Handoff  : Passes behavioral insights + weak areas to Technical Expert
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import structlog

from src.agents.base_agent import BaseAgent
from src.memory.state import AgentName, HandoffMessage, InterviewState, RoundScore, SessionStatus
from src.memory.chat_history import (
    append_message,
    build_context_for_agent,
    summarise_round,
)

logger = structlog.get_logger()

TEMPLATE_PATH = Path(__file__).parent.parent.parent / "templates" / "manager_system_prompt.txt"


class HiringManagerAgent(BaseAgent):
    """
    Hiring Manager — second agent in the pipeline.

    Receives the HR handoff and uses it to:
    - Skip logistics already covered
    - Probe areas the HR round flagged as weak
    - Ask behavioral questions using the STAR framework
    - Assess leadership, conflict resolution, and strategic thinking
    """

    agent_name = AgentName.MANAGER.value

    def _get_hr_handoff(self, state: InterviewState) -> dict:
        """Extract the HR → HM handoff message from state."""
        for handoff in state.get("handoffs", []):
            if handoff.get("to_agent") == self.agent_name:
                return handoff
        return {}

    def system_prompt(self, state: InterviewState) -> str:
        jd = state["jd_data"]
        memory = self.get_memory(state)
        hr_handoff = self._get_hr_handoff(state)

        handoff_text = ""
        if hr_handoff:
            hm = HandoffMessage(**hr_handoff)
            handoff_text = hm.to_prompt_text()

        if TEMPLATE_PATH.exists():
            template = TEMPLATE_PATH.read_text()
        else:
            template = self._default_template()

        return template.format(
            job_title=jd.get("job_title", "the role"),
            responsibilities="; ".join(jd.get("responsibilities", [])),
            hr_handoff=handoff_text or "No HR handoff available.",
            topics_already_covered=", ".join(memory.topics_covered) or "none",
            experience_level=state.get("experience_level", "mid"),
        )

    def _default_template(self) -> str:
        return """You are the Hiring Manager conducting the behavioral round for {job_title}.

Role responsibilities: {responsibilities}

{hr_handoff}

Topics already covered (DO NOT repeat): {topics_already_covered}
Candidate experience level: {experience_level}

Your objectives:
1. Ask behavioral questions using the STAR framework (Situation, Task, Action, Result)
2. Assess leadership, team collaboration, and conflict resolution
3. Evaluate alignment with role responsibilities
4. Probe any weak areas flagged by HR

Rules:
- Reference the candidate's background from the HR handoff naturally
- Push for specific examples ("Can you tell me about a time when...")
- Ask ONE question at a time
- If an answer is vague, ask ONE follow-up for specifics
- Do NOT ask about salary, availability, or tech stack specifics"""

    def generate_question(self, state: InterviewState) -> str:
        memory = self.get_memory(state)
        q_index = state["current_question_index"]
        hr_handoff = self._get_hr_handoff(state)

        recommended_focus = hr_handoff.get("recommended_focus", ["leadership", "teamwork"])
        weak_areas = hr_handoff.get("flags", [])

        jd           = state["jd_data"]
        company_name = jd.get("company_name", "").strip()
        ctx          = jd.get("company_context", {})
        culture      = ", ".join(ctx.get("culture_hints", [])) if ctx else ""

        # Company-specific instruction for HM round
        company_instruction = ""
        if company_name:
            company_asked = any(
                company_name.lower() in q.lower()
                for q in memory.questions_asked
            )
            if not company_asked:
                culture_hint = f" Culture signals: {culture}." if culture else ""
                company_instruction = (
                    f"\n*** COMPANY QUESTION REQUIRED ***\n"
                    f"This candidate is interviewing at {company_name}.{culture_hint}\n"
                    f"Question #{q_index + 1} MUST connect to {company_name} — for example:\n"
                    f"- Tell me about a time your values aligned with a company's mission "
                    f"the way {company_name}'s mission resonates with you.\n"
                    f"- How does your leadership style fit {company_name}'s culture?\n"
                    f"*** END COMPANY QUESTION REQUIRED ***\n"
                )

        generation_prompt = f"""Generate behavioral question #{q_index + 1} for the Hiring Manager round.

Recommended focus areas from HR: {recommended_focus}
Weak areas to probe: {[f for f in weak_areas if 'weak' in str(f)]}
Questions already asked: {memory.questions_asked or ['none']}
Topics covered: {memory.topics_covered or ['none']}
{company_instruction}
Requirements:
- Use STAR framework framing ("Tell me about a time when...")
- Target one of the recommended focus areas not yet covered
- Question #{q_index + 1} of {state['questions_per_round']}
- Do NOT repeat any previously asked question

Return ONLY the question text."""

        messages = build_context_for_agent(state["conversation_history"], self.agent_name)
        messages.append({"role": "user", "content": generation_prompt})

        return self._call_llm(
            system=self.system_prompt(state),
            messages=messages,
            hint=f"hm_question_{q_index}",
        )

    def evaluate_answer(self, state: InterviewState, question: str, answer: str) -> dict[str, Any]:
        eval_prompt = f"""Evaluate this behavioral interview answer using the rubric below.

Question: {question}
Answer: {answer}

BEHAVIORAL ROUND RUBRIC — STAR Method (score 1-10):
- 9-10 (Superior): Concrete, specific STAR example (clear Situation, Task, Action, Result).
  Demonstrates empathy, resilience, and proactiveness. Result is measurable or clearly stated.
- 6-8 (Satisfactory): Understands the question, provides a relevant example with most STAR elements.
  Shows basic problem-solving and teamwork awareness.
- 3-5 (Needs improvement): Answer is vague, misses STAR structure, or the example is only partially relevant.
- 1-2 (Unsatisfactory): Cannot provide a real example, blames others, shows no self-awareness,
  fails to demonstrate empathy or teamwork.

Focus areas: STAR completeness, stress management, collaboration, conflict resolution,
ownership of outcomes, empathy, resilience.

Return JSON:
{{
  "clarity_score": <1-10 per rubric>,
  "relevance_score": <1-10, relevance to question and role>,
  "confidence_score": <1-10, delivery and ownership>,
  "star_completeness": <1-10, how fully STAR structure was used>,
  "topics_covered": ["<behavioral topic>"],
  "leadership_signals": ["<positive or negative signal>"],
  "flags": ["strong_leader"|"vague_answer"|"no_ownership"|"good_results"|"shows_empathy"|"blames_others"],
  "improvement_tip": "<one actionable tip for better STAR answers>"
}}

Return ONLY valid JSON."""

        messages = [{"role": "user", "content": eval_prompt}]
        raw = self._call_llm(
            system="You are an objective behavioral interview evaluator. Return only valid JSON.",
            messages=messages,
            hint="hm_evaluate",
        )
        try:
            return self._extract_json(raw)
        except Exception:
            logger.warning("hm_eval_parse_failed", raw=raw[:100])
            return {"clarity_score": 5, "relevance_score": 5, "confidence_score": 5,
                    "topics_covered": [], "flags": [], "improvement_tip": ""}

    def _build_handoff(self, state: InterviewState) -> HandoffMessage:
        memory = self.get_memory(state)
        summary = summarise_round(state["conversation_history"], self.agent_name)
        recommended_focus = []
        if memory.weak_areas_flagged:
            recommended_focus += [f"technical_depth_on_{a}" for a in memory.weak_areas_flagged[:2]]
        recommended_focus += state["jd_data"].get("required_skills", [])[:3]

        return HandoffMessage(
            from_agent=self.agent_name,
            to_agent=AgentName.TECH.value,
            summary=summary[:500],
            flags=memory.strong_areas_flagged + memory.weak_areas_flagged,
            topics_covered=memory.topics_covered,
            recommended_focus=recommended_focus,
            candidate_preferences=memory.candidate_preferences,
        )

    def run_ask(self, state: InterviewState) -> dict:
        """Generate the next HM question and commit it to the graph checkpoint."""
        memory = self.get_memory(state)
        q_idx = len(memory.questions_asked)

        partial_state = {
            **state,
            **self.save_memory(state, memory),
            "current_question_index": q_idx,
        }
        question, memory = self.safe_generate_question(partial_state)

        history = append_message(
            state["conversation_history"],
            role="agent",
            content=question,
            agent=self.agent_name,
            question_index=q_idx,
        )

        result = {
            "conversation_history": history,
            "current_question_index": q_idx,
            "current_agent": self.agent_name,
            "status": SessionStatus.HM_ROUND.value,
        }
        result.update(self.save_memory(state, memory))
        return result

    def run_wait(self, state: InterviewState) -> dict:
        """Pause for answer, evaluate, update memory/scores."""
        from langgraph.types import interrupt

        memory = self.get_memory(state)
        q_idx = state["current_question_index"]

        history = list(state["conversation_history"])
        agent_msgs = [
            m for m in history
            if m.get("role") == "agent" and m.get("agent") == self.agent_name
        ]
        question = agent_msgs[-1]["content"] if agent_msgs else ""

        answer = interrupt({"agent": self.agent_name, "question_index": q_idx})

        history = append_message(history, role="user", content=answer)

        eval_result = self.evaluate_answer(
            {**state, "conversation_history": history}, question, answer
        )

        memory.topics_covered.extend(eval_result.get("topics_covered", []))
        for flag in eval_result.get("flags", []):
            if "strong" in flag or "good" in flag:
                memory.strong_areas_flagged.append(flag)
            elif "vague" in flag or "no_" in flag:
                memory.weak_areas_flagged.append(flag)

        acc = dict(memory.score_accumulator)
        acc["clarity"]    = acc.get("clarity", 0.0)    + eval_result.get("clarity_score", 5)
        acc["relevance"]  = acc.get("relevance", 0.0)  + eval_result.get("relevance_score", 5)
        acc["confidence"] = acc.get("confidence", 0.0) + eval_result.get("confidence_score", 5)
        acc["count"]      = acc.get("count", 0) + 1
        memory.score_accumulator = acc

        result = {"conversation_history": history}
        result.update(self.save_memory(state, memory))

        n_questions = state["questions_per_round"]
        if len(memory.questions_asked) >= n_questions:
            n = acc["count"] or 1
            final_scores = {
                "clarity":    round(acc["clarity"]    / n, 1),
                "relevance":  round(acc["relevance"]  / n, 1),
                "confidence": round(acc["confidence"] / n, 1),
            }
            final_scores["overall"] = round(
                (final_scores["clarity"] + final_scores["relevance"] + final_scores["confidence"]) / 3, 1
            )

            updated_scores = dict(state.get("scores", {}))
            updated_scores[self.agent_name] = final_scores

            handoff = self._build_handoff(
                {**state, "conversation_history": history, "scores": updated_scores}
            )
            handoffs = list(state.get("handoffs", [])) + [vars(handoff)]

            result.update({
                "handoffs": handoffs,
                "scores": updated_scores,
                "current_agent": AgentName.TECH.value,
                "current_question_index": 0,
                "status": SessionStatus.TECH_ROUND.value,
            })

        return result
