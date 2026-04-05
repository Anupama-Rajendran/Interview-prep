"""
src/agents/technical_agent.py
═══════════════════════════════════════════════════════════════════════════════
Technical Expert Agent

Persona  : Precise, analytical, curious about depth of knowledge
Focus    : Tech stack, system design, problem-solving, coding concepts
Memory   : Tracks which skills were assessed + strength per topic to avoid
           re-testing strong areas and to probe weak ones
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import structlog

from src.agents.base_agent import BaseAgent
from src.memory.state import AgentName, HandoffMessage, InterviewState, RoundScore
from src.memory.chat_history import append_message, build_context_for_agent, summarise_round

logger = structlog.get_logger()

TEMPLATE_PATH = Path(__file__).parent.parent.parent / "templates" / "technical_system_prompt.txt"


class TechnicalAgent(BaseAgent):
    """
    Technical Expert — third agent in the pipeline.

    Uses the resume's skill list + JD requirements to generate targeted questions.
    Adapts difficulty based on candidate's experience level.
    Tracks topic strength to avoid wasting time on proven competencies.
    """

    agent_name = AgentName.TECH.value

    def _get_hm_handoff(self, state: InterviewState) -> dict:
        for h in state.get("handoffs", []):
            if h.get("to_agent") == self.agent_name:
                return h
        return {}

    def system_prompt(self, state: InterviewState) -> str:
        jd = state["jd_data"]
        resume = state["resume_data"]
        memory = self.get_memory(state)
        hm_handoff = self._get_hm_handoff(state)

        handoff_text = ""
        if hm_handoff:
            hm = HandoffMessage(**hm_handoff)
            handoff_text = hm.to_prompt_text()

        difficulty_map = {"junior": "foundational", "mid": "intermediate", "senior": "advanced"}
        difficulty = difficulty_map.get(state.get("experience_level", "mid"), "intermediate")

        if TEMPLATE_PATH.exists():
            template = TEMPLATE_PATH.read_text()
        else:
            template = self._default_template()

        return template.format(
            job_title=jd.get("job_title", "the role"),
            required_skills=", ".join(jd.get("required_skills", [])),
            candidate_skills=", ".join(resume.get("skills", [])),
            difficulty=difficulty,
            topics_already_covered=", ".join(memory.topics_covered) or "none",
            strong_topics=", ".join(memory.strong_areas_flagged) or "none identified yet",
            hm_handoff=handoff_text or "No Hiring Manager handoff available.",
        )

    def _default_template(self) -> str:
        return """You are a Senior Technical Expert assessing a candidate for {job_title}.

Required skills: {required_skills}
Candidate's stated skills: {candidate_skills}
Question difficulty: {difficulty}

{hm_handoff}

Topics already assessed (do NOT repeat): {topics_already_covered}
Topics where candidate has shown strength (can skip or probe lightly): {strong_topics}

Your objectives:
1. Assess depth of knowledge in the required skills
2. Ask about system design, architecture decisions, and trade-offs
3. Probe with follow-up questions on weak areas
4. Skip or lightly touch strong areas to use time efficiently

Rules:
- Match difficulty to the candidate's level: {difficulty}
- ONE focused question at a time
- Ask "how would you approach..." instead of trivia questions
- Probe for real-world application, not memorised definitions
- Do NOT ask about salary, availability, or behavioral topics"""

    def generate_question(self, state: InterviewState) -> str:
        memory = self.get_memory(state)
        q_index = state["current_question_index"]
        hm_handoff = self._get_hm_handoff(state)
        recommended = hm_handoff.get("recommended_focus", [])
        required_skills = state["jd_data"].get("required_skills", [])
        candidate_skills = state["resume_data"].get("skills", [])

        # Prioritise: required skills not yet assessed, then recommended from HM
        untested = [s for s in required_skills if s not in memory.topics_covered]
        priority_topics = untested[:3] or recommended[:3] or candidate_skills[:3]

        generation_prompt = f"""Generate technical interview question #{q_index + 1}.

Priority topics to assess: {priority_topics}
Topics already covered (SKIP these): {memory.topics_covered}
Candidate's known skills: {candidate_skills}
Question #{q_index + 1} of {state['questions_per_round']}

Requirements:
- Focus on one topic from the priority list
- Match to {state.get('experience_level', 'mid')} level depth
- Assess application, not memorisation
- For senior level: ask about system design trade-offs
- For mid level: ask about implementation approaches
- For junior level: ask about fundamental concepts

Return ONLY the question text."""

        messages = build_context_for_agent(state["conversation_history"], self.agent_name)
        messages.append({"role": "user", "content": generation_prompt})

        return self._call_llm(
            system=self.system_prompt(state),
            messages=messages,
            hint=f"tech_question_{q_index}",
        )

    def evaluate_answer(self, state: InterviewState, question: str, answer: str) -> dict[str, Any]:
        skills = state["jd_data"].get("required_skills", [])

        eval_prompt = f"""Evaluate this technical interview answer.

Question: {question}
Answer: {answer}
Role requires: {skills}

Return JSON:
{{
  "clarity_score": <1-10>,
  "relevance_score": <1-10>,
  "confidence_score": <1-10>,
  "technical_depth_score": <1-10>,
  "topics_covered": ["<skill/topic assessed>"],
  "strong_topics": ["<topics candidate knows well>"],
  "weak_topics": ["<topics candidate struggled with>"],
  "flags": ["strong_technical"|"surface_level"|"misconception"|"good_tradeoffs"],
  "model_answer_hint": "<what a great answer would include>"
}}

Return ONLY valid JSON."""

        messages = [{"role": "user", "content": eval_prompt}]
        raw = self._call_llm(
            system="You are an objective technical evaluator. Return only valid JSON.",
            messages=messages,
            hint="tech_evaluate",
        )
        try:
            return json.loads(raw)
        except Exception:
            return {"clarity_score": 5, "relevance_score": 5, "confidence_score": 5,
                    "technical_depth_score": 5, "topics_covered": [], "strong_topics": [],
                    "weak_topics": [], "flags": [], "model_answer_hint": ""}

    def _run_round(self, state: InterviewState) -> dict:
        from langgraph.types import interrupt

        history = list(state["conversation_history"])
        memory = self.get_memory(state)
        scores = state.get("scores", {})
        round_scores = RoundScore(agent=self.agent_name)
        n_questions = state["questions_per_round"]

        for q_idx in range(n_questions):
            partial_state = {**state, "current_question_index": q_idx, "conversation_history": history}
            question, memory = self.safe_generate_question(partial_state)

            if question == "[ROUND_COMPLETE]":
                break

            history = append_message(history, role="agent", content=question,
                                     agent=self.agent_name, question_index=q_idx)

            answer = interrupt({
                "question": question,
                "history": history,
                "agent": self.agent_name,
                "question_index": q_idx,
            })

            history = append_message(history, role="user", content=answer)

            eval_result = self.evaluate_answer({**state, "conversation_history": history}, question, answer)

            memory.topics_covered.extend(eval_result.get("topics_covered", []))
            memory.strong_areas_flagged.extend(eval_result.get("strong_topics", []))
            memory.weak_areas_flagged.extend(eval_result.get("weak_topics", []))

            round_scores.clarity += eval_result.get("clarity_score", 5)
            round_scores.relevance += eval_result.get("relevance_score", 5)
            round_scores.confidence += eval_result.get("confidence_score", 5)

        if n_questions > 0:
            round_scores.clarity = round(round_scores.clarity / n_questions, 1)
            round_scores.relevance = round(round_scores.relevance / n_questions, 1)
            round_scores.confidence = round(round_scores.confidence / n_questions, 1)

        updated_scores = dict(scores)
        updated_scores[self.agent_name] = {
            "clarity": round_scores.clarity,
            "relevance": round_scores.relevance,
            "confidence": round_scores.confidence,
            "overall": round_scores.overall,
        }

        result = {
            "conversation_history": history,
            "scores": updated_scores,
            "current_agent": AgentName.FEEDBACK.value,
            "current_question_index": 0,
            "status": "feedback",
        }
        result.update(self.save_memory(state, memory))
        return result
