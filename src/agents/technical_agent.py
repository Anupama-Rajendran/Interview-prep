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
from src.memory.state import AgentName, HandoffMessage, InterviewState, RoundScore, SessionStatus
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

        # Optional tech stack hints from web search enrichment
        ctx = jd.get("company_context", {})
        tech_context_text = ""
        if ctx.get("tech_stack_hints"):
            extra = ", ".join(ctx["tech_stack_hints"])
            tech_context_text = (
                f"\nAdditional tech stack observed in company research: {extra}\n"
                "Prioritise these when choosing which skills to probe."
            )

        return template.format(
            job_title=jd.get("job_title", "the role"),
            required_skills=", ".join(jd.get("required_skills", [])),
            candidate_skills=", ".join(resume.get("skills", [])),
            difficulty=difficulty,
            topics_already_covered=", ".join(memory.topics_covered) or "none",
            strong_topics=", ".join(memory.strong_areas_flagged) or "none identified yet",
            hm_handoff=handoff_text or "No Hiring Manager handoff available.",
        ) + tech_context_text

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

        jd               = state["jd_data"]
        required_skills  = jd.get("required_skills", [])
        candidate_skills = state["resume_data"].get("skills", [])
        company_name     = jd.get("company_name", "").strip()
        ctx              = jd.get("company_context", {})
        tech_hints       = ctx.get("tech_stack_hints", []) if ctx else []

        # Prioritise: required skills not yet assessed, then recommended from HM
        untested = [s for s in required_skills if s not in memory.topics_covered]
        # Include company-specific tech stack hints in priority topics
        company_tech = [t for t in tech_hints if t not in memory.topics_covered][:2]
        priority_topics = untested[:3] or recommended[:3] or candidate_skills[:3]
        if company_tech:
            priority_topics = list(dict.fromkeys(company_tech + priority_topics))[:3]

        # Company-specific instruction for Tech round
        company_instruction = ""
        if company_name:
            company_asked = any(
                company_name.lower() in q.lower()
                for q in memory.questions_asked
            )
            if not company_asked and tech_hints:
                company_instruction = (
                    f"\nIMPORTANT: The candidate is interviewing at {company_name}. "
                    f"Known tech stack at {company_name}: {tech_hints[:5]}. "
                    f"Prefer asking about technologies {company_name} is known to use."
                )

        generation_prompt = f"""Generate technical interview question #{q_index + 1}.

Priority topics to assess: {priority_topics}
Topics already covered (SKIP these): {memory.topics_covered}
Candidate's known skills: {candidate_skills}
Question #{q_index + 1} of {state['questions_per_round']}
{company_instruction}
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
        experience = state.get("experience_level", "mid")

        eval_prompt = f"""Evaluate this technical interview answer using the rubric below.

Question: {question}
Answer: {answer}
Role requires: {skills}
Candidate level: {experience}

TECHNICAL ROUND RUBRIC (score 1-10):
- 9-10 (Superior): Demonstrates deep understanding. Proposes excellent solutions with clear trade-off
  reasoning. Answer is concise, accurate, and shows real-world application. Proactively considers
  edge cases, performance, or scalability.
- 6-8 (Satisfactory): Understands core concepts. Can apply knowledge with some guidance.
  Answer is mostly correct with minor gaps. Shows awareness of trade-offs.
- 3-5 (Needs improvement): Surface-level knowledge only. Cannot explain the "why" behind choices.
  Answer has factual errors or misses key aspects of the question.
- 1-2 (Unsatisfactory): Little or no knowledge of fundamental concepts relevant to the role.
  Cannot apply theory to practice. Answer is incorrect or irrelevant.

Calibrate for experience level ({experience}): juniors assessed on fundamentals,
mid-level on implementation, seniors on architecture and design decisions.

Return JSON:
{{
  "clarity_score": <1-10, answer clarity and structure>,
  "relevance_score": <1-10, accuracy and fit to question>,
  "confidence_score": <1-10, depth and command of subject>,
  "technical_depth_score": <1-10 per rubric above>,
  "topics_covered": ["<skill/topic assessed>"],
  "strong_topics": ["<topics candidate clearly knows well>"],
  "weak_topics": ["<topics candidate struggled with or got wrong>"],
  "flags": ["strong_technical"|"surface_level"|"misconception"|"good_tradeoffs"|"good_depth"|"needs_improvement"],
  "model_answer_hint": "<key points a strong answer would have included>"
}}

Return ONLY valid JSON."""

        messages = [{"role": "user", "content": eval_prompt}]
        raw = self._call_llm(
            system="You are an objective technical evaluator. Return only valid JSON.",
            messages=messages,
            hint="tech_evaluate",
        )
        try:
            return self._extract_json(raw)
        except Exception:
            logger.warning("tech_eval_parse_failed", raw=raw[:100])
            return {"clarity_score": 5, "relevance_score": 5, "confidence_score": 5,
                    "technical_depth_score": 5, "topics_covered": [], "strong_topics": [],
                    "weak_topics": [], "flags": [], "model_answer_hint": ""}

    def run_ask(self, state: InterviewState) -> dict:
        """Generate the next technical question and commit it to the graph checkpoint."""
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
            "status": SessionStatus.TECH_ROUND.value,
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
        memory.strong_areas_flagged.extend(eval_result.get("strong_topics", []))
        memory.weak_areas_flagged.extend(eval_result.get("weak_topics", []))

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

            result.update({
                "scores": updated_scores,
                "current_agent": AgentName.FEEDBACK.value,
                "current_question_index": 0,
                "status": SessionStatus.FEEDBACK.value,
            })

        return result
