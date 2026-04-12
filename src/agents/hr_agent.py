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
    AgentName, HandoffMessage, InterviewState, RoundScore, SessionStatus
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

        # Optional company context from web search enrichment
        ctx = jd.get("company_context", {})
        company_context_text = ""
        if ctx:
            summary       = ctx.get("summary", "")
            culture       = ", ".join(ctx.get("culture_hints", []))
            company_context_text = (
                f"\nCompany context (from web research):\n"
                f"  Summary  : {summary[:300]}\n"
                f"  Culture  : {culture or 'not found'}\n"
                "Use this to ask company-specific questions about culture fit and motivation."
            )

        return template.format(
            job_title=jd.get("job_title", "the role"),
            required_skills=", ".join(jd.get("required_skills", [])),
            candidate_skills=", ".join(resume.get("skills", [])),
            experience_years=resume.get("experience_years", "unknown"),
            topics_already_covered=covered,
            recorded_preferences=preferences,
        ) + company_context_text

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

        jd           = state["jd_data"]
        company_name = jd.get("company_name", "").strip()
        ctx          = jd.get("company_context", {})
        culture      = ", ".join(ctx.get("culture_hints", [])) if ctx else ""

        # Build company-specific instruction when a company name is provided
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
                    f"Your question #{q_index + 1} MUST specifically ask about "
                    f"{company_name} — for example:\n"
                    f"- What do you know about {company_name} and why do you want to work here?\n"
                    f"- What excites you about {company_name}'s mission or products?\n"
                    f"- How does {company_name}'s work align with your career goals?\n"
                    f"Do NOT ask about availability, salary, or background for this question.\n"
                    f"*** END COMPANY QUESTION REQUIRED ***\n"
                )

        generation_prompt = f"""You are the HR Specialist. Generate question #{q_index + 1}.

Topics already covered: {memory.topics_covered or ['none']}
Questions already asked: {memory.questions_asked or ['none']}
Candidate preferences recorded: {memory.candidate_preferences or {}}
{company_instruction}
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
        """Score the answer against the HR screening rubric and extract key information."""
        eval_prompt = f"""Evaluate this HR screening answer using the rubric below.

Question: {question}
Answer: {answer}

HR SCREENING RUBRIC (score 1-10):
- 9-10 (Superior): Highly enthusiastic, clearly researched the company, aligns with stated values,
  has clear career goals, articulate and professional, salary/availability realistic and stated confidently.
- 6-8 (Satisfactory): Meets basic requirements, professional demeanour, understands the role,
  can express motivation even if surface-level.
- 3-5 (Needs improvement): Vague answers, limited company knowledge, unclear goals.
- 1-2 (Unsatisfactory): Unprepared, unprofessional, salary expectation far out of range,
  cannot explain why they applied, evasive.

Focus areas: communication clarity, enthusiasm, cultural alignment, professionalism,
logistics fit (availability, remote preference, notice period).

Return a JSON object with these fields:
{{
  "clarity_score": <1-10 per rubric>,
  "relevance_score": <1-10, how well the answer addressed the question>,
  "confidence_score": <1-10, delivery confidence and professionalism>,
  "topics_covered": ["<topic1>", "<topic2>"],
  "preferences_extracted": {{"salary": "<if mentioned>", "notice_period": "<if mentioned>", "remote": "<if mentioned>"}},
  "flags": ["strong_communicator"|"unclear"|"nervous"|"confident"|"enthusiastic"|"underprepared"],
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
            return self._extract_json(raw)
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

    # ── Ask/Wait split — fixes LangGraph re-run architectural issue ───────────
    #
    # LangGraph re-runs the ENTIRE node from scratch on Command(resume=value).
    # A single-node loop would regenerate questions on every resume.
    # Solution: split into two nodes:
    #   node_hr_ask  → generates ONE question, commits to checkpoint, returns
    #   node_hr_wait → interrupt() pauses graph; on resume, evaluates answer
    # The question is in committed state before the interrupt, so re-runs are
    # safe — the question is already in history when node_hr_wait re-executes.

    def run_ask(self, state: InterviewState) -> dict:
        """
        Generate the next HR question and commit it to the graph checkpoint.
        Called by node_hr_ask. No interrupt() here.
        """
        memory = self.get_memory(state)
        # Use len(questions_asked) as the authoritative 0-based question index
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
            "status": SessionStatus.HR_ROUND.value,
        }
        result.update(self.save_memory(state, memory))
        return result

    def run_wait(self, state: InterviewState) -> dict:
        """
        Pause the graph with interrupt(), collect user answer, evaluate it.
        Called by node_hr_wait. On LangGraph resume, interrupt() returns the
        answer immediately (no re-pause) and execution continues normally.
        """
        from langgraph.types import interrupt

        memory = self.get_memory(state)
        q_idx = state["current_question_index"]

        # Read the question that was committed to history by run_ask
        history = list(state["conversation_history"])
        agent_msgs = [
            m for m in history
            if m.get("role") == "agent" and m.get("agent") == self.agent_name
        ]
        question = agent_msgs[-1]["content"] if agent_msgs else ""

        # Pause here — the graph checkpointed the question above; safe to resume
        answer = interrupt({"agent": self.agent_name, "question_index": q_idx})

        # Append user answer
        history = append_message(history, role="user", content=answer)

        # Evaluate
        eval_result = self.evaluate_answer(
            {**state, "conversation_history": history}, question, answer
        )

        # Update memory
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

        # Accumulate scores across calls (persisted in memory so each resume
        # node sees the running total from all previous answered questions)
        acc = dict(memory.score_accumulator)
        acc["clarity"]    = acc.get("clarity", 0.0)    + eval_result.get("clarity_score", 5)
        acc["relevance"]  = acc.get("relevance", 0.0)  + eval_result.get("relevance_score", 5)
        acc["confidence"] = acc.get("confidence", 0.0) + eval_result.get("confidence_score", 5)
        acc["count"]      = acc.get("count", 0) + 1
        memory.score_accumulator = acc

        result = {"conversation_history": history}
        result.update(self.save_memory(state, memory))

        # Route signal: if we've answered as many questions as asked, round is done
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
                "current_agent": AgentName.MANAGER.value,
                "current_question_index": 0,
                "status": SessionStatus.HM_ROUND.value,
            })

        return result
