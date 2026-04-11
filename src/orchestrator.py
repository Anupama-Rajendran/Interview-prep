"""
src/orchestrator.py
═══════════════════════════════════════════════════════════════════════════════
Orchestrator — public API consumed by app.py (Streamlit).

Responsibilities:
1. Create new interview sessions with a unique session ID
2. Resume sessions from checkpoints after failure
3. Submit user answers and advance the graph one step
4. Return the current state to the frontend for rendering

This is the ONLY module app.py should import. It abstracts all LangGraph
internals behind a clean, simple interface.
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Optional

import structlog
from ulid import ULID

from langgraph.types import Command

from src.memory.state import InterviewState, SessionStatus, AgentName
from src.memory.chat_history import append_message
from src.orchestration.graph import create_graph

logger = structlog.get_logger()

# Single graph instance (thread-safe — LangGraph handles concurrent sessions via thread_id)
_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = create_graph()
    return _graph


def _apply_pending_interrupt(state: InterviewState, config: dict) -> InterviewState:
    """
    With the ask/wait node architecture, node_ask commits the question to the
    checkpoint BEFORE node_wait calls interrupt(). So the question is already
    in `state["conversation_history"]` when invoke() returns.

    This function is kept as a safety net: it reads the interrupt value to
    sync current_agent and current_question_index in case they differ.
    """
    graph = _get_graph()
    try:
        snapshot = graph.get_state(config)
        for task in (snapshot.tasks or []):
            for intr in (task.interrupts or []):
                val = intr.value
                if isinstance(val, dict):
                    state = dict(state)
                    if "agent" in val:
                        state["current_agent"] = val["agent"]
                    if "question_index" in val:
                        state["current_question_index"] = val["question_index"]
                    return state
    except Exception as e:
        logger.warning("interrupt_extraction_failed", error=str(e))
    return state


# ── Session creation ───────────────────────────────────────────────────────────

def create_session(
    job_title: str,
    experience_level: str,
    skills: list[str],
    mode: str = "full",
    questions_per_round: int = 3,
    resume_path: str = "",
    jd_path: str = "",
    company_name: str = "",
) -> tuple[str, InterviewState]:
    """
    Create a new interview session and run until the first question is ready.

    Returns:
        (session_id, state) — session_id needed for all future calls
    """
    session_id = str(ULID())
    logger.info("session_created", session_id=session_id, mode=mode)

    initial_state: InterviewState = {
        # Identity
        "session_id": session_id,
        "status": SessionStatus.INITIALIZED.value,
        "created_at": datetime.utcnow().isoformat(),
        "mode": mode,

        # Inputs (parser will fill these from files if provided)
        "resume_path": resume_path,
        "jd_path": jd_path,
        "job_title": job_title,
        "resume_data": {"skills": skills, "experience_years": 0, "raw_text": "", "previous_roles": []},
        "jd_data": {"job_title": job_title, "company_name": company_name, "required_skills": skills, "responsibilities": [], "raw_text": ""},
        "experience_level": experience_level,
        "questions_per_round": questions_per_round,

        # Conversation
        "conversation_history": [],
        "handoffs": [],

        # Memory (empty for each agent)
        "agent_memories": {
            AgentName.HR.value:       {},
            AgentName.MANAGER.value:  {},
            AgentName.TECH.value:     {},
            AgentName.FEEDBACK.value: {},
        },

        # Scores
        "scores": {},

        # Orchestration control
        "current_agent": AgentName.HR.value,
        "current_question_index": 0,
        "retry_count": 0,
        "failed_agents": [],
        "error_log": [],

        # Output
        "feedback_report": None,
    }

    # Invoke graph — runs parse_documents + first agent question
    config = {"configurable": {"thread_id": session_id}}
    graph = _get_graph()

    try:
        state = graph.invoke(initial_state, config=config)
        state = _apply_pending_interrupt(state, config)
        logger.info("session_first_run_complete", session_id=session_id, status=state["status"])
        return session_id, state
    except Exception as e:
        logger.exception("session_creation_failed", error=str(e))
        raise


# ── Answer submission ──────────────────────────────────────────────────────────

def submit_answer(session_id: str, answer: str) -> InterviewState:
    """
    Submit a user's answer and advance the interview graph.

    LangGraph resumes from the last checkpoint automatically.
    The answer is injected into the state's conversation_history,
    then the graph continues from the current node.

    Returns the updated state (containing the next question if any,
    or the feedback report if the interview is complete).
    """
    graph = _get_graph()
    config = {"configurable": {"thread_id": session_id}}

    # Load current checkpoint
    current_state = graph.get_state(config).values

    if not current_state:
        raise ValueError(f"Session {session_id} not found. Cannot submit answer.")

    if current_state.get("status") == SessionStatus.COMPLETED.value:
        logger.warning("answer_submitted_to_completed_session", session_id=session_id)
        return current_state

    # Resume graph from the interrupt point, passing the answer as the resume value
    try:
        new_state = graph.invoke(Command(resume=answer.strip()), config=config)
        new_state = _apply_pending_interrupt(new_state, config)
        logger.info("answer_processed", session_id=session_id, status=new_state.get("status"))
        return new_state
    except Exception as e:
        logger.exception("answer_submission_failed", session_id=session_id, error=str(e))
        raise


# ── Session inspection ─────────────────────────────────────────────────────────

def get_session_state(session_id: str) -> Optional[InterviewState]:
    """
    Load the current state from checkpoint. Used to restore a session
    after a page refresh or application restart.
    """
    graph = _get_graph()
    config = {"configurable": {"thread_id": session_id}}
    snapshot = graph.get_state(config)
    if snapshot and snapshot.values:
        return snapshot.values
    return None


def list_active_sessions() -> list[str]:
    """
    Return all session IDs that have checkpoints.
    Useful for an admin view or test runner.
    """
    graph = _get_graph()
    # LangGraph checkpointer exposes list() on the checkpointer
    try:
        checkpointer = graph.checkpointer
        return [c.config["configurable"]["thread_id"] for c in checkpointer.list(None)]
    except Exception:
        return []


def get_current_question(state: InterviewState) -> Optional[str]:
    """
    Extract the most recent agent question from conversation history.
    Used by the frontend to display the current question.
    """
    history = state.get("conversation_history", [])
    agent_msgs = [m for m in history if m["role"] == "agent"]
    if agent_msgs:
        return agent_msgs[-1]["content"]
    return None


def is_complete(state: InterviewState) -> bool:
    return state.get("status") == SessionStatus.COMPLETED.value
