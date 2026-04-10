"""
src/orchestration/graph.py
═══════════════════════════════════════════════════════════════════════════════
LangGraph Orchestration Graph — the heart of the system.

This module:
1. Defines the state graph with ask/wait node pairs for each agent
2. Sets up conditional routing (mode-based, failure-based, round-completion)
3. Attaches the SQLite checkpointer for fault tolerance
4. Exposes `create_graph()` which returns a compiled, runnable graph

Ask/Wait architecture (fixes repeated-question bug):
─────────────────────────────────────────────────────
LangGraph re-runs a node from scratch when Command(resume=value) is sent.
A single-node question loop would regenerate questions on every resume.

Fix: split each agent into TWO nodes:
  node_<agent>_ask  → generates ONE question, commits to checkpoint, RETURNS
  node_<agent>_wait → calls interrupt(), resumes when user answers, evaluates

Because node_ask RETURNS (commits to checkpoint) BEFORE node_wait calls
interrupt(), the question is already in state when node_wait re-executes on
resume. No re-generation occurs.

Failure resilience:
- Each node wraps its agent in try/except — failures don't crash the graph
- Checkpointer saves state after EVERY node → resume from exact failure point
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
import sqlite3
from typing import Literal

import structlog
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver

from src.agents.hr_agent import HRAgent
from src.agents.manager_agent import HiringManagerAgent
from src.agents.technical_agent import TechnicalAgent
from src.agents.feedback_agent import FeedbackAgent
from src.memory.state import InterviewState, AgentName, SessionStatus
from src.tools.parser import parse_resume, parse_job_description
from src.tools.web_search import enrich_jd_with_company_context, is_search_available

logger = structlog.get_logger()

# Instantiate agents once (stateless — all state lives in InterviewState)
_hr_agent       = HRAgent()
_hm_agent       = HiringManagerAgent()
_tech_agent     = TechnicalAgent()
_feedback_agent = FeedbackAgent()


# ── Document parsing node ──────────────────────────────────────────────────────

def node_parse_documents(state: InterviewState) -> dict:
    """
    Parse resume and JD files from the data/ directory.
    If no file was uploaded (empty path) or parsing yields empty data,
    fall back to the job_title and skills the user typed in the setup form
    so agents always have role context even without uploaded documents.
    """
    logger.info("node_parse_documents", session=state["session_id"])

    # ── Parse resume ───────────────────────────────────────────────────────────
    try:
        resume_data = parse_resume(state.get("resume_path", ""))
    except Exception as e:
        logger.error("resume_parse_failed", error=str(e))
        resume_data = {"skills": [], "experience_years": 0, "raw_text": "", "parse_error": str(e)}

    if not resume_data.get("skills"):
        existing_skills = state.get("resume_data", {}).get("skills", [])
        if existing_skills:
            resume_data["skills"] = existing_skills
            logger.info("resume_skills_fallback_to_form_input", count=len(existing_skills))

    # ── Parse JD ───────────────────────────────────────────────────────────────
    try:
        jd_data = parse_job_description(state.get("jd_path", ""))
    except Exception as e:
        logger.error("jd_parse_failed", error=str(e))
        jd_data = {"job_title": "", "required_skills": [], "responsibilities": [], "raw_text": "", "parse_error": str(e)}

    if not jd_data.get("job_title"):
        fallback_title = state.get("job_title") or state.get("jd_data", {}).get("job_title", "")
        if fallback_title:
            jd_data["job_title"] = fallback_title
            logger.info("jd_title_fallback_to_form_input", title=fallback_title)

    if not jd_data.get("required_skills"):
        fallback_skills = state.get("jd_data", {}).get("required_skills", [])
        if fallback_skills:
            jd_data["required_skills"] = fallback_skills
            logger.info("jd_skills_fallback_to_form_input", count=len(fallback_skills))

    # ── Web search enrichment (optional — requires BRAVE_API_KEY) ─────────────
    # Adds company_context to jd_data so agents can ask company-specific
    # questions. Silently skipped if the key is absent or the search fails.
    if is_search_available():
        logger.info("enriching_jd_with_web_search")
        jd_data = enrich_jd_with_company_context(jd_data)
    else:
        logger.info("web_search_skipped", reason="BRAVE_API_KEY not set")

    return {
        "resume_data": resume_data,
        "jd_data": jd_data,
        "status": SessionStatus.HR_ROUND.value,
    }


# ── HR ask/wait nodes ──────────────────────────────────────────────────────────

def node_hr_ask(state: InterviewState) -> dict:
    """Generate next HR question and commit to checkpoint. No interrupt."""
    logger.info("node_hr_ask")
    try:
        return _hr_agent.run_ask(state)
    except GraphInterrupt:
        raise
    except Exception as e:
        logger.error("hr_ask_failed", error=str(e))
        return _hr_agent._build_failure_state(state, str(e))


def node_hr_wait(state: InterviewState) -> dict:
    """Interrupt for user answer, evaluate, update memory/scores."""
    logger.info("node_hr_wait")
    try:
        return _hr_agent.run_wait(state)
    except GraphInterrupt:
        raise
    except Exception as e:
        logger.error("hr_wait_failed", error=str(e))
        return _hr_agent._build_failure_state(state, str(e))


# ── HM ask/wait nodes ──────────────────────────────────────────────────────────

def node_hm_ask(state: InterviewState) -> dict:
    """Generate next HM question and commit to checkpoint."""
    logger.info("node_hm_ask")
    try:
        return _hm_agent.run_ask(state)
    except GraphInterrupt:
        raise
    except Exception as e:
        logger.error("hm_ask_failed", error=str(e))
        return _hm_agent._build_failure_state(state, str(e))


def node_hm_wait(state: InterviewState) -> dict:
    """Interrupt for user answer, evaluate."""
    logger.info("node_hm_wait")
    try:
        return _hm_agent.run_wait(state)
    except GraphInterrupt:
        raise
    except Exception as e:
        logger.error("hm_wait_failed", error=str(e))
        return _hm_agent._build_failure_state(state, str(e))


# ── Tech ask/wait nodes ────────────────────────────────────────────────────────

def node_tech_ask(state: InterviewState) -> dict:
    """Generate next technical question and commit to checkpoint."""
    logger.info("node_tech_ask")
    try:
        return _tech_agent.run_ask(state)
    except GraphInterrupt:
        raise
    except Exception as e:
        logger.error("tech_ask_failed", error=str(e))
        return _tech_agent._build_failure_state(state, str(e))


def node_tech_wait(state: InterviewState) -> dict:
    """Interrupt for user answer, evaluate."""
    logger.info("node_tech_wait")
    try:
        return _tech_agent.run_wait(state)
    except GraphInterrupt:
        raise
    except Exception as e:
        logger.error("tech_wait_failed", error=str(e))
        return _tech_agent._build_failure_state(state, str(e))


# ── Feedback node ──────────────────────────────────────────────────────────────

def node_feedback(state: InterviewState) -> dict:
    """Feedback Coach node — always runs, even if some rounds failed."""
    logger.info("node_feedback_start")
    return _feedback_agent.run(state)


# ── Error recovery node ────────────────────────────────────────────────────────

def node_error_recovery(state: InterviewState) -> dict:
    """Recovery node: reached when an agent fails. Routes to next live agent."""
    failed = state.get("failed_agents", [])
    logger.warning("error_recovery_node", failed_agents=failed)
    return {
        "status": SessionStatus.RECOVERING.value,
        "retry_count": 0,
    }


# ── Conditional routing ────────────────────────────────────────────────────────

def route_after_parse(state: InterviewState) -> str:
    """After parsing, route based on interview mode."""
    mode = state.get("mode", "full")
    if mode == "hm":
        return "hm_ask"
    if mode == "tech":
        return "tech_ask"
    return "hr_ask"  # "full" or "hr" mode starts with HR


def route_after_hr_wait(state: InterviewState) -> str:
    """
    After collecting an HR answer:
    - If more questions remain → hr_ask (next question)
    - If round complete → hm_ask (full mode) or feedback (hr-only mode)
    - If agent failed → error_recovery
    """
    if AgentName.HR.value in state.get("failed_agents", []):
        return "error_recovery"

    memory = _hr_agent.get_memory(state)
    n_questions = state.get("questions_per_round", 3)

    if len(memory.questions_asked) >= n_questions:
        mode = state.get("mode", "full")
        if mode == "hr":
            return "feedback"
        return "hm_ask"

    return "hr_ask"


def route_after_hm_wait(state: InterviewState) -> str:
    """
    After collecting an HM answer:
    - If more questions remain → hm_ask
    - If round complete → tech_ask (full) or feedback (hm-only)
    - If agent failed → error_recovery
    """
    if AgentName.MANAGER.value in state.get("failed_agents", []):
        return "error_recovery"

    memory = _hm_agent.get_memory(state)
    n_questions = state.get("questions_per_round", 3)

    if len(memory.questions_asked) >= n_questions:
        mode = state.get("mode", "full")
        if mode == "hm":
            return "feedback"
        return "tech_ask"

    return "hm_ask"


def route_after_tech_wait(state: InterviewState) -> str:
    """
    After collecting a Tech answer:
    - If more questions remain → tech_ask
    - If round complete → feedback
    - If agent failed → error_recovery
    """
    if AgentName.TECH.value in state.get("failed_agents", []):
        return "error_recovery"

    memory = _tech_agent.get_memory(state)
    n_questions = state.get("questions_per_round", 3)

    if len(memory.questions_asked) >= n_questions:
        return "feedback"

    return "tech_ask"


def route_after_recovery(state: InterviewState) -> str:
    """After recovery, skip to the next non-failed agent."""
    failed = set(state.get("failed_agents", []))

    # Determine which agent just failed from current_agent field
    current = state.get("current_agent", "")
    pipeline = [AgentName.HR.value, AgentName.MANAGER.value,
                AgentName.TECH.value, AgentName.FEEDBACK.value]

    try:
        idx = pipeline.index(current)
        for next_agent in pipeline[idx + 1:]:
            if next_agent not in failed:
                return {
                    AgentName.MANAGER.value:  "hm_ask",
                    AgentName.TECH.value:     "tech_ask",
                    AgentName.FEEDBACK.value: "feedback",
                }.get(next_agent, "feedback")
    except ValueError:
        pass

    return "feedback"


# ── Graph builder ──────────────────────────────────────────────────────────────

def create_graph(checkpoint_path: str | None = None):
    """
    Build and compile the LangGraph state graph.

    Ask/Wait pairs per agent prevent question re-generation on resume:
      parse_documents → hr_ask ↔ hr_wait (loop) → hm_ask ↔ hm_wait → tech_ask ↔ tech_wait → feedback

    Args:
        checkpoint_path: Path to SQLite DB for checkpointing.
                         Defaults to env var CHECKPOINT_DB_PATH.

    Returns:
        A compiled LangGraph runnable with checkpointing enabled.
    """
    db_path = checkpoint_path or os.getenv("CHECKPOINT_DB_PATH", "./checkpoints.db")

    builder = StateGraph(InterviewState)

    # ── Add nodes ──────────────────────────────────────────────────────────────
    builder.add_node("parse_documents", node_parse_documents)
    builder.add_node("hr_ask",          node_hr_ask)
    builder.add_node("hr_wait",         node_hr_wait)
    builder.add_node("hm_ask",          node_hm_ask)
    builder.add_node("hm_wait",         node_hm_wait)
    builder.add_node("tech_ask",        node_tech_ask)
    builder.add_node("tech_wait",       node_tech_wait)
    builder.add_node("feedback",        node_feedback)
    builder.add_node("error_recovery",  node_error_recovery)

    # ── Entry point ────────────────────────────────────────────────────────────
    builder.add_edge(START, "parse_documents")

    # ── parse_documents → first agent ask ─────────────────────────────────────
    builder.add_conditional_edges("parse_documents", route_after_parse, {
        "hr_ask":   "hr_ask",
        "hm_ask":   "hm_ask",
        "tech_ask": "tech_ask",
    })

    # ── HR ask → wait (always: every question needs an answer) ────────────────
    builder.add_edge("hr_ask", "hr_wait")

    # ── HR wait → hr_ask | hm_ask | feedback | error_recovery ─────────────────
    builder.add_conditional_edges("hr_wait", route_after_hr_wait, {
        "hr_ask":         "hr_ask",
        "hm_ask":         "hm_ask",
        "feedback":       "feedback",
        "error_recovery": "error_recovery",
    })

    # ── HM ask → wait ──────────────────────────────────────────────────────────
    builder.add_edge("hm_ask", "hm_wait")

    # ── HM wait → hm_ask | tech_ask | feedback | error_recovery ───────────────
    builder.add_conditional_edges("hm_wait", route_after_hm_wait, {
        "hm_ask":         "hm_ask",
        "tech_ask":       "tech_ask",
        "feedback":       "feedback",
        "error_recovery": "error_recovery",
    })

    # ── Tech ask → wait ────────────────────────────────────────────────────────
    builder.add_edge("tech_ask", "tech_wait")

    # ── Tech wait → tech_ask | feedback | error_recovery ──────────────────────
    builder.add_conditional_edges("tech_wait", route_after_tech_wait, {
        "tech_ask":       "tech_ask",
        "feedback":       "feedback",
        "error_recovery": "error_recovery",
    })

    # ── Error recovery → next viable agent ────────────────────────────────────
    builder.add_conditional_edges("error_recovery", route_after_recovery, {
        "hm_ask":   "hm_ask",
        "tech_ask": "tech_ask",
        "feedback": "feedback",
    })

    # ── Terminal node ──────────────────────────────────────────────────────────
    builder.add_edge("feedback", END)

    # ── Attach checkpointer ────────────────────────────────────────────────────
    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    graph = builder.compile(checkpointer=checkpointer)

    logger.info("graph_compiled", checkpoint_db=db_path)
    return graph
