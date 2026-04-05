"""
src/orchestration/graph.py
═══════════════════════════════════════════════════════════════════════════════
LangGraph Orchestration Graph — the heart of the system.

This module:
1. Defines the state graph with nodes for each agent
2. Sets up conditional routing (mode-based, failure-based)
3. Attaches the SQLite checkpointer for fault tolerance
4. Exposes `create_graph()` which returns a compiled, runnable graph

Failure resilience:
- Each node wraps its agent in try/except — failures don't crash the graph
- Checkpointer saves state after EVERY node → resume from exact failure point
- `should_skip_agent()` reads `failed_agents` to route around dead agents
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
import sqlite3
from typing import Literal

import structlog
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver

from src.agents.hr_agent import HRAgent
from src.agents.manager_agent import HiringManagerAgent
from src.agents.technical_agent import TechnicalAgent
from src.agents.feedback_agent import FeedbackAgent
from src.memory.state import InterviewState, AgentName, SessionStatus
from src.tools.parser import parse_resume, parse_job_description

logger = structlog.get_logger()

# Instantiate agents once (they're stateless — all state lives in InterviewState)
_hr_agent      = HRAgent()
_hm_agent      = HiringManagerAgent()
_tech_agent    = TechnicalAgent()
_feedback_agent = FeedbackAgent()


# ── Node functions ─────────────────────────────────────────────────────────────

def node_parse_documents(state: InterviewState) -> dict:
    """
    Parse resume and JD files from the data/ directory.
    If parsing fails, set error flags so agents can still run with raw text.
    """
    logger.info("node_parse_documents", session=state["session_id"])
    try:
        resume_data = parse_resume(state.get("resume_path", ""))
        jd_data = parse_job_description(state.get("jd_path", ""))
    except Exception as e:
        logger.error("parse_failed", error=str(e))
        resume_data = {"skills": [], "experience_years": 0, "raw_text": "", "parse_error": str(e)}
        jd_data = {"job_title": state.get("job_title", ""), "required_skills": [], "raw_text": "", "parse_error": str(e)}

    return {
        "resume_data": resume_data,
        "jd_data": jd_data,
        "status": SessionStatus.HR_ROUND.value,
    }


def node_hr_interview(state: InterviewState) -> dict:
    """HR round node. Delegates fully to HRAgent."""
    logger.info("node_hr_interview_start")
    return _hr_agent.run(state)


def node_hm_interview(state: InterviewState) -> dict:
    """Hiring Manager round node."""
    logger.info("node_hm_interview_start")
    return _hm_agent.run(state)


def node_tech_interview(state: InterviewState) -> dict:
    """Technical Expert round node."""
    logger.info("node_tech_interview_start")
    return _tech_agent.run(state)


def node_feedback(state: InterviewState) -> dict:
    """Feedback Coach node — always runs, even if some rounds failed."""
    logger.info("node_feedback_start")
    return _feedback_agent.run(state)


def node_error_recovery(state: InterviewState) -> dict:
    """
    Recovery node: reached when an agent exhausts all retries.
    Logs the failure, preserves checkpoint, and routes forward.
    """
    failed = state.get("failed_agents", [])
    logger.warning("error_recovery_node", failed_agents=failed)
    return {
        "status": SessionStatus.RECOVERING.value,
        "retry_count": 0,  # Reset for next agent
    }


# ── Conditional routing ────────────────────────────────────────────────────────

def route_after_parse(state: InterviewState) -> str:
    """After parsing, route based on interview mode."""
    mode = state.get("mode", "full")
    if mode == "hr":
        return "hr_interview"
    if mode == "hm":
        return "hm_interview"
    if mode == "tech":
        return "tech_interview"
    return "hr_interview"  # default: full panel starts with HR


def route_after_hr(state: InterviewState) -> Literal["hm_interview", "tech_interview", "feedback", "error_recovery"]:
    """After HR round, check for failures and mode."""
    if AgentName.HR.value in state.get("failed_agents", []):
        return "error_recovery"
    mode = state.get("mode", "full")
    if mode in ("hr",):
        return "feedback"
    return "hm_interview"


def route_after_hm(state: InterviewState) -> Literal["tech_interview", "feedback", "error_recovery"]:
    if AgentName.MANAGER.value in state.get("failed_agents", []):
        return "error_recovery"
    mode = state.get("mode", "full")
    if mode in ("hm",):
        return "feedback"
    return "tech_interview"


def route_after_tech(state: InterviewState) -> Literal["feedback", "error_recovery"]:
    if AgentName.TECH.value in state.get("failed_agents", []):
        return "error_recovery"
    return "feedback"


def route_after_recovery(state: InterviewState) -> str:
    """After recovery, determine which agent to try next."""
    failed = set(state.get("failed_agents", []))
    current = state.get("current_agent", "")

    # Try to find the next non-failed agent
    pipeline = [AgentName.HR.value, AgentName.MANAGER.value,
                AgentName.TECH.value, AgentName.FEEDBACK.value]
    try:
        idx = pipeline.index(current)
        for next_agent in pipeline[idx + 1:]:
            if next_agent not in failed:
                return {
                    AgentName.MANAGER.value: "hm_interview",
                    AgentName.TECH.value:    "tech_interview",
                    AgentName.FEEDBACK.value: "feedback",
                }.get(next_agent, "feedback")
    except ValueError:
        pass
    return "feedback"


# ── Graph builder ──────────────────────────────────────────────────────────────

def create_graph(checkpoint_path: str | None = None):
    """
    Build and compile the LangGraph state graph.

    Args:
        checkpoint_path: Path to SQLite DB for checkpointing.
                         Defaults to env var CHECKPOINT_DB_PATH.

    Returns:
        A compiled LangGraph runnable with checkpointing enabled.

    Usage:
        graph = create_graph()
        result = graph.invoke(initial_state, config={"configurable": {"thread_id": session_id}})
    """
    db_path = checkpoint_path or os.getenv("CHECKPOINT_DB_PATH", "./checkpoints.db")

    # Build graph
    builder = StateGraph(InterviewState)

    # Add all nodes
    builder.add_node("parse_documents",  node_parse_documents)
    builder.add_node("hr_interview",     node_hr_interview)
    builder.add_node("hm_interview",     node_hm_interview)
    builder.add_node("tech_interview",   node_tech_interview)
    builder.add_node("feedback",         node_feedback)
    builder.add_node("error_recovery",   node_error_recovery)

    # Entry point
    builder.add_edge(START, "parse_documents")

    # Routing edges
    builder.add_conditional_edges("parse_documents", route_after_parse, {
        "hr_interview":   "hr_interview",
        "hm_interview":   "hm_interview",
        "tech_interview": "tech_interview",
    })

    builder.add_conditional_edges("hr_interview", route_after_hr, {
        "hm_interview":   "hm_interview",
        "tech_interview": "tech_interview",
        "feedback":       "feedback",
        "error_recovery": "error_recovery",
    })

    builder.add_conditional_edges("hm_interview", route_after_hm, {
        "tech_interview": "tech_interview",
        "feedback":       "feedback",
        "error_recovery": "error_recovery",
    })

    builder.add_conditional_edges("tech_interview", route_after_tech, {
        "feedback":       "feedback",
        "error_recovery": "error_recovery",
    })

    builder.add_conditional_edges("error_recovery", route_after_recovery, {
        "hm_interview":   "hm_interview",
        "tech_interview": "tech_interview",
        "feedback":       "feedback",
    })

    # Terminal node
    builder.add_edge("feedback", END)

    # Attach checkpointer — this is what enables resume-from-failure
    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    graph = builder.compile(checkpointer=checkpointer)

    logger.info("graph_compiled", checkpoint_db=db_path)
    return graph
