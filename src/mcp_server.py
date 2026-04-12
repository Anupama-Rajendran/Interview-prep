"""
src/mcp_server.py
═══════════════════════════════════════════════════════════════════════════════
InterviewAI — MCP Server (Level 1: local)

Exposes InterviewAI as MCP tools so Claude Code, Claude Desktop, or any
MCP-compatible client can run mock interviews directly in chat — no browser
or Streamlit UI required.

Tools exposed:
  create_session   — start a new mock interview, returns first question
  submit_answer    — send an answer, returns next question or completion notice
  get_feedback     — retrieve the full feedback report for a finished session
  get_status       — check current state of any session
  list_sessions    — list all past sessions with scores

Run this server:
  python -m src.mcp_server          (stdio mode — for Claude Code / Desktop)

Add to .mcp.json for Claude Code:
  {
    "mcpServers": {
      "interview-ai": {
        "command": "python",
        "args": ["-m", "src.mcp_server"],
        "cwd": "<absolute path to this repo>"
      }
    }
  }
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure repo root is on sys.path so `src.*` imports work
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(override=True)

import structlog
from mcp.server.fastmcp import FastMCP

from src.orchestrator import (
    create_session as _create_session,
    submit_answer  as _submit_answer,
    get_session_state,
    get_current_question,
    is_complete,
    list_active_sessions,
)

logger = structlog.get_logger()

# ── FastMCP app ────────────────────────────────────────────────────────────────
mcp = FastMCP(
    name="InterviewAI",
    instructions=(
        "InterviewAI runs mock job interviews with multiple AI agents. "
        "Use create_session to start, submit_answer to respond to each question, "
        "and get_feedback when the interview is complete."
    ),
)


# ── Tool: create_session ───────────────────────────────────────────────────────

@mcp.tool()
def create_session(
    job_title: str,
    skills: str,
    mode: str = "full",
    company_name: str = "",
    experience_level: str = "mid",
    questions_per_round: int = 3,
) -> str:
    """
    Start a new mock interview session.

    Args:
        job_title:           The role you are interviewing for (e.g. "Data Analyst")
        skills:              Comma-separated list of your skills (e.g. "Python, SQL, dbt")
        mode:                Interview mode — "full" (HR+HM+Tech), "hr", "hm", or "tech"
        company_name:        Target company name for context-aware questions (e.g. "Google")
        experience_level:    "junior", "mid", or "senior"
        questions_per_round: How many questions per agent (2-5, default 3)

    Returns:
        session_id and the first interview question.
    """
    skills_list = [s.strip() for s in skills.split(",") if s.strip()]

    try:
        session_id, state = _create_session(
            job_title=job_title,
            company_name=company_name,
            experience_level=experience_level,
            skills=skills_list,
            mode=mode,
            questions_per_round=max(2, min(5, questions_per_round)),
        )
    except Exception as e:
        return f"Failed to start session: {e}"

    question = get_current_question(state)
    agent    = state.get("current_agent", "hr_specialist")
    status   = state.get("status", "")

    agent_labels = {
        "hr_specialist":   "HR Specialist",
        "hiring_manager":  "Hiring Manager",
        "technical_expert":"Technical Expert",
    }
    agent_label = agent_labels.get(agent, agent)

    lines = [
        f"✅ Interview started!",
        f"",
        f"Session ID : {session_id}",
        f"Role       : {job_title}" + (f" at {company_name}" if company_name else ""),
        f"Mode       : {mode}",
        f"Agent      : {agent_label}",
        f"",
        f"──────────────────────────────",
        f"**{agent_label}:** {question}" if question else "Preparing first question...",
        f"──────────────────────────────",
        f"",
        f"Use submit_answer(session_id=\"{session_id}\", answer=\"your answer\") to respond.",
    ]
    return "\n".join(lines)


# ── Tool: submit_answer ────────────────────────────────────────────────────────

@mcp.tool()
def submit_answer(session_id: str, answer: str) -> str:
    """
    Submit your answer to the current interview question and get the next one.

    Args:
        session_id: The session ID returned by create_session.
        answer:     Your answer to the current question.

    Returns:
        The next question, or a completion message with instructions to get feedback.
    """
    if not answer.strip():
        return "Answer cannot be empty. Please provide a response."

    try:
        new_state = _submit_answer(session_id, answer)
    except ValueError as e:
        return f"Session not found: {e}"
    except Exception as e:
        return f"Error submitting answer: {e}"

    if is_complete(new_state):
        scores = new_state.get("scores", {})
        score_lines = []
        for agent, sc in scores.items():
            labels = {
                "hr_specialist":   "HR",
                "hiring_manager":  "Behavioral",
                "technical_expert":"Technical",
            }
            score_lines.append(f"  {labels.get(agent, agent)}: {sc.get('overall','N/A')}/10")

        lines = [
            "🎉 Interview complete!",
            "",
        ]
        if score_lines:
            lines += ["**Round Scores:**"] + score_lines + [""]
        lines += [
            f"Use get_feedback(session_id=\"{session_id}\") to see your full coaching report.",
        ]
        return "\n".join(lines)

    question = get_current_question(new_state)
    agent    = new_state.get("current_agent", "")
    agent_labels = {
        "hr_specialist":   "HR Specialist",
        "hiring_manager":  "Hiring Manager",
        "technical_expert":"Technical Expert",
    }
    agent_label = agent_labels.get(agent, agent)

    # Detect agent transition
    lines = []
    if agent_label:
        lines.append(f"**{agent_label}:** {question}")
    else:
        lines.append(question or "Waiting for next question...")

    return "\n".join(lines)


# ── Tool: get_feedback ─────────────────────────────────────────────────────────

@mcp.tool()
def get_feedback(session_id: str) -> str:
    """
    Get the full feedback report for a completed interview session.

    Args:
        session_id: The session ID returned by create_session.

    Returns:
        Formatted coaching report with scores, strengths, and improvement areas.
    """
    state = get_session_state(session_id)
    if not state:
        return f"Session '{session_id}' not found."

    if not is_complete(state):
        question = get_current_question(state)
        return (
            f"Interview is still in progress.\n"
            f"Current question: {question}\n"
            f"Use submit_answer() to continue."
        )

    report = state.get("feedback_report")
    if not report:
        scores = state.get("scores", {})
        if scores:
            lines = ["**Interview Complete — Score Summary:**", ""]
            for agent, sc in scores.items():
                lines.append(f"  {agent}: {sc.get('overall','N/A')}/10")
            return "\n".join(lines)
        return "Interview complete but feedback report is not available."

    # Format the full report
    rec = report.get("hire_recommendation", "N/A").replace("_", " ").title()
    lines = [
        f"# 📊 InterviewAI Feedback Report",
        f"",
        f"**Overall Score:** {report.get('overall_score', 'N/A')}/10",
        f"**Hire Recommendation:** {rec}",
        f"**Summary:** {report.get('recommendation_reason', '')}",
        f"",
        f"## Round Scores",
    ]

    breakdown = report.get("round_breakdown", {})
    agent_labels = {
        "hr_specialist":    "👔 HR Specialist",
        "hiring_manager":   "🏢 Hiring Manager",
        "technical_expert": "💻 Technical Expert",
    }
    for key, label in agent_labels.items():
        if key in breakdown:
            d = breakdown[key]
            lines.append(f"**{label}:** {d.get('score','N/A')}/10 — {d.get('summary','')}")
            for h in d.get("highlights", []):
                lines.append(f"  • {h}")

    lines += [
        f"",
        f"## ✅ Top Strengths",
    ]
    for s in report.get("top_strengths", []):
        lines.append(f"- {s}")

    lines += [
        f"",
        f"## 🎯 Improvement Areas",
    ]
    for i, area in enumerate(report.get("improvement_areas", []), 1):
        lines += [
            f"",
            f"**{i}. {area.get('area', '')}**",
            f"Observation: {area.get('observation', '')}",
            f"Tip: {area.get('tip', '')}",
        ]
        if area.get("example_better_answer"):
            lines.append(f"Better answer: _{area['example_better_answer']}_")

    lines += [
        f"",
        f"## 📋 Next Steps",
    ]
    for i, step in enumerate(report.get("next_steps", []), 1):
        lines.append(f"{i}. {step}")

    return "\n".join(lines)


# ── Tool: get_status ───────────────────────────────────────────────────────────

@mcp.tool()
def get_status(session_id: str) -> str:
    """
    Check the current status of an interview session.

    Args:
        session_id: The session ID returned by create_session.

    Returns:
        Current agent, question index, scores so far, and status.
    """
    state = get_session_state(session_id)
    if not state:
        return f"Session '{session_id}' not found."

    agent  = state.get("current_agent", "unknown")
    status = state.get("status", "unknown")
    mode   = state.get("mode", "unknown")
    jd     = state.get("jd_data", {})
    scores = state.get("scores", {})
    failed = state.get("failed_agents", [])

    agent_labels = {
        "hr_specialist":   "HR Specialist",
        "hiring_manager":  "Hiring Manager",
        "technical_expert":"Technical Expert",
        "feedback_coach":  "Feedback Coach",
        "none":            "Completed",
    }

    lines = [
        f"**Session:** {session_id}",
        f"**Role:** {jd.get('job_title','?')}" + (f" at {jd.get('company_name','')}" if jd.get('company_name') else ""),
        f"**Mode:** {mode}",
        f"**Status:** {status}",
        f"**Current Agent:** {agent_labels.get(agent, agent)}",
    ]

    if scores:
        lines.append("")
        lines.append("**Scores so far:**")
        for a, sc in scores.items():
            lines.append(f"  {agent_labels.get(a, a)}: {sc.get('overall','N/A')}/10")

    if failed:
        lines.append(f"**Failed agents:** {', '.join(failed)}")

    question = get_current_question(state)
    if question and not is_complete(state):
        lines += ["", f"**Current question:** {question}"]

    return "\n".join(lines)


# ── Tool: list_sessions ────────────────────────────────────────────────────────

@mcp.tool()
def list_sessions() -> str:
    """
    List all past interview sessions with their scores and status.

    Returns:
        Summary table of all sessions.
    """
    session_ids = list_active_sessions()
    if not session_ids:
        return "No sessions found. Use create_session() to start your first interview."

    lines = [f"**{len(session_ids)} session(s) found:**", ""]

    for sid in session_ids[:20]:   # cap at 20
        state = get_session_state(sid)
        if not state:
            continue

        jd     = state.get("jd_data", {})
        status = state.get("status", "?")
        scores = state.get("scores", {})
        mode   = state.get("mode", "?")

        score_str = ""
        if scores:
            avgs = [sc.get("overall", 0) for sc in scores.values() if isinstance(sc, dict)]
            if avgs:
                overall = round(sum(avgs) / len(avgs), 1)
                score_str = f" | Score: {overall}/10"

        title   = jd.get("job_title", "Unknown role")
        company = jd.get("company_name", "")
        role    = f"{title}" + (f" @ {company}" if company else "")

        status_icon = "✅" if status == "completed" else "🔄"
        lines.append(f"{status_icon} `{sid[:20]}...` — {role} ({mode}){score_str}")

    return "\n".join(lines)


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    mcp.run(transport="stdio")
