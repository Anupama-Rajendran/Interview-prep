"""
src/memory/state.py
═══════════════════════════════════════════════════════════════════════════════
Shared State Model — the single source of truth passed through the LangGraph.

Every agent reads from and writes to this object. LangGraph checkpoints it
after every successful node, enabling resume-from-failure.

Design principle: immutability-first. Agents return a NEW state dict with
their changes merged in; they never mutate the state in place.
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional
from typing_extensions import TypedDict


# ── Enums ─────────────────────────────────────────────────────────────────────

class SessionStatus(str, Enum):
    """Lifecycle status of an interview session."""
    INITIALIZED   = "initialized"
    PARSING       = "parsing"
    HR_ROUND      = "hr_round"
    HM_ROUND      = "hm_round"
    TECH_ROUND    = "tech_round"
    FEEDBACK      = "feedback"
    COMPLETED     = "completed"
    FAILED        = "failed"        # All retries exhausted
    RECOVERING    = "recovering"    # Loading from checkpoint


class AgentName(str, Enum):
    HR       = "hr_specialist"
    MANAGER  = "hiring_manager"
    TECH     = "technical_expert"
    FEEDBACK = "feedback_coach"


# ── Leaf data models ──────────────────────────────────────────────────────────

@dataclass
class Message:
    """A single turn in the conversation."""
    role: str                   # "agent" | "user" | "system"
    agent: Optional[str]        # Which agent sent this (None for user/system)
    content: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    question_index: Optional[int] = None  # Which question number this was

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "agent": self.agent,
            "content": self.content,
            "timestamp": self.timestamp,
            "question_index": self.question_index,
        }


@dataclass
class AgentMemory:
    """
    Per-agent working memory. Prevents repeated questions and preserves
    context from prior turns within that agent's round.

    Each agent gets its own AgentMemory so they don't clobber each other.
    """
    topics_covered: list[str] = field(default_factory=list)
    topics_to_avoid: list[str] = field(default_factory=list)
    candidate_preferences: dict[str, str] = field(default_factory=dict)
    # e.g. {"salary": "$120k", "notice_period": "3 months", "remote": "yes"}
    weak_areas_flagged: list[str] = field(default_factory=list)
    strong_areas_flagged: list[str] = field(default_factory=list)
    questions_asked: list[str] = field(default_factory=list)   # exact text
    last_error: Optional[str] = None
    retry_count: int = 0
    # Accumulated scores across wait-node calls (keyed: clarity/relevance/confidence/count)
    score_accumulator: dict = field(
        default_factory=lambda: {"clarity": 0.0, "relevance": 0.0, "confidence": 0.0, "count": 0}
    )

    def has_asked(self, question: str) -> bool:
        """Fuzzy check — avoids asking semantically similar questions."""
        q_lower = question.lower()
        return any(q_lower[:40] in prev.lower() for prev in self.questions_asked)

    def remember_question(self, question: str) -> None:
        self.questions_asked.append(question)

    def flag_topic(self, topic: str, strong: bool = True) -> None:
        if strong:
            self.strong_areas_flagged.append(topic)
        else:
            self.weak_areas_flagged.append(topic)


@dataclass
class RoundScore:
    """Scoring for one interview round."""
    agent: str
    clarity: float = 0.0        # 1–10
    relevance: float = 0.0      # 1–10
    confidence: float = 0.0     # 1–10
    notes: str = ""

    @property
    def overall(self) -> float:
        return round((self.clarity + self.relevance + self.confidence) / 3, 1)


@dataclass
class HandoffMessage:
    """
    Structured message passed between agents at round boundaries.
    Prevents information loss and avoids redundant questions.
    """
    from_agent: str
    to_agent: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    summary: str = ""
    flags: list[str] = field(default_factory=list)
    topics_covered: list[str] = field(default_factory=list)
    recommended_focus: list[str] = field(default_factory=list)
    candidate_preferences: dict[str, str] = field(default_factory=dict)

    def to_prompt_text(self) -> str:
        """Formats the handoff as a system-prompt injection for the next agent."""
        lines = [
            f"=== Handoff from {self.from_agent} ===",
            f"Summary: {self.summary}",
        ]
        if self.flags:
            lines.append(f"Candidate flags: {', '.join(self.flags)}")
        if self.topics_covered:
            lines.append(f"Already covered — do NOT ask again: {', '.join(self.topics_covered)}")
        if self.recommended_focus:
            lines.append(f"Recommended focus areas: {', '.join(self.recommended_focus)}")
        if self.candidate_preferences:
            prefs = "; ".join(f"{k}: {v}" for k, v in self.candidate_preferences.items())
            lines.append(f"Candidate preferences on record: {prefs}")
        lines.append("=== End handoff ===")
        return "\n".join(lines)


@dataclass
class ResumeData:
    raw_text: str = ""
    skills: list[str] = field(default_factory=list)
    experience_years: int = 0
    education: str = ""
    previous_roles: list[str] = field(default_factory=list)
    parse_error: Optional[str] = None


@dataclass
class JobDescriptionData:
    raw_text: str = ""
    job_title: str = ""
    required_skills: list[str] = field(default_factory=list)
    nice_to_have: list[str] = field(default_factory=list)
    responsibilities: list[str] = field(default_factory=list)
    parse_error: Optional[str] = None


# ── Master State (LangGraph TypedDict) ────────────────────────────────────────

class InterviewState(TypedDict):
    """
    The single state object threaded through the entire LangGraph.

    LangGraph requires TypedDict for its state. All fields are Optional
    so partial updates (returning only changed fields) work correctly.

    Checkpointing: LangGraph serialises this to SQLite after every node.
    On crash recovery, this exact dict is reloaded and the graph resumes
    from the last successfully completed node.
    """

    # Session identity
    session_id: str
    status: str                         # SessionStatus value
    created_at: str
    mode: str                           # "full" | "hr" | "hm" | "tech"

    # Input data
    resume_data: dict                   # ResumeData as dict
    jd_data: dict                       # JobDescriptionData as dict
    experience_level: str               # "junior" | "mid" | "senior"
    questions_per_round: int

    # Conversation
    conversation_history: list[dict]    # list of Message.to_dict()
    handoffs: list[dict]                # list of HandoffMessage dicts

    # Per-agent memory (keyed by AgentName value)
    agent_memories: dict[str, dict]

    # Scoring
    scores: dict[str, dict]             # keyed by AgentName value

    # Orchestration control
    current_agent: str
    current_question_index: int
    retry_count: int                    # Current node retry count
    failed_agents: list[str]            # Agents that exhausted all retries
    error_log: list[dict]               # Full error history with timestamps

    # Final output
    feedback_report: Optional[dict]
