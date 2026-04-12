"""
src/agents/base_agent.py
═══════════════════════════════════════════════════════════════════════════════
Abstract base class for all interview agents.

Every agent inherits:
  - Exponential backoff retry via tenacity
  - Structured logging (structlog)
  - Timeout enforcement
  - Memory read/write helpers
  - A standard `run(state)` interface consumed by LangGraph nodes

Agents must only implement:
  - `system_prompt(state)` → str
  - `generate_question(state)` → str
  - `process_answer(state, answer)` → dict (partial state update)
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Optional

import anthropic
import structlog
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from src.memory.state import InterviewState, AgentMemory, AgentName
from src.memory.chat_history import (
    append_message,
    build_context_for_agent,
    get_agent_history,
)

logger = structlog.get_logger()

# Maximum questions any single agent can ask (safety cap)
MAX_QUESTIONS_PER_AGENT = 6


class AgentError(Exception):
    """Raised when an agent fails and all retries are exhausted."""
    pass


class BaseAgent(ABC):
    """
    Abstract base for all interview agents.

    Subclasses define persona and question logic.
    This base handles all infrastructure: retries, logging, memory, API calls.
    """

    agent_name: str  # Must be set by subclass (AgentName value)

    def __init__(self) -> None:
        self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.model = os.getenv("MODEL_NAME", "claude-sonnet-4-20250514")
        self.max_tokens = int(os.getenv("MAX_TOKENS", "1024"))
        self.max_retries = int(os.getenv("MAX_RETRIES", "3"))
        self.log = logger.bind(agent=self.agent_name)

    # ── Abstract interface ─────────────────────────────────────────────────────

    @abstractmethod
    def system_prompt(self, state: InterviewState) -> str:
        """Return the full system prompt for this agent, incorporating state context."""
        ...

    @abstractmethod
    def generate_question(self, state: InterviewState) -> str:
        """
        Generate the next question to ask the candidate.
        Must check agent memory to avoid repeating covered topics.
        """
        ...

    @abstractmethod
    def evaluate_answer(
        self, state: InterviewState, question: str, answer: str
    ) -> dict[str, Any]:
        """
        Evaluate the candidate's answer.
        Returns a dict to merge into the agent's memory / scores.
        """
        ...

    # ── Memory helpers ─────────────────────────────────────────────────────────

    def get_memory(self, state: InterviewState) -> AgentMemory:
        """Load this agent's working memory from state."""
        raw = state["agent_memories"].get(self.agent_name, {})
        mem = AgentMemory()
        mem.topics_covered = raw.get("topics_covered", [])
        mem.topics_to_avoid = raw.get("topics_to_avoid", [])
        mem.candidate_preferences = raw.get("candidate_preferences", {})
        mem.weak_areas_flagged = raw.get("weak_areas_flagged", [])
        mem.strong_areas_flagged = raw.get("strong_areas_flagged", [])
        mem.questions_asked = raw.get("questions_asked", [])
        mem.last_error = raw.get("last_error")
        mem.retry_count = raw.get("retry_count", 0)
        mem.score_accumulator = raw.get(
            "score_accumulator",
            {"clarity": 0.0, "relevance": 0.0, "confidence": 0.0, "count": 0},
        )
        return mem

    def save_memory(self, state: InterviewState, memory: AgentMemory) -> dict:
        """Return a partial state update merging this agent's memory back in."""
        updated_memories = dict(state["agent_memories"])
        updated_memories[self.agent_name] = {
            "topics_covered": memory.topics_covered,
            "topics_to_avoid": memory.topics_to_avoid,
            "candidate_preferences": memory.candidate_preferences,
            "weak_areas_flagged": memory.weak_areas_flagged,
            "strong_areas_flagged": memory.strong_areas_flagged,
            "questions_asked": memory.questions_asked,
            "last_error": memory.last_error,
            "retry_count": memory.retry_count,
            "score_accumulator": memory.score_accumulator,
        }
        return {"agent_memories": updated_memories}

    # ── JSON parsing helper ───────────────────────────────────────────────────

    def _extract_json(self, raw: str) -> dict:
        """
        Robustly parse JSON from a raw LLM response.
        Claude sometimes wraps output in ```json ... ``` fences — this strips them.
        """
        import re, json
        text = raw.strip()
        fence_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
        if fence_match:
            text = fence_match.group(1).strip()
        obj_start = text.find("{")
        obj_end   = text.rfind("}")
        if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
            text = text[obj_start: obj_end + 1]
        return json.loads(text)

    # ── Core LLM call with retry ───────────────────────────────────────────────

    def _call_llm(
        self,
        system: str,
        messages: list[dict],
        hint: str = "",
    ) -> str:
        """
        Call Claude with exponential backoff retry.

        Retries on:
          - anthropic.APIConnectionError  (network issues)
          - anthropic.RateLimitError      (quota exceeded)
          - anthropic.InternalServerError (Anthropic 5xx)

        Does NOT retry on:
          - anthropic.AuthenticationError (bad key — fix the key first)
          - anthropic.BadRequestError     (malformed prompt)
        """

        @retry(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=10),
            retry=retry_if_exception_type((
                anthropic.APIConnectionError,
                anthropic.RateLimitError,
                anthropic.InternalServerError,
            )),
            reraise=True,
        )
        def _inner() -> str:
            self.log.info("llm_call", hint=hint, message_count=len(messages))
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=messages,
            )
            return response.content[0].text

        return _inner()

    # ── Question generation with memory guard ─────────────────────────────────

    def safe_generate_question(self, state: InterviewState) -> tuple[str, AgentMemory]:
        """
        Generate a question, ensuring it hasn't been asked before.
        Returns the question and updated memory.
        """
        memory = self.get_memory(state)
        question_index = state["current_question_index"]

        if question_index >= MAX_QUESTIONS_PER_AGENT:
            self.log.warning("max_questions_reached", index=question_index)
            return "[ROUND_COMPLETE]", memory

        for attempt in range(3):  # Max 3 regeneration attempts
            question = self.generate_question(state)
            if not memory.has_asked(question):
                memory.remember_question(question)
                self.log.info(
                    "question_generated",
                    attempt=attempt + 1,
                    index=question_index,
                )
                return question, memory
            self.log.warning("duplicate_question_regenerating", attempt=attempt + 1)

        # Fallback: ask a generic wrap-up question
        fallback = "Is there anything else you'd like to share that's relevant to this role?"
        memory.remember_question(fallback)
        return fallback, memory

    # ── LangGraph node entry points ───────────────────────────────────────────
    # Graph calls run_ask() and run_wait() via dedicated node functions.
    # Both are wrapped in try/except by the graph node so failures are graceful.

    def run_ask(self, state: InterviewState) -> dict:
        """
        Generate the next question and commit it to state (no interrupt).
        Graph node: node_<agent>_ask → called once per question.
        """
        raise NotImplementedError(f"{self.__class__.__name__} must implement run_ask()")

    def run_wait(self, state: InterviewState) -> dict:
        """
        Call interrupt() to pause for user answer, then evaluate and update state.
        Graph node: node_<agent>_wait → resumes when user submits an answer.
        """
        raise NotImplementedError(f"{self.__class__.__name__} must implement run_wait()")

    def _build_failure_state(self, state: InterviewState, error_msg: str) -> dict:
        """
        Graceful degradation: mark this agent as failed, log the error,
        and let the orchestrator decide whether to skip or retry.
        """
        failed = list(state.get("failed_agents", []))
        if self.agent_name not in failed:
            failed.append(self.agent_name)

        error_entry = {
            "agent": self.agent_name,
            "error": error_msg,
            "timestamp": datetime.utcnow().isoformat(),
            "question_index": state.get("current_question_index", 0),
        }

        error_log = list(state.get("error_log", []))
        error_log.append(error_entry)

        history = append_message(
            state["conversation_history"],
            role="system",
            content=f"[{self.agent_name} encountered an issue and will be skipped. "
                    f"The interview will continue with the next round.]",
        )

        return {
            "failed_agents": failed,
            "error_log": error_log,
            "conversation_history": history,
        }
