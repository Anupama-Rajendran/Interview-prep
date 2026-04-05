"""
src/memory/chat_history.py
═══════════════════════════════════════════════════════════════════════════════
Transcript management for the shared conversation history.

Provides helper functions to append messages, retrieve agent-specific history,
build Anthropic-format message arrays, and summarise long transcripts to keep
context windows manageable.
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from src.memory.state import Message, AgentName


def append_message(
    history: list[dict],
    role: str,
    content: str,
    agent: Optional[str] = None,
    question_index: Optional[int] = None,
) -> list[dict]:
    """
    Return a NEW history list with the message appended.
    Never mutates the original list (immutability-first design).
    """
    msg = Message(
        role=role,
        agent=agent,
        content=content,
        question_index=question_index,
        timestamp=datetime.utcnow().isoformat(),
    )
    return history + [msg.to_dict()]


def get_agent_history(history: list[dict], agent_name: str) -> list[dict]:
    """Return only the messages from a specific agent's round."""
    return [m for m in history if m.get("agent") == agent_name]


def get_last_n(history: list[dict], n: int = 10) -> list[dict]:
    """Return the last N messages — used to keep context windows small."""
    return history[-n:]


def to_anthropic_messages(
    history: list[dict],
    include_system: bool = False,
) -> list[dict]:
    """
    Convert internal history format to the Anthropic messages API format.

    Anthropic expects: [{"role": "user"|"assistant", "content": "..."}]
    We map:
      - user  → "user"
      - agent → "assistant"
      - system messages are stripped (they go into system= param instead)
    """
    result = []
    for msg in history:
        if msg["role"] == "system":
            if include_system:
                result.append({"role": "user", "content": f"[System: {msg['content']}]"})
            continue
        api_role = "assistant" if msg["role"] == "agent" else "user"
        result.append({"role": api_role, "content": msg["content"]})
    return result


def build_context_for_agent(
    history: list[dict],
    agent_name: str,
    max_messages: int = 20,
) -> list[dict]:
    """
    Build the message context an agent sees.

    Strategy:
    - Always include the user's last answer
    - Include this agent's own prior messages (so it doesn't repeat)
    - Trim to max_messages to avoid context window overflow
    """
    agent_msgs = [m for m in history if m.get("agent") == agent_name or m["role"] == "user"]
    return to_anthropic_messages(agent_msgs[-max_messages:])


def summarise_round(history: list[dict], agent_name: str) -> str:
    """
    Produce a plain-text summary of one agent's round for handoff messages.
    Extracts question-answer pairs for the specified agent.
    """
    agent_msgs = [m for m in history if m.get("agent") == agent_name]
    user_msgs = [m for m in history if m["role"] == "user"]

    lines = [f"Round summary for {agent_name}:"]
    for i, q_msg in enumerate(agent_msgs):
        # Find the user reply that came after this agent message
        q_time = q_msg.get("timestamp", "")
        replies = [
            u for u in user_msgs
            if u.get("timestamp", "") > q_time
        ]
        answer = replies[0]["content"][:200] if replies else "(no answer)"
        lines.append(f"  Q{i+1}: {q_msg['content'][:150]}")
        lines.append(f"  A{i+1}: {answer}")

    return "\n".join(lines)
