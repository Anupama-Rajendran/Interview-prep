"""
tests/test_agents.py
═══════════════════════════════════════════════════════════════════════════════
Unit tests for all four agents.

Tests cover:
- Memory: agents don't repeat questions
- Failure: agents return graceful degradation on API error
- Handoff: structured handoff messages are correctly formatted
- Evaluation: score parsing handles malformed LLM output safely
═══════════════════════════════════════════════════════════════════════════════
"""

import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime

from src.agents.hr_agent import HRAgent
from src.agents.manager_agent import HiringManagerAgent
from src.agents.technical_agent import TechnicalAgent
from src.agents.feedback_agent import FeedbackAgent
from src.memory.state import AgentName, SessionStatus


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def base_state():
    """Minimal valid InterviewState for testing."""
    return {
        "session_id": "test-session-001",
        "status": SessionStatus.HR_ROUND.value,
        "created_at": datetime.utcnow().isoformat(),
        "mode": "full",
        "resume_path": "",
        "jd_path": "",
        "job_title": "Software Engineer",
        "resume_data": {
            "skills": ["python", "react", "sql"],
            "experience_years": 3,
            "raw_text": "3 years Python developer",
            "previous_roles": ["Engineer"],
        },
        "jd_data": {
            "job_title": "Software Engineer",
            "required_skills": ["python", "react"],
            "responsibilities": ["Build features", "Review code"],
            "raw_text": "Looking for a software engineer",
        },
        "experience_level": "mid",
        "questions_per_round": 2,
        "conversation_history": [],
        "handoffs": [],
        "agent_memories": {
            AgentName.HR.value: {},
            AgentName.MANAGER.value: {},
            AgentName.TECH.value: {},
            AgentName.FEEDBACK.value: {},
        },
        "scores": {},
        "current_agent": AgentName.HR.value,
        "current_question_index": 0,
        "retry_count": 0,
        "failed_agents": [],
        "error_log": [],
        "feedback_report": None,
    }


# ── HR Agent tests ─────────────────────────────────────────────────────────────

class TestHRAgent:
    def setup_method(self):
        self.agent = HRAgent()

    def test_agent_name(self):
        assert self.agent.agent_name == AgentName.HR.value

    def test_memory_no_duplicate_questions(self, base_state):
        """Agent memory correctly tracks asked questions."""
        memory = self.agent.get_memory(base_state)
        question = "Can you tell me about your notice period?"
        assert not memory.has_asked(question)

        memory.remember_question(question)
        assert memory.has_asked(question)
        assert memory.has_asked("Can you tell me about your notice")  # partial match

    def test_memory_save_and_reload(self, base_state):
        """Memory persists through save/reload cycle."""
        memory = self.agent.get_memory(base_state)
        memory.topics_covered.append("salary")
        memory.candidate_preferences["salary"] = "$120k"

        partial = self.agent.save_memory(base_state, memory)
        updated_state = {**base_state, "agent_memories": partial["agent_memories"]}

        reloaded = self.agent.get_memory(updated_state)
        assert "salary" in reloaded.topics_covered
        assert reloaded.candidate_preferences["salary"] == "$120k"

    def test_evaluate_answer_handles_invalid_json(self, base_state):
        """Evaluation falls back gracefully on malformed LLM output."""
        with patch.object(self.agent, "_call_llm", return_value="not valid json {{{}"):
            result = self.agent.evaluate_answer(base_state, "question?", "answer.")
        assert "clarity_score" in result
        assert result["clarity_score"] == 5  # Default fallback

    def test_failure_state_marks_agent_failed(self, base_state):
        """Failure state correctly marks agent in failed_agents list."""
        result = self.agent._build_failure_state(base_state, "Connection timeout")
        assert AgentName.HR.value in result["failed_agents"]
        assert len(result["error_log"]) == 1
        assert "Connection timeout" in result["error_log"][0]["error"]

    def test_failure_state_does_not_duplicate_failed_agent(self, base_state):
        """Agent not added to failed_agents list twice."""
        state_with_failure = {**base_state, "failed_agents": [AgentName.HR.value]}
        result = self.agent._build_failure_state(state_with_failure, "error")
        assert result["failed_agents"].count(AgentName.HR.value) == 1

    @patch.object(HRAgent, "_call_llm", side_effect=Exception("API down"))
    def test_run_ask_returns_graceful_state_on_exception(self, mock_llm, base_state):
        """run_ask() never raises — graph node wraps it and returns failure state."""
        from src.orchestration.graph import node_hr_ask
        result = node_hr_ask(base_state)
        assert "failed_agents" in result


# ── Hiring Manager tests ───────────────────────────────────────────────────────

class TestHiringManagerAgent:
    def setup_method(self):
        self.agent = HiringManagerAgent()

    def test_agent_name(self):
        assert self.agent.agent_name == AgentName.MANAGER.value

    def test_reads_hr_handoff(self, base_state):
        """Agent correctly extracts HR handoff from state."""
        handoff = {
            "from_agent": AgentName.HR.value,
            "to_agent": AgentName.MANAGER.value,
            "summary": "Candidate has 3 months notice.",
            "flags": ["strong_communicator"],
            "topics_covered": ["salary", "availability"],
            "recommended_focus": ["leadership"],
            "candidate_preferences": {"salary": "$120k"},
            "timestamp": datetime.utcnow().isoformat(),
        }
        state_with_handoff = {**base_state, "handoffs": [handoff]}
        retrieved = self.agent._get_hr_handoff(state_with_handoff)
        assert retrieved["summary"] == "Candidate has 3 months notice."

    def test_no_handoff_returns_empty_dict(self, base_state):
        result = self.agent._get_hr_handoff(base_state)
        assert result == {}

    def test_system_prompt_includes_handoff(self, base_state):
        """System prompt embeds handoff context."""
        handoff = {
            "from_agent": AgentName.HR.value,
            "to_agent": AgentName.MANAGER.value,
            "summary": "Candidate available in 3 months",
            "flags": [],
            "topics_covered": ["salary"],
            "recommended_focus": [],
            "candidate_preferences": {},
            "timestamp": datetime.utcnow().isoformat(),
        }
        state = {**base_state, "handoffs": [handoff]}
        prompt = self.agent.system_prompt(state)
        assert "3 months" in prompt


# ── Technical Agent tests ──────────────────────────────────────────────────────

class TestTechnicalAgent:
    def setup_method(self):
        self.agent = TechnicalAgent()

    def test_agent_name(self):
        assert self.agent.agent_name == AgentName.TECH.value

    def test_strong_topics_tracked_in_memory(self, base_state):
        """Technical agent tracks strong topics to avoid re-testing."""
        memory = self.agent.get_memory(base_state)
        memory.strong_areas_flagged.append("python")
        partial = self.agent.save_memory(base_state, memory)
        updated = {**base_state, "agent_memories": partial["agent_memories"]}
        reloaded = self.agent.get_memory(updated)
        assert "python" in reloaded.strong_areas_flagged

    def test_evaluate_answer_bad_json_returns_defaults(self, base_state):
        with patch.object(self.agent, "_call_llm", return_value="INVALID"):
            result = self.agent.evaluate_answer(base_state, "Q?", "A.")
        assert result["technical_depth_score"] == 5


# ── Feedback Agent tests ───────────────────────────────────────────────────────

class TestFeedbackAgent:
    def setup_method(self):
        self.agent = FeedbackAgent()

    def test_agent_name(self):
        assert self.agent.agent_name == AgentName.FEEDBACK.value

    def test_generate_question_returns_sentinel(self, base_state):
        """Feedback agent should not generate questions."""
        result = self.agent.generate_question(base_state)
        assert result == "[FEEDBACK_AGENT_NO_QUESTIONS]"

    def test_generate_report_handles_bad_json(self, base_state):
        """Report generation falls back to minimal report on parse failure."""
        with patch.object(self.agent, "_call_llm", return_value="not json"):
            report = self.agent._generate_report(base_state)
        assert "overall_score" in report
        assert len(report["improvement_areas"]) == 3
        assert len(report["top_strengths"]) == 3
