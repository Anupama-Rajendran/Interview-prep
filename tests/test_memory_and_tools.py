"""
tests/test_memory.py — Memory and chat history tests
"""
import pytest
from src.memory.chat_history import (
    append_message, get_agent_history, to_anthropic_messages,
    build_context_for_agent, get_last_n,
)
from src.memory.state import AgentName


def test_append_message_immutable():
    """append_message must not mutate the original list."""
    original = []
    result = append_message(original, role="agent", content="Hello", agent="hr_specialist")
    assert len(original) == 0
    assert len(result) == 1


def test_append_message_fields():
    history = append_message([], role="user", content="My answer")
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "My answer"
    assert "timestamp" in history[0]


def test_get_agent_history_filters_correctly():
    history = []
    history = append_message(history, "agent", "Q1", agent="hr_specialist")
    history = append_message(history, "user", "A1")
    history = append_message(history, "agent", "Q2", agent="hiring_manager")

    hr_msgs = get_agent_history(history, "hr_specialist")
    assert len(hr_msgs) == 1
    assert hr_msgs[0]["content"] == "Q1"


def test_to_anthropic_messages_maps_roles():
    history = []
    history = append_message(history, "agent", "Ask something", agent="hr_specialist")
    history = append_message(history, "user", "My response")

    result = to_anthropic_messages(history)
    assert result[0]["role"] == "assistant"
    assert result[1]["role"] == "user"


def test_to_anthropic_messages_strips_system():
    history = []
    history = append_message(history, "system", "System context")
    history = append_message(history, "agent", "Q", agent="hr_specialist")

    result = to_anthropic_messages(history, include_system=False)
    assert len(result) == 1  # system stripped
    assert result[0]["role"] == "assistant"


def test_get_last_n():
    history = [{"role": "user", "content": str(i)} for i in range(20)]
    result = get_last_n(history, 5)
    assert len(result) == 5
    assert result[-1]["content"] == "19"


def test_build_context_limits_messages():
    history = []
    for i in range(30):
        role = "agent" if i % 2 == 0 else "user"
        history = append_message(history, role, f"msg {i}", agent="hr_specialist" if role == "agent" else None)

    context = build_context_for_agent(history, "hr_specialist", max_messages=10)
    assert len(context) <= 10


"""
tests/test_tools.py — Parser and evaluator tests
"""
import pytest
from src.tools.parser import _extract_skills, _extract_experience_years, parse_resume, parse_job_description
from src.tools.evaluator import heuristic_score, aggregate_scores, score_to_grade


class TestParser:
    def test_extract_skills_finds_python(self):
        text = "I have worked with Python and React for 3 years."
        skills = _extract_skills(text)
        assert "python" in skills
        assert "react" in skills

    def test_extract_experience_years_pattern(self):
        text = "I have 5 years of experience in software development."
        years = _extract_experience_years(text)
        assert years == 5

    def test_extract_experience_years_plus_pattern(self):
        text = "Candidate with 7+ years experience"
        assert _extract_experience_years(text) == 7

    def test_extract_experience_returns_zero_if_none(self):
        assert _extract_experience_years("No experience mentioned here") == 0

    def test_parse_resume_missing_file(self):
        result = parse_resume("/nonexistent/path/resume.pdf")
        assert result["parse_error"] is not None
        assert result["skills"] == []

    def test_parse_jd_from_raw_text(self):
        jd_text = """
        Position: Senior Python Developer
        Required skills: Python, Django, PostgreSQL, Docker
        Responsibilities: Build APIs, Review code, Mentor juniors
        """
        result = parse_job_description(jd_text)
        assert "python" in result["required_skills"]
        assert result["parse_error"] is None


class TestEvaluator:
    def test_heuristic_score_empty_answer(self):
        scores = heuristic_score("")
        assert scores["clarity"] == 1.0

    def test_heuristic_score_short_answer(self):
        scores = heuristic_score("yes")
        assert scores["clarity"] <= 5.0

    def test_heuristic_score_confident_answer(self):
        answer = " ".join(["I led a team"] * 15)
        scores = heuristic_score(answer)
        assert scores["confidence"] >= 6.0

    def test_heuristic_score_hedging_lowers_confidence(self):
        answer = "I think maybe perhaps I sort of worked on something kind of similar."
        scores = heuristic_score(answer)
        assert scores["confidence"] < 6.0

    def test_aggregate_scores_empty(self):
        result = aggregate_scores([])
        assert result["overall"] == 0.0

    def test_aggregate_scores_calculates_average(self):
        scores = [
            {"overall": 8.0, "clarity": 8, "relevance": 8, "confidence": 8},
            {"overall": 6.0, "clarity": 6, "relevance": 6, "confidence": 6},
        ]
        result = aggregate_scores(scores)
        assert result["overall"] == 7.0

    def test_score_to_grade(self):
        assert score_to_grade(9.5) == "A+"
        assert score_to_grade(8.0) == "A"
        assert score_to_grade(7.0) == "B+"
        assert score_to_grade(3.0) == "F"


"""
tests/test_orchestrator.py — Orchestration and failure recovery tests
"""
import pytest
from unittest.mock import patch, MagicMock
from src.memory.state import AgentName, SessionStatus


class TestFailureRecovery:
    def test_failed_agents_list_populated_on_failure(self):
        """When an ask node fails, the graph node catches it and populates failed_agents."""
        from src.agents.hr_agent import HRAgent
        from src.orchestration.graph import node_hr_ask
        agent = HRAgent()
        state = {
            "session_id": "test",
            "failed_agents": [],
            "error_log": [],
            "conversation_history": [],
            "current_question_index": 0,
            "agent_memories": {AgentName.HR.value: {}},
            "jd_data": {"job_title": "Engineer", "required_skills": []},
            "resume_data": {"skills": [], "experience_years": 0},
            "questions_per_round": 2,
            "experience_level": "mid",
            "scores": {},
            "handoffs": [],
            "status": "hr_round",
            "mode": "full",
        }
        with patch.object(agent, "run_ask", side_effect=Exception("Simulated failure")):
            # node_hr_ask uses the module-level _hr_agent, so patch that directly
            import src.orchestration.graph as graph_module
            with patch.object(graph_module._hr_agent, "run_ask", side_effect=Exception("Simulated failure")):
                result = node_hr_ask(state)

        assert AgentName.HR.value in result["failed_agents"]
        assert len(result["error_log"]) == 1

    def test_system_message_added_on_agent_failure(self):
        """A user-visible system message is added when an ask node fails."""
        from src.orchestration.graph import node_hr_ask
        import src.orchestration.graph as graph_module
        state = {
            "session_id": "test",
            "failed_agents": [],
            "error_log": [],
            "conversation_history": [],
            "current_question_index": 0,
            "agent_memories": {AgentName.HR.value: {}},
            "jd_data": {"job_title": "Engineer", "required_skills": []},
            "resume_data": {"skills": [], "experience_years": 0},
            "questions_per_round": 2,
            "experience_level": "mid",
            "scores": {},
            "handoffs": [],
            "status": "hr_round",
            "mode": "full",
        }
        with patch.object(graph_module._hr_agent, "run_ask", side_effect=Exception("boom")):
            result = node_hr_ask(state)

        system_msgs = [m for m in result["conversation_history"] if m["role"] == "system"]
        assert len(system_msgs) > 0
        assert "skipped" in system_msgs[0]["content"].lower() or "issue" in system_msgs[0]["content"].lower()
