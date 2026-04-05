# InterviewAI — Multi-Agent Interview Preparation System

> A production-grade, fault-tolerant multi-agent system built with **LangGraph** for orchestration,
> featuring automatic failure recovery, structured inter-agent communication, and persistent memory.

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Architecture](#architecture)
3. [Failure Resilience Design](#failure-resilience-design)
4. [Agent Responsibilities](#agent-responsibilities)
5. [Memory Management](#memory-management)
6. [Inter-Agent Communication Protocol](#inter-agent-communication-protocol)
7. [Project Structure](#project-structure)
8. [Quick Start](#quick-start)
9. [Configuration](#configuration)
10. [Running Tests](#running-tests)
11. [API Reference](#api-reference)

---

## System Overview

InterviewAI simulates a real job interview panel using four specialized AI agents:

| Agent | Role | Focus |
|---|---|---|
| **HR Specialist** | Screening & Culture | Logistics, culture fit, background |
| **Hiring Manager** | Behavioral & Vision | Leadership, goals, team alignment |
| **Technical Expert** | Hard Skills | Stack depth, system design, coding |
| **Feedback Coach** | Debrief & Coaching | Scores, gaps, improvement plan |

The system is designed around **three core principles**:
- **Reliability**: Every agent failure is caught, logged, and recovered from automatically
- **Memory**: Agents share a structured context so no question is repeated and each agent builds on prior responses
- **Security**: API keys in `.env`, inputs sanitized, session data isolated per user

---

## Architecture

```
User Input
    │
    ▼
┌─────────────────────────────────────────────────┐
│              LangGraph Orchestrator              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐       │
│  │  HR Node │→ │  HM Node │→ │Tech Node │       │
│  └──────────┘  └──────────┘  └──────────┘       │
│       │              │             │             │
│       └──────────────┴─────────────┘             │
│                      │                           │
│              ┌───────────────┐                   │
│              │ Feedback Node │                   │
│              └───────────────┘                   │
│                                                  │
│  ┌──────────────────────────────────────────┐   │
│  │           Shared State (Redis)           │   │
│  │  conversation_history | agent_scores     │   │
│  │  resume_data | jd_data | session_meta    │   │
│  └──────────────────────────────────────────┘   │
└─────────────────────────────────────────────────┘
```

### LangGraph State Machine

```
[START] → parse_documents
              │
              ▼
         [hr_interview] ←── retry on failure (max 3)
              │
              ▼
         [hm_interview] ←── retry on failure (max 3)
              │
              ▼
        [tech_interview] ←── retry on failure (max 3)
              │
              ▼
       [generate_feedback]
              │
              ▼
           [END]
```

Each node can transition to `[error_recovery]` on failure, which checkpoints
state and resumes from the last successful step.

---

## Failure Resilience Design

This is the most critical design decision in the system. We handle failure at **three layers**:

### Layer 1 — Agent-level retry
Each agent call is wrapped in an exponential backoff retry decorator:
```
Attempt 1 → wait 1s → Attempt 2 → wait 2s → Attempt 3 → CHECKPOINT
```

### Layer 2 — LangGraph Checkpointing
LangGraph's built-in `SqliteSaver` (or `RedisSaver` in production) saves the full
graph state after every successful node. If the process crashes mid-interview,
the next run loads the checkpoint and resumes from the exact question that failed.

### Layer 3 — Graceful Degradation
If an agent fails all retries, the orchestrator:
1. Logs the full error with context
2. Inserts a human-readable error message into the conversation
3. Skips to the next agent rather than crashing the whole session
4. Marks the failed section in the feedback report

---

## Agent Responsibilities

### HR Specialist (`hr_agent.py`)
- Reads resume + JD from parsed context
- Asks about availability, compensation, work authorization
- Culture fit and team dynamics questions
- **Memory rule**: Never re-ask about salary range once mentioned

### Hiring Manager (`manager_agent.py`)
- Receives HR summary before starting
- Behavioral questions using STAR framework
- Career trajectory and leadership questions
- **Memory rule**: References specific experiences from HR round

### Technical Expert (`technical_agent.py`)
- Receives skills list from parsed resume
- Generates role-specific technical questions dynamically
- Follows up on weak answers, skips topics already proven strong
- **Memory rule**: Tracks which topics were assessed and scores per topic

### Feedback Coach (`feedback_agent.py`)
- Reads the full transcript from all three rounds
- Scores each answer on Clarity (1-10), Relevance (1-10), Confidence (1-10)
- Identifies top 3 improvement areas
- Generates model answers for weak responses

---

## Memory Management

Shared state is a typed Python dataclass (`InterviewState`) stored in LangGraph's
state graph. Every agent reads from and writes to this shared object:

```python
@dataclass
class InterviewState:
    session_id: str
    resume_data: ResumeData
    jd_data: JobDescriptionData
    conversation_history: list[Message]   # Full transcript
    agent_memories: dict[str, AgentMemory]  # Per-agent working memory
    scores: dict[str, RoundScore]
    current_agent: str
    current_question_index: int
    retry_count: int
    failed_agents: list[str]
    status: SessionStatus
```

`AgentMemory` per agent stores:
- Topics already covered (to avoid repetition)
- Candidate's stated preferences (salary, location, etc.)
- Weak areas flagged for follow-up
- Last error if any

---

## Inter-Agent Communication Protocol

Agents don't call each other directly. They communicate through **structured handoff messages**
written into the shared state. Format:

```json
{
  "from_agent": "hr_specialist",
  "to_agent": "hiring_manager",
  "timestamp": "2026-04-04T10:23:00Z",
  "summary": "Candidate confirmed 3 months notice period. Open to relocation. Expected salary $120k.",
  "flags": ["strong_communication", "unclear_on_leadership"],
  "topics_covered": ["availability", "compensation", "work_style"],
  "recommended_focus": ["leadership_experience", "team_conflict_resolution"]
}
```

This ensures the Hiring Manager never asks "when can you start?" because HR already has it.

---

## Project Structure

```
interview-prep/
├── data/
│   ├── resumes/          # Uploaded resume files (PDF/TXT)
│   └── jds/              # Job description files
├── src/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py         # Abstract base with retry logic
│   │   ├── hr_agent.py
│   │   ├── manager_agent.py
│   │   ├── technical_agent.py
│   │   └── feedback_agent.py
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── parser.py             # JD + Resume extraction
│   │   └── evaluator.py          # Answer scoring logic
│   ├── memory/
│   │   ├── __init__.py
│   │   ├── state.py              # InterviewState dataclass
│   │   └── chat_history.py       # Transcript management
│   ├── orchestration/
│   │   ├── __init__.py
│   │   ├── graph.py              # LangGraph graph definition
│   │   └── checkpointer.py       # Failure recovery logic
│   └── app.py                    # Streamlit frontend
├── templates/
│   ├── hr_system_prompt.txt
│   ├── manager_system_prompt.txt
│   ├── technical_system_prompt.txt
│   └── feedback_system_prompt.txt
├── tests/
│   ├── __init__.py
│   ├── test_agents.py
│   ├── test_orchestrator.py
│   ├── test_memory.py
│   └── test_tools.py
├── docs/
│   └── architecture.md
├── .env.example
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Clone and enter directory
git clone <your-repo>
cd interview-prep

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

# 5. Run the app
streamlit run src/app.py
```

---

## Configuration

All configuration is in `.env`:

```
ANTHROPIC_API_KEY=your_key_here
MODEL_NAME=claude-sonnet-4-20250514
MAX_RETRIES=3
RETRY_DELAY_SECONDS=1
CHECKPOINT_DB_PATH=./checkpoints.db
LOG_LEVEL=INFO
QUESTIONS_PER_ROUND=3
```

---

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src --cov-report=term-missing

# Run a specific test file
pytest tests/test_agents.py -v
```

---

## API Reference

### `POST /session/start`
Start a new interview session.

**Body:**
```json
{
  "job_title": "Senior Engineer",
  "experience_level": "senior",
  "skills": ["Python", "React"],
  "mode": "full"
}
```

### `POST /session/{id}/answer`
Submit an answer to the current question.

### `GET /session/{id}/state`
Get the current session state (for resume after failure).

### `GET /session/{id}/feedback`
Get the full feedback report (available after interview completion).
