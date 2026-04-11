# InterviewAI — Multi-Agent Interview Preparation System

> A multi-agent mock interview system built with **LangGraph** and **Claude (Anthropic)**.
> Four specialised AI agents take you through a full interview panel, evaluate your answers
> against industry rubrics, and deliver a personalised coaching report.

---

## Table of Contents

1. [What It Does](#what-it-does)
2. [Architecture](#architecture)
3. [Agents](#agents)
4. [Features](#features)
5. [Project Structure](#project-structure)
6. [Quick Start](#quick-start)
7. [Configuration](#configuration)
8. [Interview Modes](#interview-modes)
9. [Scoring Rubrics](#scoring-rubrics)
10. [MCP Server](#mcp-server)
11. [Voice Mode](#voice-mode)
12. [Web Search Enrichment](#web-search-enrichment)
13. [Session Recovery](#session-recovery)
14. [Running Tests](#running-tests)
15. [Tech Stack](#tech-stack)

---

## What It Does

InterviewAI runs a realistic mock job interview with four AI agents:

| Agent | Role | Focus |
|---|---|---|
| **HR Specialist** | First round screening | Availability, culture fit, motivation, logistics |
| **Hiring Manager** | Behavioral round | STAR stories, leadership, conflict resolution |
| **Technical Expert** | Technical round | Stack depth, system design, problem solving |
| **Feedback Coach** | Debrief and coaching | Scores, gaps, model answers, next steps |

You can run a **full panel** (all three rounds) or any single round in isolation.
After the interview the Feedback Coach delivers a detailed report with weighted scores,
specific observations from your answers, and actionable improvement tips.

---

## Architecture

### Ask / Wait Node Design

Each interview agent is split into **two LangGraph nodes** to prevent question regeneration on resume:

```
parse_documents
      |
      v
  hr_ask --> hr_wait --|
    ^                  |  (loop until n questions answered)
    |------------------|
      | (round complete)
      v
  hm_ask --> hm_wait --|
    ^                  |
    |------------------|
      |
      v
 tech_ask --> tech_wait --|
    ^                     |
    |---------------------|
      |
      v
  feedback --> END
```

**Why two nodes per agent?**
LangGraph re-runs the entire node from scratch when a user submits an answer
(`Command(resume=value)`). With a single-node loop, this regenerates the same
question on every resume. Splitting into `ask` (generates and commits the question
to the checkpoint) and `wait` (calls `interrupt()`, collects the answer) means the
question is already saved before the interrupt — no regeneration on resume.

### State Flow

```
User Input (Streamlit UI or MCP tools)
        |
        v
  orchestrator.py          <- public API used by both app.py and mcp_server.py
        |
        v
  LangGraph Graph          <- ask/wait node pairs per agent
        |
        v
  SQLite Checkpoint        <- full state saved after every node
        |
        v
  Claude API (Anthropic)   <- question generation + answer evaluation
```

### Failure Resilience

| Layer | Mechanism |
|---|---|
| **Agent retry** | Exponential backoff via `tenacity` (3 attempts, 1-10s wait) |
| **Checkpoint** | SQLite saves full state after every node — resumes from exact failure point |
| **Graceful degradation** | Failed agent is logged and skipped; interview continues with remaining agents |

---

## Agents

### HR Specialist
- Reads resume + JD for role context
- Uses company research (DuckDuckGo) for culture-specific questions
- Asks about availability, compensation, work authorization, motivation
- **Memory rule:** Never re-asks about salary once mentioned
- **Rubric:** Enthusiasm, company knowledge, communication clarity, professionalism

### Hiring Manager
- Receives structured handoff from HR (topics covered, candidate preferences, flags)
- Behavioral questions using STAR framework
- Assesses leadership, collaboration, conflict resolution
- **Memory rule:** Skips logistics already covered by HR
- **Rubric:** STAR completeness, empathy, resilience, ownership of results

### Technical Expert
- Receives handoff from Hiring Manager (weak areas to probe)
- Questions calibrated to experience level (junior / mid / senior)
- Uses company tech stack hints from web search to ask relevant questions
- **Memory rule:** Tracks strong topics to avoid re-testing proven competencies
- **Rubric:** Technical depth, trade-off reasoning, practical application

### Feedback Coach
- Reads full transcript from all conducted rounds
- Computes weighted overall score (Technical 40%, Behavioral 40%, HR 20%)
- Generates 3 specific strengths and 3 improvement areas from actual answers
- Provides model answers for weak responses
- **Mode-aware:** HR-only sessions never receive STAR or technical tips

---

## Features

| Feature | Details |
|---|---|
| **Multi-agent pipeline** | HR -> Hiring Manager -> Technical -> Feedback |
| **Interview modes** | Full panel, HR only, Behavioral only, Technical only |
| **Questions per round** | Configurable 2-5 questions per agent |
| **Resume and JD upload** | PDF, DOCX, TXT — parsed and used to personalise questions |
| **Company research** | DuckDuckGo searches for company culture and tech stack (no API key needed) |
| **Voice mode** | Agents speak questions (OpenAI TTS); answer by mic (Whisper STT) |
| **Session recovery** | Paste a session ID to resume after page refresh or crash |
| **MCP server** | Run interviews directly in Claude Code or Claude Desktop — no browser needed |
| **SQLite MCP** | Query past sessions from Claude Code chat |
| **Weighted scoring** | Tech 40% + Behavioral 40% + HR 20% for full panel |
| **Rubric-grounded feedback** | Each round scored against industry rubric |

---

## Project Structure

```
interview-prep/
|-- .env.example                   # Environment variable template
|-- .mcp.json                      # MCP server config (interview-ai + interview-db)
|-- requirements.txt
|-- checkpoints.db                 # SQLite session storage (auto-created on first run)
|
|-- data/
|   |-- resumes/                   # Uploaded resume files (PDF/DOCX/TXT)
|   `-- jds/                       # Uploaded job description files
|
|-- src/
|   |-- app.py                     # Streamlit frontend (setup -> interview -> feedback)
|   |-- orchestrator.py            # Public API: create_session, submit_answer, get_feedback
|   |-- mcp_server.py              # MCP server — exposes 5 interview tools
|   |
|   |-- agents/
|   |   |-- base_agent.py          # Abstract base: LLM calls, retry, memory helpers
|   |   |-- hr_agent.py            # HR Specialist — run_ask + run_wait nodes
|   |   |-- manager_agent.py       # Hiring Manager — run_ask + run_wait nodes
|   |   |-- technical_agent.py     # Technical Expert — run_ask + run_wait nodes
|   |   `-- feedback_agent.py      # Feedback Coach — generates coaching report
|   |
|   |-- memory/
|   |   |-- state.py               # InterviewState TypedDict + AgentMemory dataclass
|   |   `-- chat_history.py        # Transcript helpers (append, build context, summarise)
|   |
|   |-- orchestration/
|   |   `-- graph.py               # LangGraph graph: nodes, edges, conditional routing
|   |
|   `-- tools/
|       |-- parser.py              # Resume + JD file parsing (PDF, DOCX, TXT)
|       |-- evaluator.py           # Score-to-label helpers (A/B/C grade)
|       |-- voice.py               # OpenAI TTS + Whisper STT for voice mode
|       `-- web_search.py          # DuckDuckGo company context enrichment
|
|-- templates/
|   |-- hr_system_prompt.txt
|   |-- manager_system_prompt.txt
|   |-- technical_system_prompt.txt
|   `-- feedback_system_prompt.txt
|
`-- tests/
    |-- test_agents.py
    |-- test_orchestrator.py
    |-- test_memory.py
    `-- test_tools.py
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- An [Anthropic API key](https://console.anthropic.com/settings/keys) (free to create)
- Node.js — only needed for the SQLite MCP server (optional)

### Setup

```bash
# 1. Clone
git clone https://github.com/yourname/interview-ai
cd interview-ai

# 2. Create virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Open .env and add your ANTHROPIC_API_KEY
```

### Run

```bash
streamlit run src/app.py
```

Opens at **http://localhost:8501**

### Setup form fields

| Field | Required | Notes |
|---|---|---|
| Job title | Yes | e.g. "Senior Data Analyst" |
| Company name | Optional | Enables company-specific questions via DuckDuckGo |
| Experience level | Yes | Junior / Mid / Senior |
| Skills | Yes | Comma-separated: "Python, SQL, dbt" |
| Interview mode | Yes | Full / HR only / Behavioral only / Technical only |
| Questions per round | Yes | 2-5 (default 3) |
| Resume upload | Optional | PDF, DOCX, or TXT |
| Job description upload | Optional | PDF or TXT |

---

## Configuration

All settings live in `.env` (copy from `.env.example`):

```env
# Required
ANTHROPIC_API_KEY=sk-ant-...

# Voice mode (optional) — needed for mic recording and agent speech
OPENAI_API_KEY=sk-...

# Model
MODEL_NAME=claude-sonnet-4-20250514
MAX_TOKENS=1024

# Resilience
MAX_RETRIES=3
AGENT_TIMEOUT_SECONDS=30

# Storage
CHECKPOINT_DB_PATH=./checkpoints.db

# Interview defaults
QUESTIONS_PER_ROUND=3
```

Web search (DuckDuckGo) requires **no API key** — it works automatically once
`ddgs` is installed (included in `requirements.txt`).

---

## Interview Modes

| Mode | Agents | Duration |
|---|---|---|
| `full` | HR -> Hiring Manager -> Technical | ~20-30 min |
| `hr` | HR Specialist only | ~10 min |
| `hm` | Hiring Manager only | ~10 min |
| `tech` | Technical Expert only | ~10 min |

---

## Scoring Rubrics

### HR Screening — 20% weight in full panel

| Score | Criteria |
|---|---|
| 9-10 Superior | Enthusiastic, researched company, values-aligned, clear goals, professional |
| 6-8 Satisfactory | Meets basics, professional, understands the role |
| 3-5 Needs work | Vague, limited prep, unclear motivation |
| 1-2 Unsatisfactory | Unprepared, unprofessional, unrealistic expectations |

### Behavioral STAR — 40% weight

| Score | Criteria |
|---|---|
| 9-10 Superior | Concrete STAR example, measurable result, empathy and resilience demonstrated |
| 6-8 Satisfactory | Relevant example, most STAR elements present |
| 3-5 Needs work | Vague, missing STAR structure |
| 1-2 Unsatisfactory | No real example, blames others, no self-awareness |

### Technical — 40% weight

| Score | Criteria |
|---|---|
| 9-10 Superior | Deep understanding, trade-off reasoning, edge-case awareness |
| 6-8 Satisfactory | Core concepts correct, applies knowledge with minor gaps |
| 3-5 Needs work | Surface-level, cannot explain "why" |
| 1-2 Unsatisfactory | Little knowledge of fundamentals |

**Overall score formula (full panel):**
```
Overall = (HR x 0.20) + (Behavioral x 0.40) + (Technical x 0.40)
```

---

## MCP Server

InterviewAI includes two MCP servers configured in `.mcp.json`.

### 1. `interview-ai` — Run interviews in Claude Code / Claude Desktop

No browser needed. Five tools available directly in chat:

| Tool | Description |
|---|---|
| `create_session` | Start a new interview — returns the first question |
| `submit_answer` | Send your answer — returns next question or completion notice |
| `get_feedback` | Full coaching report for a completed session |
| `get_status` | Current agent, question, and scores for any session |
| `list_sessions` | All past sessions with scores and status |

**Example conversation in Claude Code:**

```
You:    create_session job_title="Data Analyst" company_name="Google"
        skills="Python, SQL, dbt" mode="hr"

Claude: HR Specialist: Welcome! Google is known for being highly data-driven.
        Can you walk me through your background and what draws you to this role?

You:    submit_answer session_id="01KNX..." answer="I have 3 years of experience..."

Claude: HR Specialist: Tell me about your availability and notice period.
```

**For Claude Desktop** — add to `claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "interview-ai": {
      "command": "python",
      "args": ["-m", "src.mcp_server"],
      "cwd": "/absolute/path/to/interview-ai"
    }
  }
}
```

### 2. `interview-db` — Query session database

Uses `@modelcontextprotocol/server-sqlite` (requires Node.js).
Configured automatically via `.mcp.json` when the project is open in Claude Code.

Ask questions like:
- *"How many sessions are in the database?"*
- *"What was my last session's status and score?"*

---

## Voice Mode

Enable from the **sidebar toggle** (requires `OPENAI_API_KEY` in `.env`).

| Feature | Technology |
|---|---|
| Agent speaks questions | OpenAI TTS |
| Record your answer | `audio-recorder-streamlit` (in-browser mic) |
| Transcribe speech to text | OpenAI Whisper |

**Per-agent voices:**

| Agent | Voice |
|---|---|
| HR Specialist | Nova |
| Hiring Manager | Onyx |
| Technical Expert | Echo |
| Feedback Coach | Shimmer |

After recording, your transcript appears in an editable text area so you can
correct any transcription errors before submitting.

---

## Web Search Enrichment

Before the interview starts, the app searches DuckDuckGo for live company context.
**No API key required.**

**What it searches:**
- `{company} company culture engineering values {job_title}`
- `{company} tech stack technology {job_title}`

**How agents use it:**
- HR Specialist — culture and values context for fit questions
- Technical Expert — real tech stack hints to prioritise relevant skills

**Requires:** Company name entered in the setup form.

**Verify it ran** — check the terminal output:
```
[info] ddg_search_ok        query="Google company culture Data Analyst"   result_count=3
[info] jd_enriched          company=Google   tech_hints=["BigQuery","Python","Go"]
```

---

## Session Recovery

Every state change is checkpointed to `checkpoints.db`.

To resume after a page refresh or crash:
1. Copy the **Session ID** shown at the top of the interview screen
2. Paste it into the **"Restore a session"** box in the sidebar
3. Click **Restore**

The interview resumes from the exact question where it stopped.

---

## Running Tests

```bash
# All tests
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov-report=term-missing

# Single module
pytest tests/test_agents.py -v
```

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | Claude via Anthropic SDK |
| Orchestration | LangGraph (ask/wait node pairs + SQLite checkpointing) |
| Frontend | Streamlit |
| MCP server | `mcp` Python SDK (FastMCP) |
| Voice STT | OpenAI Whisper |
| Voice TTS | OpenAI TTS |
| Web search | DuckDuckGo via `ddgs` — no API key required |
| Document parsing | PyMuPDF, python-docx, pdfplumber |
| Retry logic | tenacity |
| Logging | structlog |
| Session IDs | python-ulid |
