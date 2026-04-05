# Architecture Deep Dive

## Why LangGraph?

We chose **LangGraph** over CrewAI and AutoGen for three reasons:

| Concern | LangGraph | CrewAI | AutoGen |
|---|---|---|---|
| Checkpointing built-in | ✅ SQLite/Redis | ❌ manual | ❌ manual |
| Typed state | ✅ TypedDict | ❌ dict | ❌ dict |
| Conditional routing | ✅ first-class | ⚠️ limited | ⚠️ limited |
| Resume from failure | ✅ automatic | ❌ restart | ❌ restart |
| Production maturity | ✅ LangChain-backed | ⚠️ early | ⚠️ early |

## Failure Modes & Mitigations

| Failure | Detection | Mitigation |
|---|---|---|
| API timeout | `tenacity` retry (3x, exponential backoff) | Retry → checkpoint → skip |
| Malformed JSON from LLM | `try/except json.loads` | Return hardcoded defaults |
| Duplicate question | `AgentMemory.has_asked()` | Regenerate up to 3 times |
| Complete agent failure | `failed_agents` list in state | Skip agent, note in report |
| Process crash mid-session | LangGraph SQLite checkpoint | Restore via session ID |
| Context window overflow | `build_context_for_agent(max=20)` | Sliding window trim |

## State Flow Diagram

```
InterviewState (TypedDict)
│
├── Immutable fields (set at creation, never changed)
│   ├── session_id
│   ├── created_at
│   └── mode
│
├── Input data (set by parse_documents node)
│   ├── resume_data
│   └── jd_data
│
├── Conversation (append-only — never mutate, always extend)
│   ├── conversation_history  [ Message, ... ]
│   └── handoffs              [ HandoffMessage, ... ]
│
├── Per-agent memory (each agent owns one key)
│   └── agent_memories: {
│       "hr_specialist":    AgentMemory,
│       "hiring_manager":   AgentMemory,
│       "technical_expert": AgentMemory,
│       "feedback_coach":   AgentMemory
│   }
│
├── Orchestration control (read by conditional edges)
│   ├── current_agent
│   ├── current_question_index
│   ├── retry_count
│   └── failed_agents
│
└── Output (written by feedback_agent)
    └── feedback_report
```

## Security Considerations

1. **API Key isolation** — loaded from `.env` via `python-dotenv`, never hardcoded
2. **Input sanitisation** — file paths validated before open(); text truncated at 3000 chars
3. **Session isolation** — LangGraph uses `thread_id` (ULID) to namespace all state; no cross-session bleed
4. **No PII logging** — structlog logs are structured JSON; answer content is never logged at INFO level
5. **File upload sandboxing** — uploaded files saved to `data/resumes/` and `data/jds/` only

## Day-by-Day Build Plan (7 days)

| Day | Goal | Files |
|---|---|---|
| 1 | State model + memory + parser | `state.py`, `chat_history.py`, `parser.py` |
| 2 | Base agent + HR agent | `base_agent.py`, `hr_agent.py` |
| 3 | HM + Tech agents + templates | `manager_agent.py`, `technical_agent.py`, `templates/` |
| 4 | Feedback agent + graph | `feedback_agent.py`, `graph.py` |
| 5 | Orchestrator + checkpointer | `orchestrator.py`, `checkpointer.py` |
| 6 | Streamlit frontend | `app.py` |
| 7 | Tests + documentation + polish | `tests/`, `README.md` |
