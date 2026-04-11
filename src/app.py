"""
src/app.py
═══════════════════════════════════════════════════════════════════════════════
Streamlit Frontend for InterviewAI.

Screens:
  1. Setup     — job title, skills, resume upload, mode selection
  2. Interview — chat UI with agent persona indicators
  3. Feedback  — full coaching report with scores and tips

Session recovery:
  On page refresh, if a session_id is in st.session_state, the app reloads
  the checkpoint from SQLite and resumes exactly where it left off.
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.orchestrator import (
    create_session,
    submit_answer,
    get_session_state,
    get_current_question,
    is_complete,
)
from src.memory.state import AgentName
from src.tools.evaluator import score_to_label, score_to_grade
from src.tools.voice import (
    is_voice_available,
    transcribe_audio,
    text_to_speech,
    audio_to_html,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="InterviewAI",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .agent-hm  { color: #e8c97a; font-weight: 600; }
  .agent-hr  { color: #7ac4e8; font-weight: 600; }
  .agent-te  { color: #a87ae8; font-weight: 600; }
  .agent-fc  { color: #7ae8b4; font-weight: 600; }
  .score-big { font-size: 48px; font-weight: 700; }
  .tip-box   { background: #1e2026; border-left: 3px solid #7ae8b4;
               padding: 10px 14px; border-radius: 4px; margin: 8px 0; }
  .error-box { background: #1f0e0e; border-left: 3px solid #e24b4a;
               padding: 10px 14px; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ── Agent display config ───────────────────────────────────────────────────────
AGENT_CONFIG = {
    "hr_specialist": {
        "label": "HR Specialist",
        "emoji": "👔",
        "css_class": "agent-hr",
        "color": "#7ac4e8",
    },
    "hiring_manager": {
        "label": "Hiring Manager",
        "emoji": "🏢",
        "css_class": "agent-hm",
        "color": "#e8c97a",
    },
    "technical_expert": {
        "label": "Technical Expert",
        "emoji": "💻",
        "css_class": "agent-te",
        "color": "#a87ae8",
    },
    "feedback_coach": {
        "label": "Feedback Coach",
        "emoji": "📊",
        "css_class": "agent-fc",
        "color": "#7ae8b4",
    },
}

# ── Session state init ─────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "session_id": None,
        "interview_state": None,
        "screen": "setup",          # "setup" | "interview" | "feedback"
        "chat_display": [],         # [(role, agent, content)]
        "processing": False,
        # ── Voice ──────────────────────────────────────────────────────────
        "voice_mode": False,        # voice on/off toggle
        "voice_transcript": None,   # pending transcribed answer awaiting review
        "last_audio_hash": None,    # dedup guard — avoid re-processing same audio
        "last_tts_hash": None,      # dedup guard — avoid re-playing same question
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ── Sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## 🎙️ InterviewAI")
        st.markdown("*Multi-agent interview preparation*")
        st.divider()

        if st.session_state.screen == "setup":
            st.markdown("### Setup")
            st.info("Configure your session on the right →")

        elif st.session_state.screen == "interview":
            state = st.session_state.interview_state
            if state:
                current = state.get("current_agent", "")
                cfg = AGENT_CONFIG.get(current, {})
                st.markdown(f"### {cfg.get('emoji','')} Current Agent")
                st.markdown(
                    f"<span class='{cfg.get('css_class','')}' style='font-size:18px'>"
                    f"{cfg.get('label','')}</span>",
                    unsafe_allow_html=True
                )
                st.divider()

                # Round progress
                mode = state.get("mode", "full")
                agents_in_mode = {
                    "full": ["hr_specialist", "hiring_manager", "technical_expert"],
                    "hr":   ["hr_specialist"],
                    "hm":   ["hiring_manager"],
                    "tech": ["technical_expert"],
                }
                for agent_key in agents_in_mode.get(mode, []):
                    cfg2 = AGENT_CONFIG[agent_key]
                    scores = state.get("scores", {})
                    if agent_key in scores:
                        score = scores[agent_key].get("overall", 0)
                        st.markdown(f"{cfg2['emoji']} **{cfg2['label']}** — {score}/10")
                    elif agent_key == current:
                        st.markdown(f"{cfg2['emoji']} **{cfg2['label']}** — *In progress...*")
                    else:
                        st.markdown(f"{cfg2['emoji']} {cfg2['label']} — pending")

                st.divider()
                failed = state.get("failed_agents", [])
                if failed:
                    st.markdown("⚠️ **Recovered from:**")
                    for f in failed:
                        st.markdown(f"- {AGENT_CONFIG.get(f, {}).get('label', f)}")

        # Voice mode toggle
        st.divider()
        st.markdown("#### 🎙️ Voice Mode")
        if is_voice_available():
            voice_on = st.toggle("Enable voice", value=st.session_state.voice_mode)
            if voice_on != st.session_state.voice_mode:
                st.session_state.voice_mode = voice_on
                st.session_state.last_tts_hash = None   # re-play on mode switch
                st.rerun()
            if st.session_state.voice_mode:
                st.caption("Agents speak their questions. Reply by mic or text.")
        else:
            st.caption("Add `OPENAI_API_KEY` to `.env` to enable voice mode.")

        # Resume session input
        st.divider()
        st.markdown("#### Restore a session")
        resume_id = st.text_input("Session ID", placeholder="paste session ID here")
        if st.button("Restore") and resume_id:
            _restore_session(resume_id)


def _restore_session(session_id: str):
    """Load a session from checkpoint."""
    state = get_session_state(session_id)
    if state:
        st.session_state.session_id = session_id
        st.session_state.interview_state = state
        st.session_state.screen = "feedback" if is_complete(state) else "interview"
        # Rebuild chat display from history
        st.session_state.chat_display = []
        for msg in state.get("conversation_history", []):
            if msg["role"] == "system":
                continue
            st.session_state.chat_display.append(
                (msg["role"], msg.get("agent"), msg["content"])
            )
        st.success(f"Session restored: {session_id[:8]}...")
        st.rerun()
    else:
        st.error("Session not found.")


# ── Voice helpers ──────────────────────────────────────────────────────────────

def _autoplay_latest_question(state: dict) -> None:
    """
    TTS the most recent agent message and autoplay it in the browser.
    Uses a hash dedup guard so the audio only plays once per new question —
    not on every Streamlit re-render.
    """
    if not st.session_state.voice_mode:
        return

    history = state.get("conversation_history", [])
    agent_msgs = [m for m in history if m["role"] == "agent"]
    if not agent_msgs:
        return

    latest = agent_msgs[-1]
    content = latest["content"]
    agent   = latest.get("agent", "hr_specialist")
    q_hash  = hash(content)

    if st.session_state.last_tts_hash == q_hash:
        return  # already played

    try:
        with st.spinner("🔊 Generating audio..."):
            audio_bytes = text_to_speech(content, agent)
        st.markdown(audio_to_html(audio_bytes, autoplay=True), unsafe_allow_html=True)
        st.session_state.last_tts_hash = q_hash
    except Exception as e:
        st.warning(f"Voice playback unavailable: {e}")


def _render_voice_input(state: dict) -> None:
    """
    Render the voice input UI: mic recorder + editable transcript + submit.
    Falls back gracefully to a text field if recording is skipped.
    """
    from audio_recorder_streamlit import audio_recorder

    col_mic, col_answer = st.columns([1, 4])

    with col_mic:
        st.markdown("**🎤 Speak**")
        audio_bytes = audio_recorder(
            text="",
            recording_color="#e87070",
            neutral_color="#6aa36f",
            icon_name="microphone",
            icon_size="2x",
            pause_threshold=2.5,
        )

    # ── Debug info (remove once mic is confirmed working) ──────────────────
    with st.expander("🔧 Mic debug", expanded=False):
        st.write("audio_bytes received:", len(audio_bytes) if audio_bytes else "None")
        st.write("last_audio_hash:", st.session_state.last_audio_hash)
        st.write("voice_transcript:", st.session_state.voice_transcript or "(cleared)")

    # Transcribe only if new audio arrived (hash guard)
    if audio_bytes:
        audio_hash = hash(audio_bytes)
        if audio_hash != st.session_state.last_audio_hash:
            st.session_state.last_audio_hash = audio_hash
            if len(audio_bytes) < 5000:
                # Too short to be a real answer — likely silence or noise
                st.warning("Recording too short — please speak your answer clearly and try again.")
            else:
                with st.spinner("Transcribing your answer..."):
                    try:
                        transcript = transcribe_audio(audio_bytes)
                        if len(transcript.strip()) < 5:
                            st.warning("Could not detect speech. Please try again or type your answer below.")
                        else:
                            st.session_state.voice_transcript = transcript
                    except Exception as e:
                        st.error(f"Transcription failed: {e}")

    with col_answer:
        if st.session_state.voice_transcript:
            # Use a key tied to the transcript so Streamlit creates a fresh
            # widget each time a new recording arrives (prevents stale value).
            transcript_key = f"voice_edit_{hash(st.session_state.voice_transcript)}"
            edited = st.text_area(
                "Your answer — edit if needed, then submit:",
                value=st.session_state.voice_transcript,
                height=100,
                key=transcript_key,
            )
            btn_col, discard_col = st.columns([2, 1])
            with btn_col:
                submit_disabled = st.session_state.processing or len(edited.strip()) < 5
                if st.button("✅ Submit Answer", type="primary", key="voice_submit",
                             disabled=submit_disabled):
                    answer_to_send = edited.strip()
                    # Clear transcript + its widget state before rerun
                    st.session_state.voice_transcript = None
                    st.session_state.last_audio_hash  = None
                    st.session_state.pop(transcript_key, None)
                    _process_answer(answer_to_send, state)
            with discard_col:
                if st.button("🗑️ Discard", key="voice_discard"):
                    st.session_state.voice_transcript = None
                    st.session_state.last_audio_hash  = None
                    st.session_state.pop(transcript_key, None)
                    st.rerun()
        else:
            # Text fallback when mic is not used
            text_ans = st.text_input(
                "Or type your answer:",
                key="voice_text_fallback",
                placeholder="Type here if you prefer not to speak...",
            )
            if st.button("Submit", key="voice_text_submit",
                         disabled=st.session_state.processing) and text_ans.strip():
                # Clear the text input widget state after submit
                st.session_state.pop("voice_text_fallback", None)
                _process_answer(text_ans.strip(), state)


def _process_answer(answer: str, state: dict) -> None:
    """Shared submission logic used by both text and voice input paths."""
    if not answer.strip() or st.session_state.processing:
        return  # Guard: never submit empty or while already processing
    st.session_state.processing = True
    # Only append if this exact answer isn't already the last user message
    # (guards against duplicate display on Streamlit re-renders).
    last_user = next(
        (e for e in reversed(st.session_state.chat_display) if e[0] == "user"), None
    )
    if last_user is None or last_user[2] != answer:
        st.session_state.chat_display.append(("user", None, answer))

    with st.spinner("The panel is reviewing your answer..."):
        try:
            new_state = submit_answer(st.session_state.session_id, answer)
            st.session_state.interview_state = new_state
            st.session_state.last_tts_hash   = None  # allow next question to play

            for msg in new_state["conversation_history"]:
                if msg["role"] == "agent":
                    entry = (msg["role"], msg.get("agent"), msg["content"])
                    if entry not in st.session_state.chat_display:
                        st.session_state.chat_display.append(entry)

            # Switch to feedback screen when the interview is over.
            # is_complete() checks status=="completed", but if FeedbackAgent
            # crashed the status may not have been set — fall back to checking
            # whether the feedback_report exists or the coach is in failed_agents.
            feedback_done = (
                is_complete(new_state)
                or new_state.get("feedback_report") is not None
                or AgentName.FEEDBACK.value in new_state.get("failed_agents", [])
            )
            if feedback_done:
                st.session_state.screen = "feedback"

        except Exception as e:
            st.error(f"Error processing answer: {e}")

    st.session_state.processing = False
    st.rerun()


# ── Screen: Setup ──────────────────────────────────────────────────────────────
def render_setup():
    st.markdown("## Start your mock interview")
    st.markdown("Configure your session below and click **Start Interview**.")

    col1, col2 = st.columns(2)

    with col1:
        job_title    = st.text_input("Job title *", placeholder="e.g. Senior Data Analyst")
        company_name = st.text_input("Company name (optional)",
                                     placeholder="e.g. Stripe, Google, Startup XYZ",
                                     help="Used to research company culture and tech stack so agents ask relevant questions.")
        exp_level = st.selectbox("Your experience level", ["junior", "mid", "senior"],
                                  format_func=lambda x: {"junior": "Junior (0–2 yrs)",
                                                          "mid": "Mid-level (2–5 yrs)",
                                                          "senior": "Senior (5+ yrs)"}[x])
        skills_raw = st.text_input("Your skills (comma-separated)",
                                    placeholder="e.g. React, Node.js, Python, SQL")
        mode = st.selectbox("Interview mode",
                             ["full", "hr", "hm", "tech"],
                             format_func=lambda x: {
                                 "full": "Full panel (HR → HM → Technical)",
                                 "hr":   "HR round only",
                                 "hm":   "Hiring Manager only",
                                 "tech": "Technical round only",
                             }[x])

    with col2:
        q_count = st.slider("Questions per round", min_value=2, max_value=5, value=3)
        resume_file = st.file_uploader("Upload resume (optional)", type=["pdf", "docx", "txt"])
        jd_file = st.file_uploader("Upload job description (optional)", type=["pdf", "txt"])

        st.markdown("---")
        st.markdown("**What to expect:**")
        mode_desc = {
            "full": "3 rounds: HR screening → Behavioral → Technical (~20–30 min)",
            "hr":   "HR screening only: availability, culture fit, background (~10 min)",
            "hm":   "Behavioral round only: STAR questions, leadership (~10 min)",
            "tech": "Technical round only: stack depth, system design (~10 min)",
        }
        st.info(mode_desc.get(mode, ""))

    if st.button("🎙️ Start Interview", type="primary", disabled=not job_title):
        skills = [s.strip() for s in skills_raw.split(",") if s.strip()]

        # Save uploaded files to data/
        resume_path = ""
        jd_path = ""
        if resume_file:
            resume_path = f"./data/resumes/{resume_file.name}"
            Path("./data/resumes").mkdir(parents=True, exist_ok=True)
            with open(resume_path, "wb") as f:
                f.write(resume_file.read())

        if jd_file:
            jd_path = f"./data/jds/{jd_file.name}"
            Path("./data/jds").mkdir(parents=True, exist_ok=True)
            with open(jd_path, "wb") as f:
                f.write(jd_file.read())

        with st.spinner("Starting your interview panel..."):
            try:
                session_id, state = create_session(
                    job_title=job_title,
                    company_name=company_name.strip(),
                    experience_level=exp_level,
                    skills=skills,
                    mode=mode,
                    questions_per_round=q_count,
                    resume_path=resume_path,
                    jd_path=jd_path,
                )
                st.session_state.session_id = session_id
                st.session_state.interview_state = state

                # Build initial chat display
                st.session_state.chat_display = []
                for msg in state.get("conversation_history", []):
                    if msg["role"] == "system":
                        continue
                    st.session_state.chat_display.append(
                        (msg["role"], msg.get("agent"), msg["content"])
                    )

                if is_complete(state):
                    st.session_state.screen = "feedback"
                else:
                    st.session_state.screen = "interview"

                st.rerun()
            except Exception as e:
                st.error(f"Failed to start session: {e}")


# ── Screen: Interview ──────────────────────────────────────────────────────────
def render_interview():
    state = st.session_state.interview_state

    if not state:
        st.warning("No active session. Please start a new one.")
        st.session_state.screen = "setup"
        st.rerun()
        return

    # Session ID display
    sid = st.session_state.session_id
    st.caption(f"Session: `{sid}` — save this ID to restore your session if the page refreshes")

    # Chat messages
    chat_container = st.container(height=500)
    with chat_container:
        for role, agent, content in st.session_state.chat_display:
            if role == "agent":
                cfg = AGENT_CONFIG.get(agent, {"label": agent, "emoji": "🤖"})
                with st.chat_message("assistant", avatar=cfg["emoji"]):
                    st.markdown(
                        f"<small style='color:{cfg.get('color','#aaa')}'>"
                        f"{cfg['label']}</small>",
                        unsafe_allow_html=True
                    )
                    st.markdown(content)
            else:
                with st.chat_message("user", avatar="🧑"):
                    st.markdown(content)

    # Auto-play the latest agent question when voice mode is on
    _autoplay_latest_question(state)

    # Answer input — voice or text depending on mode
    if not is_complete(state):
        if st.session_state.voice_mode:
            _render_voice_input(state)
        else:
            answer = st.chat_input("Type your answer here...", disabled=st.session_state.processing)
            if answer:
                _process_answer(answer, state)
    else:
        st.success("Interview complete! 🎉")
        if st.button("View Feedback Report →", type="primary"):
            st.session_state.screen = "feedback"
            st.rerun()


# ── Screen: Feedback ──────────────────────────────────────────────────────────
def render_feedback():
    state = st.session_state.interview_state

    if not state:
        st.warning("No feedback report available yet.")
        return

    if not state.get("feedback_report"):
        # Feedback generation failed — show a degraded summary from raw scores
        st.markdown("## 📊 Interview Complete")
        st.error(
            "The feedback report couldn't be generated this time "
            "(the AI coach hit an error). Here's your score summary:"
        )
        scores = state.get("scores", {})
        if scores:
            cols = st.columns(len(scores))
            for i, (agent_key, sc) in enumerate(scores.items()):
                cfg = AGENT_CONFIG.get(agent_key, {"label": agent_key, "emoji": "🤖"})
                with cols[i]:
                    st.metric(
                        f"{cfg['emoji']} {cfg['label']}",
                        f"{sc.get('overall', 'N/A')}/10",
                    )
        else:
            st.info("No scores recorded.")
        error_log = state.get("error_log", [])
        if error_log:
            with st.expander("🔍 Error details"):
                for entry in error_log:
                    st.code(f"[{entry.get('agent')}] {entry.get('error')}")
        if st.button("🔄 Start a New Interview", type="primary"):
            for key in ["session_id", "interview_state", "chat_display"]:
                st.session_state[key] = None if key != "chat_display" else []
            st.session_state.screen = "setup"
            st.rerun()
        return

    report = state["feedback_report"]

    st.markdown("## 📊 Interview Feedback Report")
    st.caption(f"Session `{st.session_state.session_id}`")

    # ── Overall score ──────────────────────────────────────────────────────────
    # Build metric cards — only show Technical/Leadership scores when assessed
    metric_items = [
        ("Overall Score",       f"{report.get('overall_score', 0)}/10"),
        ("Grade",               score_to_grade(report.get("overall_score", 0))),
        ("Hire Recommendation", report.get("hire_recommendation", "N/A").replace("_", " ").title()),
        ("Communication",       f"{report.get('communication_score', 0)}/10"),
    ]
    tech_score = report.get("technical_score")
    lead_score = report.get("leadership_score")
    if tech_score is not None:
        metric_items.append(("Technical", f"{tech_score}/10"))
    if lead_score is not None:
        metric_items.append(("Leadership", f"{lead_score}/10"))

    metric_cols = st.columns(len(metric_items))
    for col, (label, value) in zip(metric_cols, metric_items):
        with col:
            st.metric(label, value)

    st.info(report.get("recommendation_reason", ""))
    st.divider()

    # ── Round breakdown ────────────────────────────────────────────────────────
    st.markdown("### Round Breakdown")
    breakdown = report.get("round_breakdown", {})

    # Only display rounds that were actually in this session
    state = st.session_state.interview_state or {}
    mode  = state.get("mode", "full")
    mode_agents = {
        "full": [("hr_specialist", "HR Specialist"),
                 ("hiring_manager", "Hiring Manager"),
                 ("technical_expert", "Technical Expert")],
        "hr":   [("hr_specialist", "HR Specialist")],
        "hm":   [("hiring_manager", "Hiring Manager")],
        "tech": [("technical_expert", "Technical Expert")],
    }
    agents_to_show = mode_agents.get(mode, mode_agents["full"])
    # Also include any agent that has breakdown data (safety net)
    shown_keys = {a[0] for a in agents_to_show}
    for k in breakdown:
        if k not in shown_keys:
            agents_to_show.append((k, AGENT_CONFIG.get(k, {}).get("label", k)))

    cols = st.columns(max(len(agents_to_show), 1))
    for idx, (agent_key, label) in enumerate(agents_to_show):
        with cols[idx]:
            data = breakdown.get(agent_key, {})
            cfg = AGENT_CONFIG.get(agent_key, {"emoji": "🤖", "css_class": "", "color": "#aaa"})
            st.markdown(
                f"<span class='{cfg['css_class']}'>{cfg['emoji']} {label}</span>",
                unsafe_allow_html=True
            )
            score = data.get("score", "N/A")
            st.markdown(f"**Score: {score}/10** — {score_to_label(score) if isinstance(score, (int, float)) else ''}")
            st.caption(data.get("summary", ""))
            for h in data.get("highlights", []):
                st.markdown(f"• {h}")

    st.divider()

    # ── Strengths ──────────────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### ✅ Top Strengths")
        for s in report.get("top_strengths", []):
            st.success(s)

    # ── Improvement areas ──────────────────────────────────────────────────────
    with col_b:
        st.markdown("### 🎯 Top 3 Improvement Areas")
        for i, area in enumerate(report.get("improvement_areas", []), 1):
            with st.expander(f"{i}. {area.get('area', 'Area')}"):
                st.markdown(f"**What happened:** {area.get('observation', '')}")
                st.markdown(
                    f"<div class='tip-box'>💡 <b>Tip:</b> {area.get('tip', '')}</div>",
                    unsafe_allow_html=True
                )
                if area.get("example_better_answer"):
                    st.markdown(f"**Better answer:** *{area['example_better_answer']}*")

    st.divider()

    # ── Next steps ─────────────────────────────────────────────────────────────
    st.markdown("### 📋 Your Next Steps")
    for i, step in enumerate(report.get("next_steps", []), 1):
        st.markdown(f"**{i}.** {step}")

    st.divider()

    if st.button("🔄 Start a New Interview", type="primary"):
        for key in ["session_id", "interview_state", "chat_display"]:
            st.session_state[key] = None if key != "chat_display" else []
        st.session_state.screen = "setup"
        st.rerun()


# ── Main router ────────────────────────────────────────────────────────────────
def main():
    render_sidebar()

    screen = st.session_state.screen
    if screen == "setup":
        render_setup()
    elif screen == "interview":
        render_interview()
    elif screen == "feedback":
        render_feedback()


if __name__ == "__main__":
    main()
