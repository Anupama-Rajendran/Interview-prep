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
from src.tools.evaluator import score_to_label, score_to_grade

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


# ── Screen: Setup ──────────────────────────────────────────────────────────────
def render_setup():
    st.markdown("## Start your mock interview")
    st.markdown("Configure your session below and click **Start Interview**.")

    col1, col2 = st.columns(2)

    with col1:
        job_title = st.text_input("Job title *", placeholder="e.g. Senior Frontend Engineer")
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

    # Answer input
    if not is_complete(state):
        answer = st.chat_input("Type your answer here...", disabled=st.session_state.processing)

        if answer:
            st.session_state.processing = True

            # Add user message to display immediately
            st.session_state.chat_display.append(("user", None, answer))

            with st.spinner("The panel is reviewing your answer..."):
                try:
                    new_state = submit_answer(st.session_state.session_id, answer)
                    st.session_state.interview_state = new_state

                    # Add new agent messages to display
                    existing_count = len([m for m in new_state["conversation_history"]
                                          if m["role"] != "user"]) - \
                                     len([m for m in state["conversation_history"]
                                          if m["role"] != "user"])

                    for msg in new_state["conversation_history"]:
                        if msg["role"] == "agent":
                            entry = (msg["role"], msg.get("agent"), msg["content"])
                            if entry not in st.session_state.chat_display:
                                st.session_state.chat_display.append(entry)

                    if is_complete(new_state):
                        st.session_state.screen = "feedback"

                except Exception as e:
                    st.error(f"Error processing answer: {e}")

            st.session_state.processing = False
            st.rerun()
    else:
        st.success("Interview complete! 🎉")
        if st.button("View Feedback Report →", type="primary"):
            st.session_state.screen = "feedback"
            st.rerun()


# ── Screen: Feedback ──────────────────────────────────────────────────────────
def render_feedback():
    state = st.session_state.interview_state

    if not state or not state.get("feedback_report"):
        st.warning("No feedback report available yet.")
        return

    report = state["feedback_report"]

    st.markdown("## 📊 Interview Feedback Report")
    st.caption(f"Session `{st.session_state.session_id}`")

    # ── Overall score ──────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Overall Score", f"{report.get('overall_score', 0)}/10")
    with col2:
        st.metric("Grade", score_to_grade(report.get("overall_score", 0)))
    with col3:
        st.metric("Hire Recommendation", report.get("hire_recommendation", "N/A").replace("_", " ").title())
    with col4:
        st.metric("Communication", f"{report.get('communication_score', 0)}/10")

    st.info(report.get("recommendation_reason", ""))
    st.divider()

    # ── Round breakdown ────────────────────────────────────────────────────────
    st.markdown("### Round Breakdown")
    breakdown = report.get("round_breakdown", {})
    cols = st.columns(3)
    for idx, (agent_key, label) in enumerate([
        ("hr_specialist", "HR Specialist"),
        ("hiring_manager", "Hiring Manager"),
        ("technical_expert", "Technical Expert"),
    ]):
        with cols[idx]:
            data = breakdown.get(agent_key, {})
            cfg = AGENT_CONFIG[agent_key]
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
