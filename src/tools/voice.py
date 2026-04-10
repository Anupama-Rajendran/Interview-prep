"""
src/tools/voice.py
═══════════════════════════════════════════════════════════════════════════════
Voice utilities for InterviewAI.

Speech-to-Text : OpenAI Whisper  (transcribes candidate's spoken answer)
Text-to-Speech : OpenAI TTS      (each agent has a distinct voice persona)

Requires OPENAI_API_KEY in .env. If absent, is_voice_available() returns
False and the UI falls back to text-only mode gracefully.
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import base64
import io
import os

import structlog

logger = structlog.get_logger()

# ── Voice persona per agent ────────────────────────────────────────────────────
# OpenAI TTS voices: alloy | echo | fable | onyx | nova | shimmer
AGENT_VOICES: dict[str, str] = {
    "hr_specialist":    "nova",     # warm, professional female
    "hiring_manager":   "onyx",     # authoritative, deep male
    "technical_expert": "echo",     # clear, precise male
    "feedback_coach":   "shimmer",  # encouraging, upbeat
}


def is_voice_available() -> bool:
    """Return True if OPENAI_API_KEY is configured."""
    return bool(os.getenv("OPENAI_API_KEY"))


def transcribe_audio(audio_bytes: bytes) -> str:
    """
    Transcribe recorded audio to text using OpenAI Whisper.

    Args:
        audio_bytes: Raw audio bytes (WAV format from audio-recorder-streamlit).

    Returns:
        Transcribed text string.

    Raises:
        Exception: On API failure (caller should surface to UI).
    """
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    buf = io.BytesIO(audio_bytes)
    buf.name = "recording.wav"

    result = client.audio.transcriptions.create(
        model="whisper-1",
        file=buf,
        language="en",
    )
    logger.info("transcription_complete", chars=len(result.text))
    return result.text.strip()


def text_to_speech(text: str, agent: str = "hr_specialist") -> bytes:
    """
    Convert agent question text to MP3 audio bytes using OpenAI TTS.

    Args:
        text:  The question/message text.
        agent: Agent name key — determines which voice persona to use.

    Returns:
        MP3 audio as raw bytes.

    Raises:
        Exception: On API failure (caller should surface to UI).
    """
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    voice = AGENT_VOICES.get(agent, "alloy")

    response = client.audio.speech.create(
        model="tts-1",
        voice=voice,
        input=text,
    )
    logger.info("tts_complete", agent=agent, voice=voice, chars=len(text))
    return response.content


def audio_to_html(audio_bytes: bytes, autoplay: bool = False) -> str:
    """
    Encode audio bytes as a base64 HTML <audio> tag.

    Args:
        audio_bytes: MP3 audio bytes.
        autoplay:    Whether to add the autoplay attribute.

    Returns:
        HTML string safe to render with st.markdown(..., unsafe_allow_html=True).
    """
    b64 = base64.b64encode(audio_bytes).decode()
    autoplay_attr = "autoplay" if autoplay else ""
    return (
        f'<audio controls {autoplay_attr} style="width:100%;margin:4px 0">'
        f'<source src="data:audio/mp3;base64,{b64}" type="audio/mp3">'
        f"Your browser does not support the audio element."
        f"</audio>"
    )
