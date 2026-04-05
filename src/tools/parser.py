"""
src/tools/parser.py
═══════════════════════════════════════════════════════════════════════════════
Document parser for resumes and job descriptions.

Supports: PDF, DOCX, TXT
Extracts: skills, experience years, job title, required skills, responsibilities

Design: Every function returns a plain dict (never raises). Parse errors are
stored in the "parse_error" key so agents can still run with partial data.
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import re
import os
from pathlib import Path
from typing import Optional

import structlog

logger = structlog.get_logger()

# Common tech skills for keyword extraction
TECH_SKILLS = {
    "python", "javascript", "typescript", "react", "node.js", "nodejs", "java",
    "c++", "c#", "go", "rust", "sql", "postgresql", "mysql", "mongodb", "redis",
    "docker", "kubernetes", "aws", "gcp", "azure", "terraform", "git", "linux",
    "fastapi", "django", "flask", "spring", "graphql", "rest", "api", "machine learning",
    "deep learning", "pytorch", "tensorflow", "pandas", "numpy", "spark", "kafka",
    "microservices", "ci/cd", "devops", "agile", "scrum",
}

SOFT_SKILLS = {
    "leadership", "communication", "teamwork", "problem-solving", "mentoring",
    "collaboration", "stakeholder management",
}


def _extract_text_from_pdf(path: str) -> str:
    """Extract text from PDF using pdfplumber."""
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except ImportError:
        logger.warning("pdfplumber_not_installed")
        return ""
    except Exception as e:
        logger.error("pdf_extract_failed", error=str(e))
        return ""


def _extract_text_from_docx(path: str) -> str:
    """Extract text from DOCX."""
    try:
        from docx import Document
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    except ImportError:
        logger.warning("python_docx_not_installed")
        return ""
    except Exception as e:
        logger.error("docx_extract_failed", error=str(e))
        return ""


def _extract_text(path: str) -> tuple[str, Optional[str]]:
    """
    Extract raw text from any supported file type.
    Returns (text, error_message).
    """
    if not path or not Path(path).exists():
        return "", f"File not found: {path}"

    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return _extract_text_from_pdf(path), None
    elif suffix in (".docx", ".doc"):
        return _extract_text_from_docx(path), None
    elif suffix in (".txt", ".md"):
        return Path(path).read_text(encoding="utf-8", errors="ignore"), None
    else:
        return "", f"Unsupported file type: {suffix}"


def _extract_skills(text: str) -> list[str]:
    """Extract skill keywords from text using regex matching."""
    text_lower = text.lower()
    found = []
    for skill in TECH_SKILLS | SOFT_SKILLS:
        # Word boundary match
        if re.search(r'\b' + re.escape(skill) + r'\b', text_lower):
            found.append(skill)
    return sorted(set(found))


def _extract_experience_years(text: str) -> int:
    """
    Try to extract years of experience from resume text.
    Looks for patterns like "5 years", "5+ years", "5-7 years".
    Returns the highest number found (conservative estimate).
    """
    patterns = [
        r'(\d+)\+?\s*years?\s+of\s+experience',
        r'(\d+)\+?\s*years?\s+experience',
        r'(\d+)\s*-\s*\d+\s*years',
    ]
    years_found = []
    for pattern in patterns:
        matches = re.findall(pattern, text.lower())
        years_found.extend(int(m) for m in matches)
    return max(years_found, default=0)


def parse_resume(path: str) -> dict:
    """
    Parse a resume file and extract structured data.

    Returns a dict with:
      - raw_text, skills, experience_years, education, previous_roles, parse_error
    """
    text, error = _extract_text(path)

    if error or not text:
        logger.warning("resume_parse_fallback", error=error)
        return {
            "raw_text": "",
            "skills": [],
            "experience_years": 0,
            "education": "",
            "previous_roles": [],
            "parse_error": error or "Empty file",
        }

    skills = _extract_skills(text)
    experience_years = _extract_experience_years(text)

    # Extract education (simple heuristic)
    edu_match = re.search(
        r"(bachelor|master|phd|b\.s\.|m\.s\.|b\.e\.|m\.e\.|mba)[^.]*", text.lower()
    )
    education = edu_match.group(0).strip().title() if edu_match else ""

    # Extract job titles (lines that look like roles)
    role_pattern = re.compile(
        r'\b(engineer|developer|manager|lead|analyst|architect|scientist|director|consultant)\b',
        re.IGNORECASE
    )
    previous_roles = list(set(role_pattern.findall(text)))[:5]

    logger.info("resume_parsed", skills_found=len(skills), exp_years=experience_years)
    return {
        "raw_text": text[:3000],
        "skills": skills,
        "experience_years": experience_years,
        "education": education,
        "previous_roles": previous_roles,
        "parse_error": None,
    }


def parse_job_description(path_or_text: str) -> dict:
    """
    Parse a job description from a file path OR raw text string.

    Returns a dict with:
      - raw_text, job_title, required_skills, nice_to_have, responsibilities, parse_error
    """
    # If it looks like a file path, try to read it
    if len(path_or_text) < 500 and (Path(path_or_text).exists() or path_or_text.endswith(('.txt', '.pdf', '.docx'))):
        text, error = _extract_text(path_or_text)
        if error:
            text = path_or_text  # treat as raw text
    else:
        text = path_or_text
        error = None

    if not text:
        return {
            "raw_text": "",
            "job_title": "",
            "required_skills": [],
            "nice_to_have": [],
            "responsibilities": [],
            "parse_error": "Empty job description",
        }

    required_skills = _extract_skills(text)

    # Extract "nice to have" by looking for that section
    nice_section = re.search(r'nice[- ]to[- ]have[:\s]+(.*?)(?:\n\n|\Z)', text, re.IGNORECASE | re.DOTALL)
    nice_skills = _extract_skills(nice_section.group(1)) if nice_section else []

    # Extract responsibilities (lines after "responsibilities:" header)
    resp_section = re.search(r'responsibilities?[:\s]+(.*?)(?:\n\n|\Z)', text, re.IGNORECASE | re.DOTALL)
    responsibilities = []
    if resp_section:
        for line in resp_section.group(1).split('\n'):
            line = re.sub(r'^[-•*]\s*', '', line.strip())
            if len(line) > 10:
                responsibilities.append(line[:150])
    responsibilities = responsibilities[:8]

    # Extract job title (first line, or line with "title:" prefix)
    title_match = re.search(r'(?:position|role|title)[:\s]+([^\n]+)', text, re.IGNORECASE)
    job_title = title_match.group(1).strip() if title_match else text.split('\n')[0].strip()[:60]

    logger.info("jd_parsed", skills_found=len(required_skills), title=job_title)
    return {
        "raw_text": text[:3000],
        "job_title": job_title,
        "required_skills": required_skills,
        "nice_to_have": nice_skills,
        "responsibilities": responsibilities,
        "parse_error": None,
    }
