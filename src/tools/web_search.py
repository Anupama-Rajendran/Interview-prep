"""
src/tools/web_search.py
═══════════════════════════════════════════════════════════════════════════════
Brave Search integration for InterviewAI.

Used by node_parse_documents to enrich the job description with live company
context so agents can ask relevant, company-specific questions.

Requires BRAVE_API_KEY in .env (free tier: 2,000 queries/month).
If the key is missing or the search fails the enrichment is silently skipped —
the interview continues normally with whatever data is already in state.

Brave Search API docs: https://api.search.brave.com/app/documentation
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
from typing import Optional

import structlog

logger = structlog.get_logger()

# Brave Search REST endpoint
_BRAVE_API_URL = "https://api.search.brave.com/res/v1/web/search"


def is_search_available() -> bool:
    """Return True when a Brave API key is configured."""
    return bool(os.getenv("BRAVE_API_KEY", "").strip())


def _brave_search(query: str, count: int = 5) -> list[dict]:
    """
    Call Brave Search and return a list of result dicts:
    [{"title": ..., "url": ..., "description": ...}, ...]

    Returns an empty list on any error so callers never crash.
    """
    try:
        import httpx
    except ImportError:
        logger.warning("web_search_unavailable", reason="httpx not installed — run: pip install httpx")
        return []

    api_key = os.getenv("BRAVE_API_KEY", "").strip()
    if not api_key:
        return []

    headers = {
        "Accept":               "application/json",
        "Accept-Encoding":      "gzip",
        "X-Subscription-Token": api_key,
    }
    params = {
        "q":     query,
        "count": count,
        "safesearch": "moderate",
    }

    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(_BRAVE_API_URL, headers=headers, params=params)
            resp.raise_for_status()
            data = resp.json()

        results = []
        for item in data.get("web", {}).get("results", []):
            results.append({
                "title":       item.get("title", ""),
                "url":         item.get("url", ""),
                "description": item.get("description", ""),
            })
        logger.info("brave_search_ok", query=query[:60], result_count=len(results))
        return results

    except Exception as e:
        logger.warning("brave_search_failed", query=query[:60], error=str(e))
        return []


def enrich_jd_with_company_context(jd_data: dict) -> dict:
    """
    Search for real-world context about the company and role, then merge it
    into jd_data under the key "company_context".

    jd_data is returned unchanged if:
    - BRAVE_API_KEY is not set
    - The job title / company name cannot be determined
    - The search call fails for any reason

    Example enrichment added to jd_data:
    {
      "company_context": {
        "summary": "Stripe is a financial infrastructure platform...",
        "tech_stack_hints": ["Python", "Ruby", "Go", "Kafka"],
        "culture_hints":    ["remote-first", "high autonomy"],
        "sources":          [{"title": ..., "url": ...}],
      }
    }
    """
    if not is_search_available():
        return jd_data

    job_title   = jd_data.get("job_title", "").strip()
    company     = jd_data.get("company_name", "").strip()
    skills      = jd_data.get("required_skills", [])

    if not job_title:
        return jd_data

    # ── Build two targeted queries ────────────────────────────────────────────
    queries = []

    if company:
        queries.append(f"{company} company culture engineering values {job_title}")
        queries.append(f"{company} tech stack technology {job_title} engineering")
    else:
        # No company name — search for the role/skills context generically
        skills_str = " ".join(skills[:4]) if skills else ""
        queries.append(f"{job_title} {skills_str} interview expectations skills")

    all_results: list[dict] = []
    for q in queries[:2]:   # cap at 2 searches to conserve quota
        all_results.extend(_brave_search(q, count=3))

    if not all_results:
        return jd_data

    # ── Summarise the search results into structured hints ────────────────────
    descriptions = " ".join(r["description"] for r in all_results if r["description"])

    # Light heuristic extraction — good enough to prime agent prompts
    tech_hints    = _extract_tech_hints(descriptions, skills)
    culture_hints = _extract_culture_hints(descriptions)
    summary       = descriptions[:400].strip() if descriptions else ""

    jd_data = dict(jd_data)  # don't mutate caller's dict
    jd_data["company_context"] = {
        "summary":        summary,
        "tech_stack_hints": tech_hints,
        "culture_hints":  culture_hints,
        "sources": [{"title": r["title"], "url": r["url"]} for r in all_results[:3]],
    }

    logger.info(
        "jd_enriched_with_company_context",
        job_title=job_title,
        company=company or "(unknown)",
        tech_hints=tech_hints,
        culture_hints=culture_hints,
    )
    return jd_data


# ── Heuristic helpers ──────────────────────────────────────────────────────────

_TECH_KEYWORDS = [
    "Python", "Java", "JavaScript", "TypeScript", "Go", "Rust", "C++", "C#",
    "Ruby", "Scala", "Kotlin", "Swift", "R", "MATLAB",
    "React", "Vue", "Angular", "Node.js", "Django", "FastAPI", "Flask", "Spring",
    "PostgreSQL", "MySQL", "MongoDB", "Redis", "Kafka", "Spark", "Flink",
    "AWS", "GCP", "Azure", "Kubernetes", "Docker", "Terraform",
    "TensorFlow", "PyTorch", "scikit-learn", "pandas", "dbt", "Airflow",
    "GraphQL", "REST", "gRPC", "Microservices", "CI/CD", "Git",
]

_CULTURE_KEYWORDS = [
    "remote", "hybrid", "in-office", "agile", "scrum", "startup",
    "fast-paced", "collaborative", "autonomous", "high autonomy",
    "data-driven", "customer-focused", "open source", "inclusive",
    "flat hierarchy", "async", "work-life balance",
]


def _extract_tech_hints(text: str, known_skills: list[str]) -> list[str]:
    """Find tech keywords mentioned in search result text."""
    text_lower = text.lower()
    found = []
    # Include known skills first (they're the most reliable)
    for skill in known_skills[:5]:
        if skill.lower() in text_lower and skill not in found:
            found.append(skill)
    # Then add anything from the broad list
    for kw in _TECH_KEYWORDS:
        if kw.lower() in text_lower and kw not in found:
            found.append(kw)
        if len(found) >= 8:
            break
    return found


def _extract_culture_hints(text: str) -> list[str]:
    """Find culture/workplace keywords mentioned in search result text."""
    text_lower = text.lower()
    return [kw for kw in _CULTURE_KEYWORDS if kw.lower() in text_lower][:5]
