"""
src/tools/web_search.py
═══════════════════════════════════════════════════════════════════════════════
DuckDuckGo web search integration for InterviewAI.

Used by node_parse_documents to enrich the job description with live company
context so agents can ask relevant, company-specific questions.

No API key required — uses the `ddgs` package (DuckDuckGo Search).
Install: pip install ddgs

If the search fails for any reason the enrichment is silently skipped and
the interview continues normally with whatever data is already in state.
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import structlog

logger = structlog.get_logger()


def is_search_available() -> bool:
    """Return True when the ddgs package is installed."""
    try:
        import ddgs  # noqa: F401
        return True
    except ImportError:
        return False


def _ddg_search(query: str, count: int = 5) -> list[dict]:
    """
    Search DuckDuckGo and return a list of result dicts:
    [{"title": ..., "url": ..., "description": ...}, ...]

    Returns an empty list on any error so callers never crash.
    """
    try:
        from ddgs import DDGS
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=count):
                results.append({
                    "title":       r.get("title", ""),
                    "url":         r.get("href", ""),
                    "description": r.get("body", ""),
                })
        logger.info("ddg_search_ok", query=query[:60], result_count=len(results))
        return results
    except Exception as e:
        logger.warning("ddg_search_failed", query=query[:60], error=str(e))
        return []


def enrich_jd_with_company_context(jd_data: dict) -> dict:
    """
    Search for real-world context about the company and role, then merge it
    into jd_data under the key "company_context".

    jd_data is returned unchanged if:
    - ddgs package is not installed
    - The job title cannot be determined
    - The search call fails for any reason

    Example enrichment added to jd_data:
    {
      "company_context": {
        "summary":          "Stripe is a financial infrastructure platform...",
        "tech_stack_hints": ["Python", "Ruby", "Go", "Kafka"],
        "culture_hints":    ["remote-first", "high autonomy"],
        "sources":          [{"title": ..., "url": ...}],
      }
    }
    """
    if not is_search_available():
        logger.warning("web_search_unavailable", reason="ddgs not installed — run: pip install ddgs")
        return jd_data

    job_title = jd_data.get("job_title", "").strip()
    company   = jd_data.get("company_name", "").strip()
    skills    = jd_data.get("required_skills", [])

    if not job_title:
        return jd_data

    # ── Two targeted queries ──────────────────────────────────────────────────
    if company:
        queries = [
            f"{company} company culture engineering values {job_title}",
            f"{company} tech stack technology {job_title} engineering",
        ]
    else:
        skills_str = " ".join(skills[:4]) if skills else ""
        queries = [
            f"{job_title} {skills_str} company culture interview expectations",
        ]

    all_results: list[dict] = []
    for q in queries[:2]:
        all_results.extend(_ddg_search(q, count=3))

    if not all_results:
        return jd_data

    # ── Extract structured hints from result text ─────────────────────────────
    descriptions  = " ".join(r["description"] for r in all_results if r["description"])
    tech_hints    = _extract_tech_hints(descriptions, skills)
    culture_hints = _extract_culture_hints(descriptions)
    summary       = descriptions[:400].strip()

    jd_data = dict(jd_data)   # don't mutate the caller's dict
    jd_data["company_context"] = {
        "summary":          summary,
        "tech_stack_hints": tech_hints,
        "culture_hints":    culture_hints,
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


# ── Heuristic keyword extractors ───────────────────────────────────────────────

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
    text_lower = text.lower()
    found: list[str] = []
    for skill in known_skills[:5]:
        if skill.lower() in text_lower and skill not in found:
            found.append(skill)
    for kw in _TECH_KEYWORDS:
        if kw.lower() in text_lower and kw not in found:
            found.append(kw)
        if len(found) >= 8:
            break
    return found


def _extract_culture_hints(text: str) -> list[str]:
    text_lower = text.lower()
    return [kw for kw in _CULTURE_KEYWORDS if kw.lower() in text_lower][:5]
