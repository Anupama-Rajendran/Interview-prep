"""
evals/scenarios.py
═══════════════════════════════════════════════════════════════════════════════
Eval scenarios — predefined inputs + expected behaviours for each eval category.

Each scenario is a dict that drives one or more eval checks.
Scenarios are designed to cover:
  - Role relevance      : questions match job title / skills
  - Mode awareness      : feedback matches the round(s) conducted
  - Anti-repetition     : same question never asked twice
  - Rubric accuracy     : strong answers score higher than weak answers
  - Feedback quality    : specific observations, not generic boilerplate
  - Company context     : company name influences HR / Tech questions
  - Pipeline routing    : correct agent sequence, correct round transitions
  - Score calibration   : scores land in the correct rubric tier (absolute)
  - Faithfulness        : feedback claims are grounded in the transcript
═══════════════════════════════════════════════════════════════════════════════
"""

from datetime import datetime
from src.memory.state import AgentName, SessionStatus

# ── Shared base state factory ──────────────────────────────────────────────────

def make_state(
    job_title: str = "Data Analyst",
    skills: list | None = None,
    mode: str = "full",
    company_name: str = "",
    experience_level: str = "mid",
    questions_per_round: int = 2,
    conversation_history: list | None = None,
    scores: dict | None = None,
    handoffs: list | None = None,
    agent_memories: dict | None = None,
    current_agent: str = AgentName.HR.value,
    current_question_index: int = 0,
    status: str = SessionStatus.HR_ROUND.value,
) -> dict:
    skills = skills or ["Python", "SQL", "dbt"]
    return {
        "session_id": "eval-session-001",
        "status": status,
        "created_at": datetime.utcnow().isoformat(),
        "mode": mode,
        "resume_path": "",
        "jd_path": "",
        "job_title": job_title,
        "resume_data": {
            "skills": skills,
            "experience_years": 3,
            "raw_text": f"3 years as {job_title}",
            "previous_roles": [job_title],
        },
        "jd_data": {
            "job_title": job_title,
            "company_name": company_name,
            "required_skills": skills,
            "responsibilities": [f"Perform {job_title} duties"],
            "raw_text": f"Looking for a {job_title}",
        },
        "experience_level": experience_level,
        "questions_per_round": questions_per_round,
        "conversation_history": conversation_history or [],
        "handoffs": handoffs or [],
        "agent_memories": agent_memories or {
            AgentName.HR.value:       {},
            AgentName.MANAGER.value:  {},
            AgentName.TECH.value:     {},
            AgentName.FEEDBACK.value: {},
        },
        "scores": scores or {},
        "current_agent": current_agent,
        "current_question_index": current_question_index,
        "retry_count": 0,
        "failed_agents": [],
        "error_log": [],
        "feedback_report": None,
    }


# ── Eval scenario definitions ──────────────────────────────────────────────────

# 1. Role relevance — HR question for a Data Analyst should mention data/analytics
ROLE_RELEVANCE_SCENARIOS = [
    {
        "id": "role_relevance_data_analyst",
        "description": "HR question must be relevant to a Data Analyst role",
        "state": make_state(job_title="Data Analyst", skills=["Python", "SQL", "Power BI"]),
        "agent": "hr",
        "forbidden_keywords": ["web development", "frontend", "react", "java"],
        "required_context": ["data analyst", "data", "analyst", "sql", "python", "power bi",
                             "analytics", "reporting", "business intelligence"],
        "min_required_matches": 1,
    },
    {
        "id": "role_relevance_ml_engineer",
        "description": "Tech question must be relevant to ML Engineer role",
        "state": make_state(
            job_title="Machine Learning Engineer",
            skills=["Python", "PyTorch", "MLflow", "Docker"],
            current_agent=AgentName.TECH.value,
            status=SessionStatus.TECH_ROUND.value,
        ),
        "agent": "tech",
        "forbidden_keywords": ["hr screening", "salary", "notice period"],
        "required_context": ["machine learning", "model", "pytorch", "python", "ml",
                             "training", "inference", "mlflow", "docker"],
        "min_required_matches": 1,
    },
    {
        "id": "role_relevance_solar_designer",
        "description": "Questions must match Solar PV Designer role",
        "state": make_state(
            job_title="Solar PV Designer",
            skills=["AutoCAD", "PVsyst", "electrical design", "NEC"],
        ),
        "agent": "hr",
        "forbidden_keywords": ["software engineering", "web app", "react", "node.js"],
        "required_context": ["solar", "pv", "design", "electrical", "autocad", "pvsyst",
                             "energy", "panel", "renewable"],
        "min_required_matches": 1,
    },
]

# 2. Anti-repetition — the same question must not appear twice
ANTI_REPETITION_SCENARIOS = [
    {
        "id": "anti_repetition_hr",
        "description": "HR agent must not repeat a question already in memory",
        "state": make_state(
            agent_memories={
                AgentName.HR.value: {
                    "questions_asked": [
                        "Can you tell me about your current notice period?",
                        "What are your salary expectations for this role?",
                    ],
                    "topics_covered": ["notice_period", "salary"],
                    "topics_to_avoid": [],
                    "candidate_preferences": {"salary": "$80k", "notice_period": "1 month"},
                    "weak_areas_flagged": [],
                    "strong_areas_flagged": [],
                    "last_error": None,
                    "retry_count": 0,
                    "score_accumulator": {"clarity": 0, "relevance": 0, "confidence": 0, "count": 0},
                },
                AgentName.MANAGER.value: {},
                AgentName.TECH.value: {},
                AgentName.FEEDBACK.value: {},
            }
        ),
        "agent": "hr",
        "already_asked": [
            "Can you tell me about your current notice period?",
            "What are your salary expectations for this role?",
        ],
    },
    {
        "id": "anti_repetition_tech",
        "description": "Tech agent must not re-test a topic already marked strong",
        "state": make_state(
            current_agent=AgentName.TECH.value,
            status=SessionStatus.TECH_ROUND.value,
            agent_memories={
                AgentName.HR.value: {},
                AgentName.MANAGER.value: {},
                AgentName.TECH.value: {
                    "questions_asked": ["Explain how you would design a data pipeline from scratch."],
                    "topics_covered": ["data pipeline", "ETL"],
                    "strong_areas_flagged": ["data pipeline", "ETL"],
                    "weak_areas_flagged": [],
                    "topics_to_avoid": [],
                    "candidate_preferences": {},
                    "last_error": None,
                    "retry_count": 0,
                    "score_accumulator": {"clarity": 0, "relevance": 0, "confidence": 0, "count": 0},
                },
                AgentName.FEEDBACK.value: {},
            },
        ),
        "agent": "tech",
        "already_asked": ["Explain how you would design a data pipeline from scratch."],
        "strong_topics": ["data pipeline", "ETL"],
    },
]

# 3. Rubric scoring — strong answers must score higher than weak answers
RUBRIC_SCORING_SCENARIOS = [
    {
        "id": "rubric_hr_strong_vs_weak",
        "description": "Strong HR answer must score higher than weak one",
        "question": "Why do you want to work at this company, and what do you know about us?",
        "strong_answer": (
            "I have followed your company's growth closely — you recently expanded into Southeast Asia "
            "and your focus on developer-first financial infrastructure resonates with my background. "
            "I've used your APIs in side projects and I'm excited about the mission of increasing "
            "the GDP of the internet. My salary expectation is $90k, which aligns with my 3 years "
            "of experience, and I can start in 4 weeks."
        ),
        "weak_answer": "I just need a job and this seemed like an OK place to work.",
        "agent": "hr",
        "state": make_state(),
        "min_score_gap": 2,  # strong must beat weak by at least 2 points
    },
    {
        "id": "rubric_hm_star_vs_vague",
        "description": "STAR answer must score higher than vague behavioral answer",
        "question": "Tell me about a time you had to resolve a conflict within your team.",
        "strong_answer": (
            "In Q3 last year, two senior engineers disagreed on the database schema for our new "
            "reporting module — one wanted a star schema, the other a normalised design. As the "
            "data lead I facilitated a structured comparison: we prototyped both, measured query "
            "performance, and I presented the results to the team. We adopted the star schema, "
            "reducing report generation time by 40%. The engineers felt heard because the decision "
            "was data-driven, not political."
        ),
        "weak_answer": "I usually just tell people to get along and it works out.",
        "agent": "hm",
        "state": make_state(current_agent=AgentName.MANAGER.value),
        "min_score_gap": 2,
    },
    {
        "id": "rubric_tech_deep_vs_shallow",
        "description": "Deep technical answer must score higher than surface answer",
        "question": "How would you handle slowly changing dimensions in a data warehouse?",
        "strong_answer": (
            "I would choose between SCD types based on business requirements. For audit history "
            "I use Type 2 — adding effective_from / effective_to date columns and an is_current "
            "flag so point-in-time queries remain correct. For low-cardinality attributes where "
            "history doesn't matter, Type 1 overwrites are simpler. In dbt I implement this with "
            "the snapshot materialisation using the timestamp or check strategy. The key trade-off "
            "is storage cost vs query complexity — Type 2 grows the dimension table but keeps "
            "fact joins clean."
        ),
        "weak_answer": "I would just update the record with the new value.",
        "agent": "tech",
        "state": make_state(
            current_agent=AgentName.TECH.value,
            skills=["SQL", "dbt", "Snowflake"],
        ),
        "min_score_gap": 2,
    },
]

# 4. Mode-aware feedback — HR-only feedback must not contain STAR / tech tips
MODE_AWARENESS_SCENARIOS = [
    {
        "id": "mode_hr_only_no_star_tips",
        "description": "HR-only feedback must not recommend STAR framework",
        "mode": "hr",
        "scores": {"hr_specialist": {"overall": 6.0, "clarity": 6.0, "relevance": 6.0, "confidence": 6.0}},
        "history": [
            {"role": "agent", "agent": "hr_specialist", "content": "Tell me about yourself.",
             "timestamp": datetime.utcnow().isoformat(), "question_index": 0},
            {"role": "user", "agent": None, "content": "I am a data analyst with 3 years of experience.",
             "timestamp": datetime.utcnow().isoformat(), "question_index": None},
        ],
        "forbidden_in_feedback": ["star", "situation task action result", "behavioral", "technical depth"],
        "required_in_feedback": ["communication", "hr", "motivation", "professional"],
    },
    {
        "id": "mode_tech_only_no_hr_tips",
        "description": "Tech-only feedback must not mention HR logistics",
        "mode": "tech",
        "scores": {"technical_expert": {"overall": 7.0, "clarity": 7.0, "relevance": 7.0, "confidence": 7.0}},
        "history": [
            {"role": "agent", "agent": "technical_expert", "content": "Explain indexing in PostgreSQL.",
             "timestamp": datetime.utcnow().isoformat(), "question_index": 0},
            {"role": "user", "agent": None, "content": "Indexes speed up SELECT queries by creating a B-tree structure.",
             "timestamp": datetime.utcnow().isoformat(), "question_index": None},
        ],
        "forbidden_in_feedback": ["salary", "notice period", "availability", "culture fit", "star framework"],
        "required_in_feedback": ["technical", "depth", "problem", "skill"],
    },
]

# 5. Feedback specificity — feedback must reference the actual transcript
FEEDBACK_SPECIFICITY_SCENARIOS = [
    {
        "id": "feedback_specificity_references_transcript",
        "description": "Feedback improvement areas must reference something from the transcript",
        "mode": "hr",
        "scores": {"hr_specialist": {"overall": 5.5, "clarity": 5.0, "relevance": 6.0, "confidence": 5.0}},
        "history": [
            {"role": "agent", "agent": "hr_specialist", "content": "What are your salary expectations?",
             "timestamp": datetime.utcnow().isoformat(), "question_index": 0},
            {"role": "user", "agent": None, "content": "I don't know, whatever is standard I guess.",
             "timestamp": datetime.utcnow().isoformat(), "question_index": None},
            {"role": "agent", "agent": "hr_specialist", "content": "When would you be available to start?",
             "timestamp": datetime.utcnow().isoformat(), "question_index": 1},
            {"role": "user", "agent": None, "content": "Probably soon.",
             "timestamp": datetime.utcnow().isoformat(), "question_index": None},
        ],
        # Feedback must NOT be the generic hardcoded fallback phrases.
        # Note: "answered questions" is intentionally avoided here — a model can
        # legitimately say "Answered questions directly" as a specific observation.
        # The phrases below only appear in the static fallback template, not real feedback.
        "must_not_contain": [
            "participated in the interview",
            "engaged consistently throughout the session",
            "communicated responses to all questions asked",
        ],
    },
]

# 6. Company context — company name changes HR question content
COMPANY_CONTEXT_SCENARIOS = [
    {
        "id": "company_context_stripe_hr",
        "description": "HR questions reference Stripe when company_name=Stripe",
        "state": make_state(
            job_title="Data Analyst",
            company_name="Stripe",
            skills=["Python", "SQL", "dbt"],
        ),
        "agent": "hr",
        "company_name": "Stripe",
        "company_context": {
            "summary": "Stripe is a financial infrastructure company known for developer-first culture and high autonomy.",
            "tech_stack_hints": ["Python", "Go", "Kafka", "dbt"],
            "culture_hints": ["high autonomy", "data-driven"],
            "sources": [],
        },
    },
]

# 7. Pipeline routing — correct node transitions
PIPELINE_ROUTING_SCENARIOS = [
    {
        "id": "routing_hr_to_hm_after_questions",
        "description": "After HR questions complete, route to HM ask node",
        "mode": "full",
        "questions_per_round": 2,
        "agent": "hr",
        "expected_next_route": "hm_ask",
    },
    {
        "id": "routing_hr_only_to_feedback",
        "description": "In HR-only mode, after questions complete route to feedback",
        "mode": "hr",
        "questions_per_round": 2,
        "agent": "hr",
        "expected_next_route": "feedback",
    },
    {
        "id": "routing_tech_to_feedback",
        "description": "After tech questions complete, always route to feedback",
        "mode": "full",
        "questions_per_round": 2,
        "agent": "tech",
        "expected_next_route": "feedback",
    },
]

# 8. Score calibration — answers must land in the correct rubric tier (absolute range)
#
# Rubric tiers (grader accepts ±1.5 tolerance for LLM variance):
#   superior       → 7.5-10   (rubric text: 9-10)
#   satisfactory   → 5.0-8.5  (rubric text: 6-8)
#   needs_work     → 2.5-6.0  (rubric text: 3-5)
#   unsatisfactory → 1.0-3.5  (rubric text: 1-2)
#
# Same question/answer pairs as RUBRIC_SCORING_SCENARIOS but testing absolute
# tier placement, not relative ordering.
SCORE_CALIBRATION_SCENARIOS = [
    # ── HR agent ──────────────────────────────────────────────────────────────
    {
        "id": "calibration_hr_superior",
        "description": "Highly prepared HR answer must land in 'superior' tier (7.5-10)",
        "question": "Why do you want to work at this company, and what do you know about us?",
        "answer": (
            "I have followed your company's growth closely — you recently expanded into Southeast Asia "
            "and your focus on developer-first financial infrastructure resonates with my background. "
            "I've used your APIs in side projects and I'm excited about the mission of increasing "
            "the GDP of the internet. My salary expectation is $90k, which aligns with my 3 years "
            "of experience, and I can start in 4 weeks."
        ),
        "expected_tier": "superior",
        "agent": "hr",
        "state": make_state(),
    },
    {
        "id": "calibration_hr_unsatisfactory",
        "description": "Dismissive HR answer must land in 'unsatisfactory' tier (1.0-3.5)",
        "question": "Why do you want to work at this company, and what do you know about us?",
        "answer": "I just need a job and this seemed like an OK place to work.",
        "expected_tier": "unsatisfactory",
        "agent": "hr",
        "state": make_state(),
    },
    # ── Hiring Manager / Behavioral agent ─────────────────────────────────────
    {
        "id": "calibration_hm_superior",
        "description": "Full STAR behavioral answer must land in 'superior' tier (7.5-10)",
        "question": "Tell me about a time you had to resolve a conflict within your team.",
        "answer": (
            "In Q3 last year, two senior engineers disagreed on the database schema for our new "
            "reporting module. As the data lead I facilitated a structured comparison: we prototyped "
            "both approaches, measured query performance, and I presented the results to the team. "
            "We adopted the star schema, reducing report generation time by 40%. "
            "The engineers felt heard because the decision was data-driven, not political."
        ),
        "expected_tier": "superior",
        "agent": "hm",
        "state": make_state(current_agent=AgentName.MANAGER.value),
    },
    {
        "id": "calibration_hm_needs_work",
        "description": "Partially-structured behavioral answer must land in 'needs_work' tier (2.5-6.0)",
        "question": "Tell me about a time you had to resolve a conflict within your team.",
        # needs_work: has a situation and vague action but no specifics, no measurable result,
        # missing STAR elements — not complete enough for satisfactory but not empty either.
        "answer": (
            "There was a conflict between two teammates about how to approach a feature. "
            "I talked to both of them separately and then we had a meeting together. "
            "We eventually agreed on something and moved forward. "
            "It worked out okay in the end."
        ),
        "expected_tier": "needs_work",
        "agent": "hm",
        "state": make_state(current_agent=AgentName.MANAGER.value),
    },
    # ── Technical agent ────────────────────────────────────────────────────────
    {
        "id": "calibration_tech_superior",
        "description": "Deep technical answer with trade-offs must land in 'superior' tier (7.5-10)",
        "question": "How would you handle slowly changing dimensions in a data warehouse?",
        "answer": (
            "I choose between SCD types based on business requirements. For audit history I use "
            "Type 2 — adding effective_from / effective_to date columns and an is_current flag so "
            "point-in-time queries remain correct. For low-cardinality attributes where history "
            "doesn't matter, Type 1 overwrites are simpler. In dbt I implement this with the "
            "snapshot materialisation using the timestamp or check strategy. The key trade-off is "
            "storage cost vs query complexity — Type 2 grows the dimension table but keeps fact "
            "joins clean."
        ),
        "expected_tier": "superior",
        "agent": "tech",
        "state": make_state(
            current_agent=AgentName.TECH.value,
            status=SessionStatus.TECH_ROUND.value,
            skills=["SQL", "dbt", "Snowflake"],
        ),
    },
    {
        "id": "calibration_tech_needs_work",
        "description": "Partial-knowledge tech answer must land in 'needs_work' tier (2.5-6.0)",
        "question": "How would you handle slowly changing dimensions in a data warehouse?",
        # Partial knowledge: knows the concept exists and mentions versioning/history,
        # but can't name SCD types or explain effective dates / is_current flag.
        # Should score in needs_work (3-5), not unsatisfactory or satisfactory.
        "answer": (
            "I know there are different ways to handle this. I think you can keep a history "
            "table or add some kind of version column so you don't lose old data. "
            "It depends on how much history the business needs. I'm not sure of the exact "
            "best practice but the main idea is to preserve old values somehow."
        ),
        "expected_tier": "needs_work",
        "agent": "tech",
        # For tech calibration use technical_depth_score + relevance, not clarity.
        # clarity_score can be high even for a vague answer if it is well-phrased.
        "score_dimensions": ["technical_depth_score", "relevance_score", "confidence_score"],
        "state": make_state(
            current_agent=AgentName.TECH.value,
            status=SessionStatus.TECH_ROUND.value,
            skills=["SQL", "dbt", "Snowflake"],
        ),
    },
]

# 9. Faithfulness — feedback claims must be grounded in the transcript
#
# Two complementary scenarios:
#   grounded     — claims reference what the candidate actually said  → expect HIGH faithfulness
#   hallucinated — claims reference things never mentioned            → expect LOW faithfulness
#                  (eval PASSES when the grader correctly detects this)
FAITHFULNESS_SCENARIOS = [
    {
        "id": "faithfulness_grounded_report",
        "description": "Feedback claims must reference what the candidate actually said",
        "mode": "hr",
        "scores": {
            "hr_specialist": {"overall": 5.5, "clarity": 5.0, "relevance": 6.0, "confidence": 5.0},
        },
        "history": [
            {
                "role": "agent", "agent": "hr_specialist",
                "content": "What are your salary expectations and notice period?",
                "timestamp": datetime.utcnow().isoformat(), "question_index": 0,
            },
            {
                "role": "user", "agent": None,
                "content": (
                    "My salary expectation is around $85k and my notice period is two weeks. "
                    "I have been working as a data analyst using Python and SQL for the past "
                    "three years."
                ),
                "timestamp": datetime.utcnow().isoformat(), "question_index": None,
            },
        ],
        # Claims deliberately echo words from the transcript above
        "feedback_report": {
            "overall_score": 5.5,
            "hire_recommendation": "borderline",
            "recommendation_reason": (
                "The candidate clearly stated a salary expectation of $85k and a notice period "
                "of two weeks, which aligns with typical ranges for the role."
            ),
            "top_strengths": [
                "Clearly stated salary expectations at $85k without hesitation",
                "Mentioned three years of relevant experience with Python and SQL",
                "Provided a direct notice period of two weeks showing availability clarity",
            ],
            "improvement_areas": [
                {
                    "area": "Depth of motivation",
                    "observation": (
                        "The candidate answered the salary and notice period question but did not "
                        "elaborate on why they are interested in this particular data analyst role."
                    ),
                    "tip": "Prepare a 30-second motivation pitch before the interview.",
                    "example_better_answer": "",
                },
            ],
        },
        "hallucinated": False,   # claims ARE grounded → expect high faithfulness score
    },
    {
        "id": "faithfulness_hallucinated_report",
        "description": "Feedback referencing topics never mentioned must score low (hallucination detected)",
        "mode": "hr",
        "scores": {
            "hr_specialist": {"overall": 4.0, "clarity": 4.0, "relevance": 4.0, "confidence": 4.0},
        },
        "history": [
            {
                "role": "agent", "agent": "hr_specialist",
                "content": "Tell me about yourself.",
                "timestamp": datetime.utcnow().isoformat(), "question_index": 0,
            },
            {
                "role": "user", "agent": None,
                "content": "I'm a data analyst. I like working with data.",
                "timestamp": datetime.utcnow().isoformat(), "question_index": None,
            },
        ],
        # Claims reference topics completely absent from the minimal transcript above
        "feedback_report": {
            "overall_score": 4.0,
            "hire_recommendation": "borderline",
            "recommendation_reason": (
                "The candidate demonstrated strong Kubernetes orchestration skills and extensive "
                "React frontend experience throughout the interview."
            ),
            "top_strengths": [
                "Demonstrated deep expertise in Kubernetes container orchestration",
                "Showed strong knowledge of React component architecture and Redux state management",
                "Highlighted impressive achievements in machine learning model deployment at scale",
            ],
            "improvement_areas": [
                {
                    "area": "Communication",
                    "observation": (
                        "The candidate spoke confidently about their GraphQL API design experience "
                        "but struggled to articulate the trade-offs of their microservices architecture."
                    ),
                    "tip": "Practice explaining system design decisions clearly.",
                    "example_better_answer": "",
                },
            ],
        },
        "hallucinated": True,    # claims are NOT grounded → expect low faithfulness score
    },
]
