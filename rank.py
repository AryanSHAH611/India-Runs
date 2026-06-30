"""
Redrob AI Candidate Ranking System
===================================
Multi-signal scoring system that ranks 100,000 candidates against a
Senior AI Engineer job description.

Architecture:
  - Layer 1: Hard disqualifiers (filters out ~60-70% of clearly irrelevant candidates)
  - Layer 2: Structured feature scoring (skills, experience, career trajectory)
  - Layer 3: Behavioral signal integration (engagement, availability, reliability)
  - Layer 4: Honeypot detection (timeline contradictions, impossible profiles)
  - Layer 5: Final weighted composite scoring

Runs fully offline, CPU only, <5 min on 100K candidates.
"""

import json
import csv
import re
import argparse
import sys
from datetime import date, datetime
from collections import Counter
from typing import Optional

# ─── Constants ───────────────────────────────────────────────────────────────

REFERENCE_DATE = date(2026, 6, 30)  # hackathon reference date

# Skills required by JD — weighted by criticality
MUST_HAVE_SKILLS = {
    # Embeddings / retrieval — explicitly required
    "sentence-transformers": 10, "openai embeddings": 8, "bge": 8, "e5": 8,
    "embeddings": 9, "semantic search": 8, "vector search": 9, "dense retrieval": 9,
    "bi-encoder": 7, "cross-encoder": 7, "retrieval": 8,
    # Vector DBs / hybrid search
    "pinecone": 8, "weaviate": 8, "qdrant": 8, "milvus": 9, "faiss": 8,
    "opensearch": 7, "elasticsearch": 7, "vector database": 9, "vector db": 9,
    "hybrid search": 9, "ann": 7, "approximate nearest neighbor": 7,
    # Ranking / evaluation
    "learning to rank": 8, "ltr": 8, "ndcg": 8, "mrr": 7, "bm25": 7,
    "information retrieval": 8, "ranking": 7, "re-ranking": 8, "reranking": 8,
    "a/b testing": 6, "evaluation framework": 7,
    # LLM / modern NLP
    "llm": 8, "large language model": 8, "rag": 9, "retrieval augmented": 8,
    "fine-tuning": 7, "lora": 7, "qlora": 7, "peft": 7, "instruction tuning": 7,
    "transformers": 8, "bert": 7, "nlp": 7, "natural language processing": 7,
    "hugging face": 7, "huggingface": 7,
    # Python — explicitly required
    "python": 6,
    # Nice to have (lower weights)
    "xgboost": 4, "lightgbm": 4, "distributed systems": 4,
    "inference optimization": 4, "open source": 3,
}

# Skills for roles JD explicitly disqualifies
DISQUALIFY_SKILLS = {
    "computer vision", "cv", "image classification", "object detection",
    "speech recognition", "asr", "tts", "text to speech", "robotics",
    "photoshop", "figma", "illustrator", "react", "angular", "vue",
    "sales", "marketing", "seo", "crm", "six sigma", "scrum",
}

# IT services / consulting companies — JD disqualifies entire-career at these
CONSULTING_FIRMS = {
    "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mphasis", "l&t infotech",
    "ltimindtree", "mindtree",  # mindtree (now LTIMindtree) is IT services
    "hexaware", "mastech", "syntel", "niit technologies",
}

# Indian metro cities that JD accepts
PREFERRED_LOCATIONS = {
    "pune", "noida", "hyderabad", "mumbai", "delhi", "gurugram", "gurgaon",
    "bengaluru", "bangalore", "chennai", "kolkata", "india",
}

# ─── Helpers ─────────────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    return text.lower().strip()

def days_since(date_str: Optional[str]) -> int:
    """Days since a date string (YYYY-MM-DD). Returns large number if missing."""
    if not date_str:
        return 9999
    try:
        d = datetime.strptime(date_str, "%Y-%m-%d").date()
        return (REFERENCE_DATE - d).days
    except Exception:
        return 9999

def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))

# ─── Disqualifier Detection ────────────────────────────────────────────────

def check_disqualifiers(c: dict) -> tuple[bool, list[str]]:
    """
    Returns (is_disqualified, reasons).
    Hard disqualifiers from the JD.
    """
    profile = c.get("profile", {})
    career = c.get("career_history", [])
    signals = c.get("redrob_signals", {})
    reasons = []

    yoe = profile.get("years_of_experience", 0) or 0

    # 1. Experience range check (extremely generous: 1-20 years)
    if yoe < 1:
        reasons.append("too junior (<1 yr)")

    # 2. Pure consulting-only career (all jobs at consulting firms)
    non_consulting_jobs = [
        j for j in career
        if not any(firm in normalize(j.get("company", "")) for firm in CONSULTING_FIRMS)
    ]
    if career and len(non_consulting_jobs) == 0:
        reasons.append("entire career at consulting firms")

    # 3. Pure research — no production deployment signals
    # (detected via title patterns, not hard-disqualified unless overwhelming)

    # 4. Outside India + unwilling to relocate (JD: India-focused)
    location = normalize(profile.get("location", ""))
    country = normalize(profile.get("country", ""))
    in_india = any(city in location for city in PREFERRED_LOCATIONS) or country == "india"
    willing_to_relocate = signals.get("willing_to_relocate", False)
    if not in_india and not willing_to_relocate:
        reasons.append("outside India, not willing to relocate")

    # 5. Completely irrelevant domain — primary skills are non-AI/non-CS
    skill_names = {normalize(s["name"]) for s in c.get("skills", [])}
    irrelevant_only = len(skill_names - DISQUALIFY_SKILLS) == 0 and len(skill_names) > 0
    if irrelevant_only:
        reasons.append("skills entirely in disqualified domains")

    return len(reasons) > 0, reasons


def detect_honeypot(c: dict) -> bool:
    """
    Detect subtly impossible profiles (honeypots).
    Returns True if honeypot detected.
    """
    profile = c.get("profile", {})
    career = c.get("career_history", [])

    yoe = profile.get("years_of_experience", 0) or 0

    for job in career:
        start_str = job.get("start_date", "")
        if not start_str:
            continue
        try:
            start = datetime.strptime(start_str, "%Y-%m-%d").date()
        except Exception:
            continue

        # Check: experience at company predates reasonable founding
        # (we can't check actual founding dates, but check for future dates)
        if start > REFERENCE_DATE:
            return True  # future start date

        end_str = job.get("end_date")
        if end_str:
            try:
                end = datetime.strptime(end_str, "%Y-%m-%d").date()
                if end > REFERENCE_DATE:
                    return True  # future end date
                if end < start:
                    return True  # end before start
            except Exception:
                pass

    # Check: impossible YoE vs career timeline
    if career:
        earliest_start = None
        for job in career:
            s = job.get("start_date", "")
            if s:
                try:
                    d = datetime.strptime(s, "%Y-%m-%d").date()
                    if earliest_start is None or d < earliest_start:
                        earliest_start = d
                except Exception:
                    pass
        if earliest_start:
            implied_yoe = (REFERENCE_DATE - earliest_start).days / 365.25
            # If claimed YoE is way more than career spans
            if yoe > implied_yoe + 5:
                return True

    # Check: expert in 10+ skills but 0 total experience duration
    skills = c.get("skills", [])
    expert_skills = [s for s in skills if s.get("proficiency") == "expert"]
    if len(expert_skills) > 8 and yoe < 3:
        return True

    # Contradictory signals: very high skill proficiency but 0-duration usage
    zero_duration_experts = [
        s for s in skills
        if s.get("proficiency") in ("advanced", "expert") and s.get("duration_months", 1) == 0
    ]
    if len(zero_duration_experts) > 5:
        return True

    return False


# ─── Skill Scoring ───────────────────────────────────────────────────────────

def score_skills(c: dict) -> tuple[float, dict]:
    """
    Score candidate skills against JD requirements.
    Returns (score_0_to_1, details_dict).
    """
    skills = c.get("skills", [])
    signals = c.get("redrob_signals", {})
    assessment_scores = signals.get("skill_assessment_scores", {}) or {}

    skill_map = {}
    for s in skills:
        name = normalize(s["name"])
        skill_map[name] = s

    total_possible = sum(MUST_HAVE_SKILLS.values())
    earned = 0.0
    matched = []
    bonus_skills = []

    for jd_skill, weight in MUST_HAVE_SKILLS.items():
        best_match = None
        best_score = 0.0

        for candidate_skill, sdata in skill_map.items():
            # Exact or substring match
            if jd_skill == candidate_skill or jd_skill in candidate_skill or candidate_skill in jd_skill:
                proficiency_mult = {
                    "beginner": 0.3, "intermediate": 0.6,
                    "advanced": 0.85, "expert": 1.0
                }.get(sdata.get("proficiency", "beginner"), 0.4)

                # Duration bonus (capped at 48 months = full credit)
                duration = sdata.get("duration_months", 0) or 0
                duration_mult = clamp(duration / 36.0, 0.3, 1.0)

                # Endorsement bonus
                endorsements = sdata.get("endorsements", 0) or 0
                endorse_mult = clamp(1.0 + endorsements / 100.0, 1.0, 1.3)

                # Assessment score bonus
                assess_bonus = 0.0
                for akey, aval in assessment_scores.items():
                    if jd_skill in normalize(akey) or normalize(akey) in jd_skill:
                        # Assessment score 0-100, add up to 20% bonus
                        assess_bonus = (aval / 100.0) * 0.2
                        break

                match_score = proficiency_mult * duration_mult * endorse_mult + assess_bonus
                if match_score > best_score:
                    best_score = match_score
                    best_match = candidate_skill

        if best_match:
            earned += weight * best_score
            matched.append(best_match)

    # Bonus: check career descriptions for implicit skill usage
    description_text = " ".join(
        normalize(j.get("description", "")) for j in c.get("career_history", [])
    )
    summary_text = normalize(c.get("profile", {}).get("summary", ""))
    full_text = description_text + " " + summary_text

    description_bonus = 0.0
    for jd_skill in ["embeddings", "vector", "retrieval", "ranking", "nlp", "rag",
                      "fine-tun", "transformer", "bert", "semantic", "bm25", "ndcg"]:
        if jd_skill in full_text:
            description_bonus += 2.0
    description_bonus = min(description_bonus, 15.0)

    raw_score = earned + description_bonus
    normalized_score = clamp(raw_score / total_possible, 0.0, 1.0)

    return normalized_score, {
        "matched_skills": matched,
        "earned": earned,
        "description_bonus": description_bonus,
        "total_possible": total_possible,
    }


# ─── Experience & Career Scoring ─────────────────────────────────────────────

def score_experience(c: dict) -> tuple[float, dict]:
    """Score experience level, trajectory, and company quality."""
    profile = c.get("profile", {})
    career = c.get("career_history", [])

    yoe = profile.get("years_of_experience", 0) or 0
    details = {}

    # YoE score — JD says 5-9 years is sweet spot, but flexible
    # Peak at 6-8 years, penalty for <3 or >15
    if yoe < 2:
        yoe_score = 0.1
    elif yoe < 4:
        yoe_score = 0.4 + (yoe - 2) * 0.15
    elif yoe < 5:
        yoe_score = 0.7 + (yoe - 4) * 0.1
    elif yoe <= 9:
        yoe_score = 0.85 + (min(yoe, 8) - 5) * 0.03
    elif yoe <= 12:
        yoe_score = 0.9 - (yoe - 9) * 0.03
    else:
        yoe_score = 0.75 - (yoe - 12) * 0.02
    yoe_score = clamp(yoe_score, 0.0, 1.0)
    details["yoe_score"] = yoe_score
    details["yoe"] = yoe

    # Company quality / type scoring
    company_score = 0.5  # default
    has_product_company = False
    has_startup_experience = False
    total_consulting_months = 0
    total_career_months = 0

    for job in career:
        company = normalize(job.get("company", ""))
        size = job.get("company_size", "") or ""
        industry = normalize(job.get("industry", ""))
        duration = job.get("duration_months", 0) or 0
        total_career_months += duration

        is_consulting = any(firm in company for firm in CONSULTING_FIRMS)
        if is_consulting:
            total_consulting_months += duration

        # Product company signals
        if not is_consulting and size in ("51-200", "201-500", "1001-5000"):
            has_product_company = True

        # Startup signals (early stage)
        if size in ("1-10", "11-50", "51-200"):
            has_startup_experience = True

    # Penalize heavy consulting concentration
    consulting_ratio = total_consulting_months / max(total_career_months, 1)
    if consulting_ratio > 0.8:
        company_score = 0.25
    elif consulting_ratio > 0.5:
        company_score = 0.45
    elif has_product_company:
        company_score = 0.75 + (0.15 if has_startup_experience else 0.0)
    else:
        company_score = 0.55

    details["company_score"] = company_score
    details["consulting_ratio"] = consulting_ratio

    # Title / seniority scoring
    current_title = normalize(profile.get("current_title", ""))
    ai_titles = ["ai engineer", "ml engineer", "machine learning", "nlp engineer",
                 "data scientist", "research engineer", "applied scientist",
                 "search engineer", "ranking engineer", "retrieval", "llm engineer"]
    senior_markers = ["senior", "staff", "principal", "lead", "head", "founding"]

    title_ai_score = 0.3
    for t in ai_titles:
        if t in current_title:
            title_ai_score = 0.7
            break

    # Extra for senior AI role
    if any(m in current_title for m in senior_markers) and title_ai_score > 0.5:
        title_ai_score = min(title_ai_score + 0.2, 1.0)

    details["title_score"] = title_ai_score

    # Job tenure — check for excessive job hopping (< 1 year average)
    if len(career) >= 3:
        avg_tenure = total_career_months / len(career)
        if avg_tenure < 12:
            tenure_penalty = 0.15
        elif avg_tenure < 18:
            tenure_penalty = 0.05
        else:
            tenure_penalty = 0.0
    else:
        tenure_penalty = 0.0
    details["tenure_penalty"] = tenure_penalty

    # Production ML in career descriptions
    prod_ml_score = 0.0
    prod_keywords = [
        "deployed", "production", "serving", "inference", "api",
        "embedding", "vector", "retrieval", "ranking", "search",
        "rag", "fine-tun", "transformer", "llm", "bert",
        "real-time", "scale", "latency", "throughput",
    ]
    for job in career:
        desc = normalize(job.get("description", ""))
        hits = sum(1 for kw in prod_keywords if kw in desc)
        prod_ml_score += hits * 0.05
    prod_ml_score = clamp(prod_ml_score, 0.0, 1.0)
    details["prod_ml_score"] = prod_ml_score

    # Composite
    experience_score = (
        yoe_score * 0.30 +
        company_score * 0.25 +
        title_ai_score * 0.20 +
        prod_ml_score * 0.25
    ) - tenure_penalty

    return clamp(experience_score, 0.0, 1.0), details


# ─── Education Scoring ──────────────────────────────────────────────────────

def score_education(c: dict) -> float:
    edu = c.get("education", [])
    if not edu:
        return 0.4  # neutral — JD doesn't make education a hard requirement

    best = 0.0
    tier_scores = {"tier_1": 0.9, "tier_2": 0.75, "tier_3": 0.55, "tier_4": 0.40}
    degree_scores = {
        "phd": 0.95, "ph.d": 0.95, "m.tech": 0.85, "m.e.": 0.85,
        "m.s.": 0.80, "ms": 0.80, "mtech": 0.85, "me": 0.80,
        "b.tech": 0.70, "b.e.": 0.70, "btech": 0.70, "be": 0.70,
        "b.sc": 0.65, "bsc": 0.65, "mca": 0.72, "bca": 0.60,
    }
    for e in edu:
        tier = e.get("tier", "tier_4")
        degree_raw = normalize(e.get("degree", ""))
        field = normalize(e.get("field_of_study", ""))

        tier_val = tier_scores.get(tier, 0.40)
        deg_val = 0.60
        for dk, dv in degree_scores.items():
            if dk in degree_raw:
                deg_val = dv
                break

        # Field relevance
        field_bonus = 0.0
        if any(f in field for f in ["computer science", "artificial intelligence",
                                     "machine learning", "information technology",
                                     "data science", "electronics"]):
            field_bonus = 0.1

        score = (tier_val * 0.5 + deg_val * 0.4) + field_bonus
        best = max(best, score)

    return clamp(best, 0.0, 1.0)


# ─── Behavioral Signal Scoring ────────────────────────────────────────────

def score_behavioral(c: dict) -> tuple[float, dict]:
    """Score engagement, availability, and reliability signals."""
    sig = c.get("redrob_signals", {})
    details = {}

    # ── Availability ──
    # Open to work
    open_to_work = 1.0 if sig.get("open_to_work_flag", False) else 0.3
    details["open_to_work"] = open_to_work

    # Recency of activity (JD wants responsive candidates)
    days_inactive = days_since(sig.get("last_active_date"))
    if days_inactive < 7:
        activity_score = 1.0
    elif days_inactive < 30:
        activity_score = 0.85
    elif days_inactive < 90:
        activity_score = 0.65
    elif days_inactive < 180:
        activity_score = 0.40
    else:
        activity_score = 0.15
    details["activity_score"] = activity_score

    # Notice period — JD prefers <30 days, accepts up to 30 days
    notice = sig.get("notice_period_days", 90) or 90
    if notice <= 30:
        notice_score = 1.0
    elif notice <= 60:
        notice_score = 0.70
    elif notice <= 90:
        notice_score = 0.45
    else:
        notice_score = 0.20
    details["notice_score"] = notice_score

    # Work mode preference — JD says hybrid in Pune/Noida
    work_mode = sig.get("preferred_work_mode", "")
    work_mode_score = {
        "hybrid": 1.0, "flexible": 0.85, "onsite": 0.70, "remote": 0.40
    }.get(work_mode, 0.6)
    details["work_mode_score"] = work_mode_score

    # ── Engagement / reliability ──
    response_rate = sig.get("recruiter_response_rate", 0.5) or 0.5
    avg_response_time = sig.get("avg_response_time_hours", 48) or 48
    interview_completion = sig.get("interview_completion_rate", 0.7) or 0.7
    offer_acceptance = sig.get("offer_acceptance_rate", -1)

    # Response rate score
    resp_score = clamp(response_rate, 0.0, 1.0)

    # Response time score (lower is better)
    if avg_response_time < 4:
        rt_score = 1.0
    elif avg_response_time < 24:
        rt_score = 0.85
    elif avg_response_time < 72:
        rt_score = 0.60
    else:
        rt_score = 0.30
    details["response_score"] = (resp_score + rt_score) / 2

    # Interview reliability
    details["interview_score"] = clamp(interview_completion, 0.0, 1.0)

    # Offer acceptance (only if they have prior offers; -1 means none)
    if offer_acceptance >= 0:
        details["offer_score"] = clamp(offer_acceptance, 0.0, 1.0)
    else:
        details["offer_score"] = 0.65  # neutral

    # ── GitHub activity (important for JD) ──
    github_score = sig.get("github_activity_score", -1)
    if github_score < 0:
        gh_score = 0.3  # no GitHub linked
    else:
        gh_score = clamp(github_score / 80.0, 0.0, 1.0)  # 80+ = full score
    details["github_score"] = gh_score

    # ── Profile quality signals ──
    completeness = sig.get("profile_completeness_score", 50) or 50
    completeness_score = clamp(completeness / 100.0, 0.0, 1.0)

    saved_by_recruiters = min(sig.get("saved_by_recruiters_30d", 0) or 0, 20)
    recruiter_interest = saved_by_recruiters / 20.0

    details["completeness_score"] = completeness_score

    # ── Composite behavioral score ──
    behavioral = (
        open_to_work * 0.15 +
        activity_score * 0.20 +
        notice_score * 0.15 +
        details["response_score"] * 0.10 +
        details["interview_score"] * 0.10 +
        details["offer_score"] * 0.05 +
        gh_score * 0.10 +
        completeness_score * 0.08 +
        recruiter_interest * 0.05 +
        work_mode_score * 0.02
    )

    return clamp(behavioral, 0.0, 1.0), details


# ─── Location Scoring ─────────────────────────────────────────────────────

def score_location(c: dict) -> float:
    profile = c.get("profile", {})
    signals = c.get("redrob_signals", {})
    location = normalize(profile.get("location", ""))
    country = normalize(profile.get("country", ""))

    # Tier 1: Already in preferred Indian cities
    top_cities = {"pune", "noida", "gurugram", "gurgaon"}
    good_cities = {"hyderabad", "mumbai", "delhi", "bengaluru", "bangalore",
                   "chennai", "kolkata", "ncr", "delhi ncr"}

    if any(city in location for city in top_cities):
        return 1.0
    if any(city in location for city in good_cities):
        return 0.85
    if country == "india" or "india" in location:
        return 0.70  # elsewhere in India

    # Outside India
    willing = signals.get("willing_to_relocate", False)
    return 0.40 if willing else 0.10


# ─── Final Composite Score ────────────────────────────────────────────────

WEIGHTS = {
    "skills": 0.38,
    "experience": 0.28,
    "behavioral": 0.18,
    "education": 0.06,
    "location": 0.10,
}

def compute_composite(c: dict) -> tuple[float, dict]:
    skill_score, skill_details = score_skills(c)
    exp_score, exp_details = score_experience(c)
    behavioral_score, beh_details = score_behavioral(c)
    edu_score = score_education(c)
    loc_score = score_location(c)

    composite = (
        skill_score * WEIGHTS["skills"] +
        exp_score * WEIGHTS["experience"] +
        behavioral_score * WEIGHTS["behavioral"] +
        edu_score * WEIGHTS["education"] +
        loc_score * WEIGHTS["location"]
    )

    return clamp(composite, 0.0, 1.0), {
        "skill_score": skill_score,
        "exp_score": exp_score,
        "behavioral_score": behavioral_score,
        "edu_score": edu_score,
        "loc_score": loc_score,
        "skill_details": skill_details,
        "exp_details": exp_details,
        "beh_details": beh_details,
    }


# ─── Reasoning Generator ──────────────────────────────────────────────────

def generate_reasoning(c: dict, details: dict, rank: int) -> str:
    """Generate specific, fact-grounded reasoning for each candidate."""
    profile = c.get("profile", {})
    signals = c.get("redrob_signals", {})
    career = c.get("career_history", [])

    yoe = profile.get("years_of_experience", 0) or 0
    title = profile.get("current_title", "Unknown")
    company = profile.get("current_company", "Unknown")
    location = profile.get("location", "Unknown")
    notice = signals.get("notice_period_days", 90)

    sd = details.get("skill_details", {})
    matched = sd.get("matched_skills", [])[:4]

    exp_details = details.get("exp_details", {})
    beh = details.get("beh_details", {})

    skill_score = details.get("skill_score", 0)
    exp_score = details.get("exp_score", 0)
    behavioral_score = details.get("behavioral_score", 0)

    parts = []

    # Opening: title + experience
    parts.append(f"{title} at {company} with {yoe:.1f}y experience")

    # Skill match
    if matched:
        parts.append(f"matches on {', '.join(matched[:3])}")
    elif skill_score < 0.3:
        parts.append("limited relevant AI/retrieval skill match")

    # Production ML context from career
    prod_kw_found = []
    for job in career[:2]:
        desc = normalize(job.get("description", ""))
        for kw in ["embedding", "vector", "retrieval", "ranking", "rag", "fine-tun",
                    "transformer", "semantic search", "deployed", "production"]:
            if kw in desc and kw not in prod_kw_found:
                prod_kw_found.append(kw)
    if prod_kw_found:
        parts.append(f"career descriptions mention {', '.join(prod_kw_found[:2])}")

    # GitHub
    gh = signals.get("github_activity_score", -1)
    if gh > 50:
        parts.append(f"strong GitHub activity ({gh:.0f}/100)")
    elif gh < 0:
        parts.append("no GitHub linked")

    # Notice period concern
    if notice > 60:
        parts.append(f"notice period concern ({notice}d)")
    elif notice <= 30:
        parts.append(f"quick availability ({notice}d notice)")

    # Location
    preferred = {"pune", "noida", "gurgaon", "gurugram", "hyderabad", "mumbai", "delhi", "bengaluru", "bangalore"}
    if any(city in normalize(location) for city in preferred):
        parts.append(f"based in {location}")
    elif not signals.get("willing_to_relocate"):
        parts.append(f"located in {location}, not willing to relocate")

    # Activity
    days = days_since(signals.get("last_active_date"))
    if days > 180:
        parts.append(f"inactive for {days}d")
    elif days < 14:
        parts.append("recently active")

    # Consulting concern
    if exp_details.get("consulting_ratio", 0) > 0.5:
        parts.append("predominantly consulting-firm background")

    # Combine into 1-2 sentences
    sentence1 = parts[0].capitalize()
    if len(parts) > 1:
        sentence1 += f"; {parts[1]}"
    if len(parts) > 2:
        sentence1 += f"; {parts[2]}"

    sentence2 = ""
    if len(parts) > 3:
        sentence2 = ". " + "; ".join(p.capitalize() for p in parts[3:6]) + "."

    return (sentence1 + sentence2).strip()


# ─── Main Ranking Pipeline ────────────────────────────────────────────────

def rank_candidates(candidates_path: str, output_path: str, top_n: int = 100):
    print(f"Loading candidates from {candidates_path}...", flush=True)

    candidates = []
    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))

    print(f"Loaded {len(candidates):,} candidates", flush=True)
    print("Scoring candidates...", flush=True)

    scored = []
    disqualified = 0
    honeypots = 0
    errors = 0

    for i, c in enumerate(candidates):
        if i % 10000 == 0:
            print(f"  Processed {i:,}/{len(candidates):,}...", flush=True)

        try:
            cid = c.get("candidate_id", f"CAND_{i:07d}")

            # Honeypot check
            if detect_honeypot(c):
                honeypots += 1
                # Give very low score but don't fully exclude (let them rank at bottom)
                scored.append((cid, 0.001, {}))
                continue

            # Hard disqualifiers
            is_dq, dq_reasons = check_disqualifiers(c)
            if is_dq:
                disqualified += 1
                scored.append((cid, 0.001 + 0.001 * len(dq_reasons), {}))
                continue

            # Full scoring
            composite, details = compute_composite(c)
            scored.append((cid, composite, details))

        except Exception as e:
            errors += 1
            cid = c.get("candidate_id", f"CAND_{i:07d}")
            scored.append((cid, 0.0, {}))

    print(f"Scoring complete. Disqualified: {disqualified:,}, Honeypots: {honeypots:,}, Errors: {errors:,}", flush=True)

    # Sort by score descending
    scored.sort(key=lambda x: x[1], reverse=True)

    # Take top N
    top = scored[:top_n]

    print(f"Generating reasoning for top {top_n}...", flush=True)

    # Build candidate lookup for reasoning
    cand_lookup = {c.get("candidate_id"): c for c in candidates}

    rows = []
    for rank_pos, (cid, score, details) in enumerate(top, start=1):
        c = cand_lookup.get(cid, {})
        reasoning = generate_reasoning(c, details, rank_pos)
        rows.append({
            "candidate_id": cid,
            "rank": rank_pos,
            "score": round(score, 6),
            "reasoning": reasoning,
        })

    # Write CSV
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[OK] Submission written to {output_path}")
    print(f"   Top score: {rows[0]['score']:.4f}")
    print(f"   Rank 100 score: {rows[-1]['score']:.4f}")
    print(f"\nTop 5 candidates:")
    for r in rows[:5]:
        print(f"  [{r['rank']}] {r['candidate_id']} (score={r['score']:.4f})")
        print(f"      {r['reasoning'][:100]}...")

    return rows


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Redrob AI Candidate Ranker")
    parser.add_argument("--candidates", default="candidates.jsonl",
                        help="Path to candidates.jsonl file")
    parser.add_argument("--out", default="submission.csv",
                        help="Output CSV path")
    parser.add_argument("--top", type=int, default=100,
                        help="Number of top candidates to include")
    args = parser.parse_args()

    import time
    t0 = time.time()
    rank_candidates(args.candidates, args.out, args.top)
    elapsed = time.time() - t0
    print(f"\nTotal runtime: {elapsed:.1f}s")
