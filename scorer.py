"""
scorer.py — Signal composite and structural scoring.

signal_composite (0-1):
  Tier 1: Availability  (0.40) — open_to_work, last_active, verified
  Tier 2: Engagement    (0.35) — response rate, interview completion, speed
  Tier 3: Market demand (0.15) — saved_by_recruiters, profile_views, search_appearance
  Tier 4: Quality       (0.10) — profile completeness, assessments, github

structural_score (0-1):
  experience_fit (0.50) — gaussian match on total + ML years
  location_score (0.20) — Pune/Noida preferred, India ok, outside penalized
  notice_score   (0.15) — sub-30d ideal, >90d penalized
  company_score  (0.15) — product company fraction of career
"""
from __future__ import annotations
import re
import numpy as np
from datetime import date
from jd_parser import JDProfile

CURRENT_DATE = date.today()
CURRENT_YEAR = CURRENT_DATE.year

# Consulting firms named in JD as disqualifiers (soft penalty, not hard zero)
CONSULTING_FIRMS: set[str] = {
    "tcs", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "mindtree", "tech mahindra", "hexaware",
    "mphasis", "ltimindtree", "coforge",
}


# ─────────────────────────── helpers ───────────────────────────

def _gaussian(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _normalize_percentile(arr: np.ndarray) -> np.ndarray:
    """Robust percentile normalization → [0, 1]. Handles zeros and outliers."""
    p5 = np.percentile(arr, 5)
    p95 = np.percentile(arr, 95)
    if p95 == p5:
        return np.zeros_like(arr, dtype=float)
    return np.clip((arr - p5) / (p95 - p5), 0.0, 1.0)


def _days_since(date_str: str | None) -> int:
    if not date_str:
        return 999
    try:
        d = date.fromisoformat(str(date_str)[:10])
        return max(0, (CURRENT_DATE - d).days)
    except (ValueError, TypeError):
        return 999


def _parse_location_score(location: str | None, country: str | None,
                           willing_to_relocate: bool,
                           location_scores: dict[str, float]) -> float:
    if not location:
        return 0.4
    city = location.split(",")[0].strip().lower()
    score = location_scores.get(city)
    if score is not None:
        return score
    if country == "India":
        return 0.6
    # Outside India
    return 0.3 if willing_to_relocate else 0.1


def _notice_score(days: int | None) -> float:
    if days is None:
        return 0.5
    if days <= 30:
        return 1.0
    if days <= 60:
        return 0.75
    if days <= 90:
        return 0.50
    if days <= 120:
        return 0.25
    return 0.10


def _company_score(career_history: list[dict]) -> float:
    """Fraction of career NOT at consulting firms → [0, 1]."""
    if not career_history:
        return 0.5
    total_months = sum(max(0, h.get("duration_months") or 0) for h in career_history)
    if total_months == 0:
        return 0.5
    consulting_months = sum(
        max(0, h.get("duration_months") or 0)
        for h in career_history
        if (h.get("company") or "").lower().strip() in CONSULTING_FIRMS
    )
    product_fraction = 1.0 - (consulting_months / total_months)
    # Soften: full consulting = 0.3, full product = 1.0
    return 0.3 + 0.7 * product_fraction


def _estimate_ml_years(career_history: list[dict]) -> float:
    """Estimate years in ML roles based on job title keywords."""
    ML_TITLE_KEYWORDS = {
        "ml engineer", "machine learning", "ai engineer", "data scientist",
        "nlp", "search engineer", "recommendation", "applied scientist",
        "research engineer", "deep learning", "computer vision",
    }
    ml_months = sum(
        max(0, h.get("duration_months") or 0)
        for h in (career_history or [])
        if any(kw in (h.get("title") or "").lower() for kw in ML_TITLE_KEYWORDS)
    )
    return ml_months / 12.0


# ─────────────────────────── main scorers ───────────────────────────

def compute_signal_composite(signals_list: list[dict]) -> np.ndarray:
    """
    Input:  list of redrob_signals dicts (one per candidate)
    Output: np.ndarray shape (N,) in [0, 1]
    """
    n = len(signals_list)

    # ── raw arrays ──────────────────────────────────────────────
    open_to_work     = np.array([float(bool(s.get("open_to_work_flag")))         for s in signals_list])
    days_inactive    = np.array([_days_since(s.get("last_active_date"))           for s in signals_list], dtype=float)
    verified_email   = np.array([float(bool(s.get("verified_email")))             for s in signals_list])
    verified_phone   = np.array([float(bool(s.get("verified_phone")))             for s in signals_list])

    rrr              = np.array([float(s.get("recruiter_response_rate") or 0)     for s in signals_list])
    icr              = np.array([float(s.get("interview_completion_rate") or 0)   for s in signals_list])
    resp_hours       = np.array([float(s.get("avg_response_time_hours") or 72)    for s in signals_list])
    oar_raw          = np.array([s.get("offer_acceptance_rate") for s in signals_list], dtype=float)

    saved            = np.array([float(s.get("saved_by_recruiters_30d") or 0)     for s in signals_list])
    views            = np.array([float(s.get("profile_views_received_30d") or 0)  for s in signals_list])
    searches         = np.array([float(s.get("search_appearance_30d") or 0)       for s in signals_list])

    completeness     = np.array([float(s.get("profile_completeness_score") or 0)  for s in signals_list]) / 100.0
    endorsements     = np.array([float(s.get("endorsements_received") or 0)       for s in signals_list])
    github_raw       = np.array([s.get("github_activity_score") for s in signals_list], dtype=float)

    # ── derived ──────────────────────────────────────────────────
    # days_inactive decay: 0 days = 1.0, 180+ days = 0.0
    days_score = np.clip(1.0 - days_inactive / 180.0, 0.0, 1.0)

    # response speed: faster = higher
    resp_speed = 1.0 / (1.0 + resp_hours / 24.0)

    # offer_acceptance: -1 (no prior offers) → neutral 0.5
    oar = np.where(oar_raw == -1, 0.5, np.clip(oar_raw, 0.0, 1.0))

    # github: -1 (no GitHub linked) → 0.0, not a penalty
    github = np.where(github_raw == -1, 0.0, np.clip(github_raw / 100.0, 0.0, 1.0))

    # avg skill assessment per candidate
    def avg_assessment(s: dict) -> float:
        scores = s.get("skill_assessment_scores") or {}
        if not scores:
            return 0.0
        vals = [v for v in scores.values() if isinstance(v, (int, float))]
        return (sum(vals) / len(vals) / 100.0) if vals else 0.0

    assessments = np.array([avg_assessment(s) for s in signals_list])

    # percentile-normalize demand signals
    saved_n    = _normalize_percentile(saved)
    views_n    = _normalize_percentile(views)
    searches_n = _normalize_percentile(searches)
    endorse_n  = _normalize_percentile(endorsements)

    # ── tier scores ──────────────────────────────────────────────
    # Tier 1: Availability (0.40)
    availability = (
        open_to_work  * 0.35
      + days_score    * 0.40
      + verified_email* 0.15
      + verified_phone* 0.10
    )

    # Tier 2: Engagement (0.35)
    engagement = (
        rrr        * 0.40
      + icr        * 0.30
      + resp_speed * 0.20
      + oar        * 0.10
    )

    # Tier 3: Market demand (0.15)
    demand = (
        saved_n    * 0.50
      + views_n    * 0.30
      + searches_n * 0.20
    )

    # Tier 4: Quality (0.10)
    quality = (
        completeness * 0.40
      + endorse_n    * 0.25
      + assessments  * 0.25
      + github       * 0.10
    )

    composite = (
        availability * 0.40
      + engagement   * 0.35
      + demand       * 0.15
      + quality      * 0.10
    )

    return np.clip(composite, 0.0, 1.0)


def compute_structural_score(
    profiles: list[dict],
    signals_list: list[dict],
    career_histories: list[list[dict]],
    jd: JDProfile,
) -> np.ndarray:
    """
    Input:  profile dicts, signal dicts, career history lists
    Output: np.ndarray shape (N,) in [0, 1]
    """
    n = len(profiles)

    exp_fit     = np.zeros(n)
    loc_scores  = np.zeros(n)
    notice_sc   = np.zeros(n)
    co_scores   = np.zeros(n)

    for i, (profile, signals, career) in enumerate(zip(profiles, signals_list, career_histories)):
        # ── experience fit (gaussian) ────────────────────────────
        yoe = float((profile or {}).get("years_of_experience") or 0)
        total_fit = float(_gaussian(np.array([yoe]), mu=jd.ideal_exp, sigma=2.0)[0])

        ml_years = _estimate_ml_years(career or [])
        ml_fit = float(_gaussian(np.array([ml_years]), mu=jd.ideal_ml_exp, sigma=1.5)[0])
        exp_fit[i] = 0.5 * total_fit + 0.5 * ml_fit

        # ── location ─────────────────────────────────────────────
        loc = (profile or {}).get("location", "")
        country = (profile or {}).get("country", "")
        relocate = bool((signals or {}).get("willing_to_relocate"))
        loc_scores[i] = _parse_location_score(loc, country, relocate, jd.location_scores)

        # ── notice period ─────────────────────────────────────────
        notice_days = (signals or {}).get("notice_period_days")
        notice_sc[i] = _notice_score(notice_days)

        # ── company type ─────────────────────────────────────────
        co_scores[i] = _company_score(career or [])

    structural = (
        exp_fit    * 0.50
      + loc_scores * 0.20
      + notice_sc  * 0.15
      + co_scores  * 0.15
    )

    return np.clip(structural, 0.0, 1.0)
