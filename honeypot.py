"""
honeypot.py — Detect impossible candidate profiles (injected dataset artifacts).

Three checks:
  1. yoe > years since latest graduation (worked before finishing education)
  2. "expert" skill with ~0 months of usage (claimed mastery, no time spent)
  3. sum(career_history duration_months) wildly inconsistent with
     profile.years_of_experience (impossible career timeline)

Only honeypots get hard zero. Everything else (keyword stuffers,
behavioral twins, wrong domain) scores LOW naturally — not filtered.
"""
from __future__ import annotations
import numpy as np
from datetime import date

CURRENT_YEAR = date.today().year

EXPERT_ZERO_DURATION_THRESHOLD = 6   # months; "expert" claimed with <= this is suspicious
EXPERT_ZERO_SKILL_COUNT = 3          # this many such skills triggers the flag
EXPERIENCE_MISMATCH_RATIO = 1.6      # career_history total / yoe*12 beyond this = impossible
GRAD_TOLERANCE_YEARS = 2             # allows part-time work during studies / later degrees


def detect_honeypots(
    years_of_experience: list[float],
    education_list: list[list[dict]],
    skills_list: list[list[dict]] | None = None,
    career_histories: list[list[dict]] | None = None,
) -> np.ndarray:
    """
    Returns bool array: True = honeypot (score will be forced to 0).

    Parameters
    ----------
    years_of_experience : list[float]       — from profile.years_of_experience
    education_list      : list[list[dict]]  — from education field (list per candidate)
    skills_list         : list[list[dict]]  — from skills field (list per candidate)
    career_histories    : list[list[dict]]  — from career_history field (list per candidate)
    """
    n = len(years_of_experience)
    is_honeypot = np.zeros(n, dtype=bool)

    for i, (yoe, edu_list) in enumerate(zip(years_of_experience, education_list)):

        # ── Check 1: worked before completing first degree ───────
        if edu_list:
            grad_years = [
                int(edu["end_year"]) for edu in edu_list
                if edu.get("end_year") and isinstance(edu.get("end_year"), (int, float))
                and edu["end_year"] > 1970
            ]
            if grad_years:
                earliest_grad = min(grad_years)  # first degree — career can't predate this
                max_possible_yoe = CURRENT_YEAR - earliest_grad
                if yoe > max_possible_yoe + GRAD_TOLERANCE_YEARS:
                    is_honeypot[i] = True
                    continue

        # ── Check 2: "expert" skills with ~0 time spent ──────────
        if skills_list is not None:
            skills = skills_list[i] or []
            expert_zero = sum(
                1 for sk in skills
                if sk.get("proficiency") == "expert"
                and (sk.get("duration_months") or 0) <= EXPERT_ZERO_DURATION_THRESHOLD
            )
            if expert_zero >= EXPERT_ZERO_SKILL_COUNT:
                is_honeypot[i] = True
                continue

        # ── Check 3: career timeline inconsistent with claimed YoE ─
        if career_histories is not None and yoe > 0:
            career = career_histories[i] or []
            total_months = sum(max(0, h.get("duration_months") or 0) for h in career)
            claimed_months = yoe * 12
            if claimed_months > 0:
                ratio = total_months / claimed_months
                if ratio > EXPERIENCE_MISMATCH_RATIO or ratio < (1 / EXPERIENCE_MISMATCH_RATIO):
                    is_honeypot[i] = True
                    continue

    return is_honeypot
