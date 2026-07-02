"""
indexer.py — Inverted index on candidate career text.

Builds: token → frozenset of row indices
Query: JD synonym tokens (union/OR) → set of matching candidate indices

Goal is HIGH RECALL (wide net). False positives are OK —
cross-encoder handles precision. False negatives are NOT OK.

Queries career_history descriptions + profile summary ONLY.
Skills list is intentionally excluded (JD says it's a trap).
"""
from __future__ import annotations
import re
from collections import defaultdict


_SHORT_DOMAIN_TERMS = {"ml", "ai", "ir", "cv", "bi", "ds", "nn"}


def tokenize(text: str) -> set[str]:
    """Lowercase alphabetic tokens, length > 2 (plus known 2-letter domain acronyms)."""
    if not text:
        return set()
    tokens = re.findall(r'[a-z][a-z0-9]*', text.lower())
    return {t for t in tokens if len(t) > 2 or t in _SHORT_DOMAIN_TERMS}


def build_work_texts(
    profiles: list[dict],
    career_histories: list[list[dict]],
) -> list[str]:
    """
    Build work_text per candidate:
      profile.summary + latest 3 role (title + company + description)

    Does NOT include skills list — intentional.
    """
    work_texts = []
    for profile, career in zip(profiles, career_histories):
        parts = []
        summary = (profile or {}).get("summary", "") or ""
        if summary:
            parts.append(summary)
        # Don't assume career_history is pre-sorted — take latest 3 by start_date
        sorted_career = sorted(
            (job for job in (career or []) if isinstance(job, dict)),
            key=lambda j: j.get("start_date") or "",
            reverse=True,
        )
        for job in sorted_career[:3]:
            title = job.get("title", "") or ""
            company = job.get("company", "") or ""
            desc = job.get("description", "") or ""
            if title or desc:
                parts.append(f"{title} at {company}: {desc}")
        # Cap at 3000 chars — keeps cross-encoder input manageable
        work_texts.append(" ".join(parts)[:3000])
    return work_texts


def build_index(work_texts: list[str]) -> dict[str, set[int]]:
    """
    Build inverted index: token → set of row indices.
    """
    index: dict[str, set[int]] = defaultdict(set)
    for idx, text in enumerate(work_texts):
        for token in tokenize(text):
            index[token].add(idx)
    return dict(index)


def query_index(
    index: dict[str, set[int]],
    query_terms: set[str],
    min_term_matches: int = 1,
) -> list[int]:
    """
    Return candidate indices matching ANY query term (union / OR).

    min_term_matches: candidate must appear in at least N term sets.
    Default 1 = very broad (maximum recall).
    Raise to 2 if too many candidates pass through.
    """
    if min_term_matches == 1:
        # Fast path: simple union
        matched: set[int] = set()
        for term in query_terms:
            if term in index:
                matched |= index[term]
        return sorted(matched)

    # Slower path: count per-candidate term matches
    from collections import Counter
    term_counts: Counter = Counter()
    for term in query_terms:
        if term in index:
            for idx in index[term]:
                term_counts[idx] += 1
    return sorted(idx for idx, count in term_counts.items() if count >= min_term_matches)
