"""
rank.py — Main ranking pipeline.

Usage:
  uv run python rank.py --candidates candidates.jsonl --jd job_description.md --out team_xxx.csv
  uv run python rank.py --candidates candidates.jsonl --jd job_description.md --out team_xxx.csv --test-n 1000

Output CSV columns (validator-compliant):
  candidate_id, rank, score, reasoning
  - 100 rows, ranks 1-100, score non-increasing, tie-break by candidate_id asc

Pipeline:
  Stage 1: Load + hard filter (polars)                   ~0.5s
  Stage 2: Inverted index on career descriptions          ~1.0s
  Stage 3: Signal pre-filter                              ~0.1s
  Stage 4: Cross-encoder scoring (ms-marco-MiniLM-L-6-v2) ~3-5s on filtered set
  Stage 5: Final weighted score + top 100                 ~0.1s
  Stage 6: Write CSV                                      ~0.1s

Weights: CE=0.50, signals=0.35, structural=0.15
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import polars as pl
from sentence_transformers import CrossEncoder

from honeypot import detect_honeypots
from indexer import build_index, build_work_texts, query_index
from jd_parser import parse_jd
from scorer import compute_signal_composite, compute_structural_score

# ── Timing starts at module load (before argparse) ──────────────
_T0 = time.perf_counter()
_PROC = psutil.Process(os.getpid())

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-5s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

MODEL_NAME          = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
CROSS_ENCODER_BATCH = 32
W_CE         = 0.50
W_SIGNAL     = 0.35
W_STRUCTURAL = 0.15

_CONSULTING_FIRMS: set[str] = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "mindtree", "tech mahindra", "hexaware", "mphasis",
    "ltimindtree", "coforge",
}

_NON_ML_TITLES: set[str] = {
    "marketing manager", "sales executive", "sales manager", "business analyst",
    "accountant", "project manager", "civil engineer", "mechanical engineer",
    "content writer", "graphic designer", "mobile developer", "frontend engineer",
    "java developer", "qa engineer", ".net developer", "customer support",
    "operations manager", "hr manager", "recruiter",
    "data analyst", "analytics engineer", "business intelligence",
    "bi developer", "bi analyst", "bi engineer", "reporting analyst",
}


# ─────────────────────── helpers ────────────────────────────────

def _elapsed() -> str:
    return f"{time.perf_counter() - _T0:.1f}s"


def _ram() -> str:
    mb = _PROC.memory_info().rss / 1024 ** 2
    return f"{mb:.0f} MB"


def _log(msg: str) -> None:
    log.info(f"{msg}  [{_elapsed()} | {_ram()}]")


def _load_candidates(path: str, test_n: int | None) -> pl.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Not found: {p.resolve()}")
    df = pl.read_ndjson(str(p))
    if test_n:
        df = df.head(test_n)
        _log(f"  TEST MODE: using first {test_n:,} candidates")
    return df


def _extract_nested(df: pl.DataFrame):
    return (
        df["profile"].to_list(),
        df["career_history"].to_list(),
        df["education"].to_list(),
        df["redrob_signals"].to_list(),
        df["skills"].to_list(),
    )


def _hard_filter_mask(profiles: list[dict], signals: list[dict], careers: list) -> np.ndarray:
    """Stage 1: eliminate clearly ineligible candidates."""
    n = len(profiles)
    keep = np.ones(n, dtype=bool)
    for i, (p, s, career) in enumerate(zip(profiles, signals, careers)):
        yoe      = float((p or {}).get("years_of_experience") or 0)
        country  = (p or {}).get("country", "") or ""
        relocate = bool((s or {}).get("willing_to_relocate"))
        title    = ((p or {}).get("current_title", "") or "").lower()

        if yoe < 1 or yoe > 35:
            keep[i] = False
            continue
        if country != "India" and not relocate:
            keep[i] = False
            continue
        if any(t in title for t in _NON_ML_TITLES):
            keep[i] = False
            continue

        # Generic eng titles (backend, fullstack, swe) — keep only if
        # career history shows ML/search/ranking work somewhere
        _GENERIC_ENG = {"backend", "full stack", "fullstack", "software engineer"}
        if any(t in title for t in _GENERIC_ENG):
            career_text = " ".join(
                ((h.get("title") or "") + " " + (h.get("description") or "")).lower()
                for h in (career or [])
            )
            _ML_SIGNALS = {"ml", "machine learning", "recommend", "ranking",
                           "search", "nlp", "retrieval", "embedding", "model"}
            if not any(sig in career_text for sig in _ML_SIGNALS):
                keep[i] = False
                continue

        if career:
            firms = [h for h in career if (h.get("company") or "").strip()]
            if firms and all((h.get("company") or "").lower().strip() in _CONSULTING_FIRMS for h in firms):
                keep[i] = False
                continue
    return keep


def _signal_prefilter_mask(signals: list[dict]) -> np.ndarray:
    """Stage 3: drop candidates who are clearly unavailable (ALL three signals must agree)."""
    from datetime import date
    today = date.today()
    n = len(signals)
    keep = np.ones(n, dtype=bool)
    for i, s in enumerate(signals):
        open_to_work = bool(s.get("open_to_work_flag"))
        rrr = float(s.get("recruiter_response_rate") or 0)
        last = s.get("last_active_date")
        days = 999
        if last:
            try:
                days = max(0, (today - date.fromisoformat(str(last)[:10])).days)
            except (ValueError, TypeError):
                pass
        if not open_to_work and rrr < 0.05 and days > 180:
            keep[i] = False
    return keep


def _build_reasoning(profile, signals, career, ce, sig, struct) -> str:
    yoe     = (profile or {}).get("years_of_experience", 0)
    title   = (profile or {}).get("current_title", "")
    company = (profile or {}).get("current_company", "")
    loc     = (profile or {}).get("location", "")
    notice  = (signals or {}).get("notice_period_days", "?")
    prev    = next(
        (f"{h['title']} @ {h['company']}" for h in (career or []) if not h.get("is_current")),
        ""
    )
    tier = "strong" if sig > 0.65 else "moderate" if sig > 0.40 else "weak"
    parts = [
        f"{yoe:.0f}y exp",
        f"{title} @ {company}",
        f"prev: {prev}" if prev else "",
        f"{loc}",
        f"notice {notice}d",
        f"{tier} signals",
        f"ce={ce:.3f}",
    ]
    return " | ".join(p for p in parts if p)


# ─────────────────────── main pipeline ──────────────────────────


def load_model() -> CrossEncoder:
    """Load cross-encoder fully offline. Works whether the model was cached via
    `setup.py` (default HF cache) or saved locally to .model_cache/."""
    _model_dir = Path(__file__).parent / ".model_cache"

    # Always force offline — never let huggingface_hub phone home for etag/update checks
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"]       = "1"
    os.environ["HF_DATASETS_OFFLINE"]  = "1"

    if _model_dir.exists():
        _log(f"Loading model from local cache: {_model_dir}")
        return CrossEncoder(str(_model_dir))
    else:
        _log(f"Loading model from HF cache: {MODEL_NAME} (offline mode)")
        return CrossEncoder(MODEL_NAME)

def run(candidates_path: str, jd_path: str, output_path: str, test_n: int | None, model=None) -> None:

    # ── JD ──────────────────────────────────────────────────────
    _log("Parsing JD ...")
    jd = parse_jd(jd_path)
    _log(f"  embed_text {len(jd.embed_text)} chars | {len(jd.query_terms)} index tokens")

    # ── Stage 1: Load + hard filter ─────────────────────────────
    _log("Stage 1 — Loading candidates ...")
    df = _load_candidates(candidates_path, test_n)
    total = len(df)
    _log(f"  Loaded {total:,} candidates")

    profiles, careers, education, signals, skills = _extract_nested(df)

    honeypot_mask = detect_honeypots(
        [float((p or {}).get("years_of_experience") or 0) for p in profiles],
        education,
        skills_list=skills,
        career_histories=careers,
    )
    _log(f"  Honeypots detected: {int(honeypot_mask.sum())}")

    hard_mask = _hard_filter_mask(profiles, signals, careers) & ~honeypot_mask
    s1_idx = np.where(hard_mask)[0]
    _log(f"  After hard filter: {len(s1_idx):,} / {total:,}")

    # ── Stage 2: Inverted index ──────────────────────────────────
    _log("Stage 2 — Building inverted index on career descriptions ...")
    p_s1 = [profiles[i] for i in s1_idx]
    c_s1 = [careers[i]  for i in s1_idx]
    s_s1 = [signals[i]  for i in s1_idx]

    wt_s1 = build_work_texts(p_s1, c_s1)
    idx   = build_index(wt_s1)

    threshold = 1
    local_matched = query_index(idx, jd.query_terms, min_term_matches=threshold)
    if len(local_matched) > 3000:
        threshold = 2
        _log(f"  {len(local_matched):,} at threshold=1, raising to 2 ...")
        local_matched = query_index(idx, jd.query_terms, min_term_matches=threshold)

    s2_local = np.array(local_matched, dtype=int)
    s2_idx   = s1_idx[s2_local]
    p_s2     = [p_s1[i] for i in s2_local]
    c_s2     = [c_s1[i] for i in s2_local]
    s_s2     = [s_s1[i] for i in s2_local]
    wt_s2    = [wt_s1[i] for i in s2_local]
    _log(f"  After inverted index: {len(s2_idx):,} (threshold={threshold})")

    # ── Stage 3: Signal pre-filter ───────────────────────────────
    _log("Stage 3 — Signal pre-filter ...")
    sig_mask  = _signal_prefilter_mask(s_s2)
    s3_local  = np.where(sig_mask)[0]
    s3_idx    = s2_idx[s3_local]
    p_s3      = [p_s2[i] for i in s3_local]
    c_s3      = [c_s2[i] for i in s3_local]
    s_s3      = [s_s2[i] for i in s3_local]
    wt_s3     = [wt_s2[i] for i in s3_local]
    _log(f"  After signal pre-filter: {len(s3_idx):,}")

    if len(s3_idx) < 100:
        log.warning(f"Only {len(s3_idx)} candidates after filtering — relaxing signal pre-filter ...")
        s3_local = np.arange(len(s2_idx))
        s3_idx   = s2_idx
        p_s3, c_s3, s_s3, wt_s3 = p_s2, c_s2, s_s2, wt_s2

    # ── Stage 4: Cross-encoder ───────────────────────────────────
    _log(f"Stage 4 — Scoring {len(s3_idx):,} pairs with cross-encoder ...")
    if model is None:
        model = load_model()

    pairs = [(jd.embed_text, wt[:1500]) for wt in wt_s3]
    ce_raw = model.predict(pairs, batch_size=CROSS_ENCODER_BATCH, show_progress_bar=True)
    ce_array = np.array(ce_raw, dtype=float)
    p5, p95 = np.percentile(ce_array, 5), np.percentile(ce_array, 95)
    ce_scores = np.clip((ce_array - p5) / (p95 - p5 + 1e-9), 0.0, 1.0)
    _log(f"  Cross-encoder done. Score range [{ce_scores.min():.3f}, {ce_scores.max():.3f}]")

    # ── Stage 5: Signal + structural + final score ───────────────
    _log("Stage 5 — Computing signal and structural scores ...")
    sig_scores    = compute_signal_composite(s_s3)
    struct_scores = compute_structural_score(p_s3, s_s3, c_s3, jd)

    final = W_CE * ce_scores + W_SIGNAL * sig_scores + W_STRUCTURAL * struct_scores

    # Build sortable list: (local_idx, score, candidate_id)
    cids = [str(df["candidate_id"][int(gi)]) for gi in s3_idx]
    ranked = sorted(
        zip(range(len(final)), final.tolist(), cids),
        key=lambda x: (-x[1], x[2]),   # score DESC, candidate_id ASC for ties
    )
    top100 = ranked[:100]
    _log(f"  Top score: {top100[0][1]:.4f} | #100 score: {top100[-1][1]:.4f}")

    # ── Stage 6: Write CSV ───────────────────────────────────────
    _log("Stage 6 — Writing CSV ...")
    rows = []
    for rank, (local_idx, score, cid) in enumerate(top100, start=1):
        reasoning = _build_reasoning(
            p_s3[local_idx], s_s3[local_idx], c_s3[local_idx],
            float(ce_scores[local_idx]),
            float(sig_scores[local_idx]),
            float(struct_scores[local_idx]),
        )
        # Sanitize reasoning: no commas or newlines that break CSV
        reasoning = reasoning.replace("\n", " ").replace("\r", "")
        rows.append({
            "candidate_id": cid,
            "rank":         rank,
            "score":        round(score, 6),
            "reasoning":    reasoning,
        })

    out_df = pl.DataFrame(rows, schema={
        "candidate_id": pl.Utf8,
        "rank":         pl.Int32,
        "score":        pl.Float64,
        "reasoning":    pl.Utf8,
    })
    out_path = Path(output_path)
    out_df.write_csv(str(out_path))

    total_time = time.perf_counter() - _T0
    peak_ram   = _PROC.memory_info().rss / 1024 ** 2

    _log(f"Done → {out_path.resolve()}")
    log.info("─" * 60)
    log.info(f"  Candidates processed : {total:,}")
    log.info(f"  After all filters    : {len(s3_idx):,}")
    log.info(f"  Total wall time      : {total_time:.1f}s")
    log.info(f"  Peak RAM (process)   : {peak_ram:.0f} MB")
    log.info("─" * 60)
    log.info("  Top 5:")
    for r in rows[:5]:
        log.info(f"    #{r['rank']}  {r['candidate_id']}  score={r['score']:.4f}  {r['reasoning'][:80]}")


# ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Rank candidates against a JD")
    parser.add_argument("--candidates", required=True,
                        help="Path to candidates.jsonl (uncompressed)")
    parser.add_argument("--jd",  required=True,
                        help="Path to job_description.md")
    parser.add_argument("--out", default="team_xxx.csv",
                        help="Output CSV filename (default: team_xxx.csv)")
    parser.add_argument("--test-n", type=int, default=None,
                        help="TEST MODE: only process first N candidates (e.g. 100 or 1000)")
    args = parser.parse_args()

    if args.test_n:
        log.info(f"⚠  TEST MODE: --test-n {args.test_n}")

    run(
        candidates_path=args.candidates,
        jd_path=args.jd,
        output_path=args.out,
        test_n=args.test_n,
    )


if __name__ == "__main__":
    main()
