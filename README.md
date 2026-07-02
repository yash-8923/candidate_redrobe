<div align="center">

# Redrob Candidate Ranker

> **Finding the best candidate isn’t about scoring everyone. It’s about knowing who deserves to be scored.**

A CPU-only candidate ranking pipeline that processes **100,000 profiles** in **under 2 minutes** by combining high-recall retrieval, neural reranking, behavioral signals, and structural reasoning.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python\&logoColor=white)
![uv](https://img.shields.io/badge/uv-fast%20Python%20tooling-6E56CF?logo=python\&logoColor=white)
![CPU Only](https://img.shields.io/badge/Compute-CPU%20Only-success)
![Offline](https://img.shields.io/badge/Ranking-Offline-informational)
![No Network](https://img.shields.io/badge/Network-Disabled-critical)
![Hackathon](https://img.shields.io/badge/Build-Hackathon%20Submission-orange)

[Demo](#live-demo) • [Why this exists](#why-this-project-exists) • [Architecture](#how-100000-candidates-become-100) • [Quick Start](#quick-start)

</div>

---

## Live Demo
<div align="center">

<img src="demo.gif" alt="Project Demo" width="800">

</div>


A short visual showing the ranker running, the shortlisted candidates appearing, and the final CSV export makes the project feel instantly real.

---

---

## Problem Statement

Given **100,000 candidate profiles** with structured attributes, career history, skills, education, and **23 behavioral signals** from the Redrob platform, rank the **top 100 candidates** for a **Senior AI Engineer (Founding Team)** role at **Redrob AI (Series A, Pune/Noida)**.

---

## The Core Challenge

The JD explicitly warns against the obvious approach:

> "The right answer is NOT to find candidates whose skills section contains the most AI keywords. That's a trap we've built into the dataset. A candidate who has all the AI keywords listed as skills but whose title is 'Marketing Manager' is not a fit."

Our system must reason about:

* **Career trajectory** — what did they actually build vs what they claim?
* **Production evidence** — did they ship to real users, or just experiment?
* **Behavioral availability** — will they actually respond to outreach?
* **Honeypots** — ~80 impossible profiles designed to fool keyword matchers

## Why this project exists

Running a neural model over 100,000 candidates is easy.

Running it **efficiently** is the hard part.

Most candidate ranking systems fail in one of two ways:

* they rely too much on keyword matching and get fooled by skill stuffing
* they spend expensive neural inference on every profile, even the obvious mismatches

This project takes a different approach.

Instead of asking:

> **“Who is the best candidate?”**

it first asks:

> **“Which candidates are even worth spending neural inference on?”**

That single decision changes everything.

A lightweight retrieval stage narrows the search space first, then a neural reranker evaluates only the candidates that still look relevant. The result is a system that stays fast, offline, CPU-friendly, and resistant to fake-looking profiles.

---

## How 100,000 candidates become 100

```text
                          Job Description
                                 │
                                 ▼
                    Focused JD Extraction
                                 │
                                 ▼
                  Synonym Expansion + Targets
                                 │
                                 ▼
                 Candidate Dataset (100,000)
                                 │
                                 ▼
              Honeypot Detection + Hard Filters
                                 │
                                 ▼
                    High Recall Inverted Index
                                 │
                     (~7,137 candidates)
                                 │
                                 ▼
                Cross Encoder Neural Reranker
                                 │
                                 ▼
             Behavioral + Structural Scoring
                                 │
                                 ▼
                     Final Weighted Ranking
                                 │
                                 ▼
                    Top 100 Candidate CSV
```

The important idea here is simple: **do the cheap work first, and the expensive work only where it matters**.

The pipeline is built around that principle:

* `jd_parser.py` turns the job description into structured targets
* `honeypot.py` removes clearly inconsistent profiles
* `indexer.py` builds a retrieval index over career text, not skill stuffing
* `rank.py` applies a signal pre-filter and reranks candidates offline
* `scorer.py` combines neural relevance with behavioral and structural fit

The goal is not just speed. The goal is **credible ranking**.

---

## Benchmarks

The system was built to satisfy the competition constraints without depending on a GPU or external services.

| Metric                        |       Result |
| ----------------------------- | -----------: |
| Candidates processed          |  **100,000** |
| Candidates reaching reranking |    **7,137** |
| Wall time                     |    **80.8s** |
| Peak RAM                      | **5,929 MB** |
| Hardware                      | **CPU only** |
| Network during ranking        | **Disabled** |

What matters here is not just that it works, but that it works **within budget**.

A neural model is expensive when used blindly. This pipeline avoids that trap by narrowing the candidate pool before reranking, which is why the expensive stage only sees a small fraction of the full dataset.

---

## Scoring strategy

The final ranking is not driven by one signal. It is a blend of three different views of fit:

* **Cross-encoder relevance** — how strongly the candidate text matches the job description
* **Behavioral signal quality** — whether the candidate is reachable, active, and responsive
* **Structural fit** — whether the career history actually matches the role

```text id="z5k2lc"
final = 0.50 × cross_encoder
      + 0.35 × signal_composite
      + 0.15 × structural_score
```

This balance is intentional.

A candidate who looks semantically strong but has poor engagement signals should not rank too high.
A candidate who is active and reachable but clearly outside the role should also stay lower.
The final score is designed to reward profiles that are both **relevant** and **realistically hireable**.

### Signal composite

This part captures practical hiring readiness:

* open-to-work status
* recent activity
* verification quality
* response rate
* interview completion
* response speed
* recruiter interest
* profile completeness
* GitHub and skill-assessment signals

### Structural score

This part captures whether the profile fits the shape of the role:

* years of experience
* estimated ML years
* location fit
* notice period
* company type and career background

The result is a ranking system that values both **semantic fit** and **real-world hiring fit**.

---

## Why this approach works

### It avoids brute force

The pipeline does not try to score every candidate deeply. It first removes obvious mismatches, then spends neural compute only where the candidate is still plausible.

### It resists keyword stuffing

The job description is treated as a trap in the right places. That means a candidate cannot rank highly just by listing fashionable terms in the skills section.

### It detects fake profiles

Honeypots are filtered using consistency checks, not just word matching. That makes the system harder to game.

### It stays practical

The full ranking run is offline, deterministic, and CPU-friendly. That makes it reproducible and suitable for a hackathon environment.

---

## Quick Start

This project uses `uv`.

```bash id="1q7n7g"
uv sync
uv run python rank.py --candidates candidates.jsonl --out output.csv
uv run python validate_submission.py output.csv
```

If you are testing on sample data, the same workflow works with the sample file:

```bash id="4v9m8d"
uv run python rank.py --candidates sample_candidates.json --out sample_output.csv
```

---

## Repository structure

```text id="q1v6ei"
redrob-candidate-ranker/
├── rank.py
├── jd_parser.py
├── indexer.py
├── honeypot.py
├── scorer.py
├── validate_submission.py
├── job_description.md
├── candidates.jsonl
├── sample_candidates.json
├── output.csv
└── assets/
    ├── demo.gif
    ├── demo.svg
    └── terminal-screenshot.png
```

### File roles

* `rank.py` — orchestrates the full ranking flow
* `jd_parser.py` — converts the JD into structured targets
* `indexer.py` — builds the retrieval index
* `honeypot.py` — flags impossible or inconsistent profiles
* `scorer.py` — computes final ranking signals
* `validate_submission.py` — checks the output format

---

## Validation

The repository includes a validator to make sure the output matches the required submission format.

```bash id="r8p4m2"
uv run python validate_submission.py output.csv
```

The validator checks things like:

* header correctness
* row count
* unique ranks
* monotonic score order
* tie-break order

This matters because a correct ranking is only useful if the submission format is also correct.

---

## Terminal output

<div align="center">

`terminal-screenshot.png`

</div>

A terminal screenshot helps prove that the pipeline actually runs end to end.
It also gives the reader a quick visual of the workflow, timing, and output shape.

---

## Compute environment

| Property               |           Value |
| ---------------------- | --------------: |
| Language               |          Python |
| Package manager        |            `uv` |
| Hardware               |        CPU only |
| GPU                    |            None |
| RAM                    |      Under 8 GB |
| Network during ranking |        Disabled |
| Runtime target         | Under 2 minutes |

The project is designed to stay inside a practical execution budget.
That constraint shaped the whole architecture: retrieval first, reranking second, scoring last.

---

## Output format

The final CSV contains the top 100 candidates sorted by score.

Each output row includes:

* candidate ID
* rank
* final score
* reasoning text

The reasoning string is intentionally human-readable. It summarizes the strongest signals behind each rank, so the result is not just a number but an understandable hiring recommendation.

---

## What makes this project different

Most ranking systems try to solve everything with one model.

This one separates the problem into layers:

* retrieval to reduce search space
* reranking to measure semantic fit
* signal scoring to reflect real-world responsiveness
* structural scoring to reflect career reality
* honeypot filtering to avoid fake profiles

That separation is what makes the system fast, reliable, and difficult to game.

---

## Author

**Yash Agrawal**

---

<div align="center">

*Built for a real ranking constraint, not a toy benchmark.*

</div>
