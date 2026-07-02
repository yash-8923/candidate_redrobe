"""
jd_parser.py — Parse job_description.md into a structured JDProfile.

Extracts:
  - embed_text: focused requirements text for cross-encoder
  - query_terms: synonym-expanded token set for inverted index
  - structural targets: exp range, locations, notice period
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class JDProfile:
    embed_text: str                          # for cross-encoder query
    query_terms: set[str]                    # for inverted index (all synonyms flattened)
    exp_min: int = 3
    exp_max: int = 13
    ideal_exp: float = 7.0
    ideal_ml_exp: float = 4.5
    location_scores: dict[str, float] = field(default_factory=dict)
    max_notice_days: int = 60


# Synonym groups — JD-specific for this Senior AI Engineer / retrieval role.
# Goal: WIDE NET (recall), not precision. Cross-encoder handles precision.
JD_SYNONYM_GROUPS: dict[str, list[str]] = {
    "retrieval": [
        "retrieval", "retrieve", "search", "searching",
        "recommendation", "recommendations", "recommend",
        "ranking", "rank", "ranked", "ranker", "reranking", "rerank",
        "discovery", "discover", "matching", "relevance",
        "information retrieval", "ir", "query",
    ],
    "embedding": [
        "embedding", "embeddings", "embed", "embedded",
        "vector", "vectors", "vectorize", "dense",
        "semantic", "neural", "encode", "encoding",
        "sentence", "bert", "transformer", "transformers",
        "bge", "e5", "openai",
    ],
    "vectordb": [
        "faiss", "pinecone", "qdrant", "weaviate", "milvus",
        "elasticsearch", "opensearch", "ann", "hnsw",
        "approximate nearest", "vector database", "vector store",
        "knn", "nearest neighbor",
    ],
    "ranking_models": [
        "xgboost", "lightgbm", "ltr", "learning to rank",
        "learning-to-rank", "pointwise", "pairwise", "listwise",
        "gbdt", "gradient boosting", "feature engineering",
    ],
    "evaluation": [
        "ndcg", "mrr", "map", "precision", "recall",
        "offline", "online", "correlation", "a/b", "ab test",
        "experiment", "metrics", "benchmark", "evaluation",
        "evaluate", "relevance judgment", "click-through", "ctr",
    ],
    "production_ml": [
        "production", "deployed", "deployment", "ship", "shipped",
        "serving", "inference", "inference serving", "real users",
        "scale", "scalable", "mlops", "pipeline", "feature store",
        "mlflow", "kubeflow", "airflow",
    ],
    "nlp_ir": [
        "nlp", "natural language", "language model", "llm",
        "large language", "fine-tun", "rag", "retrieval augmented",
        "hybrid search", "sparse", "bm25", "tf-idf", "tfidf",
    ],
}

# Location scores for this JD (Pune/Noida preferred)
LOCATION_SCORES: dict[str, float] = {
    "pune": 1.0,
    "noida": 1.0,
    "gurgaon": 0.85,
    "gurugram": 0.85,
    "delhi": 0.85,
    "new delhi": 0.85,
    "mumbai": 0.75,
    "hyderabad": 0.75,
    "bangalore": 0.75,
    "bengaluru": 0.75,
    "chennai": 0.75,
    "kolkata": 0.65,
    "ahmedabad": 0.65,
    "jaipur": 0.60,
}


_SHORT_DOMAIN_TERMS = {"ml", "ai", "ir", "cv", "bi", "ds", "nn"}


def _expand_synonyms() -> set[str]:
    """Flatten all synonym groups into one token set for inverted index queries."""
    tokens: set[str] = set()
    for terms in JD_SYNONYM_GROUPS.values():
        for t in terms:
            # tokenize multi-word terms too
            for word in re.findall(r'[a-z][a-z0-9]*', t.lower()):
                if len(word) > 2 or word in _SHORT_DOMAIN_TERMS:
                    tokens.add(word)
    return tokens


def _extract_focused_text(raw: str) -> str:
    """
    Extract only the technically relevant sections of the JD.
    Skips company intro, culture paragraphs, location info.
    Falls back to full text if sections not found.
    """
    section_patterns = [
        r"(?:what you.{0,20}doing|responsibilities|role overview)(.*?)(?=\n#{1,3}|\Z)",
        r"(?:things you.{0,20}need|requirements|must.have|qualifications)(.*?)(?=\n#{1,3}|\Z)",
        r"(?:nice to have|bonus|preferred)(.*?)(?=\n#{1,3}|\Z)",
    ]
    sections = []
    for pat in section_patterns:
        m = re.search(pat, raw, re.IGNORECASE | re.DOTALL)
        if m:
            sections.append(m.group(1).strip())

    focused = "\n".join(sections) if sections else raw
    # Cap at 1200 chars to keep cross-encoder input clean
    return focused[:1200].strip()


def _read_jd_file(jd_path: str) -> str:
    """Read JD from .md, .txt, or .docx — auto-detected by extension."""
    p = Path(jd_path)
    if not p.exists():
        raise FileNotFoundError(f"JD file not found: {p.resolve()}")
    if p.suffix.lower() == ".docx":
        from docx import Document
        doc = Document(str(p))
        return "\n".join(para.text for para in doc.paragraphs)
    return p.read_text(encoding="utf-8")


def parse_jd(jd_path: str) -> JDProfile:
    raw = _read_jd_file(jd_path)
    embed_text = _extract_focused_text(raw)
    query_terms = _expand_synonyms()

    return JDProfile(
        embed_text=embed_text,
        query_terms=query_terms,
        exp_min=3,
        exp_max=13,
        ideal_exp=7.0,
        ideal_ml_exp=4.5,
        location_scores=LOCATION_SCORES,
        max_notice_days=60,
    )
