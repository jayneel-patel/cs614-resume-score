from __future__ import annotations

import io
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

from pdfminer.high_level import extract_text
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim


@dataclass(frozen=True)
class AnalysisResult:
    matchScore: float
    missingSkills: list[str]
    topJobKeywords: list[str]


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Lightweight English stopword set (kept small on purpose)
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "our",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "we",
    "were",
    "will",
    "with",
    "you",
    "your",
}


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    # Cached to avoid reloading each request
    return SentenceTransformer(DEFAULT_EMBEDDING_MODEL)


def pdf_to_text(pdf_bytes: bytes) -> str:
    # pdfminer expects a file-like object
    with io.BytesIO(pdf_bytes) as f:
        text = extract_text(f) or ""
    return normalize_text(text)


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\+\#\.\-]{1,}", text)
    return tokens


def top_keywords(text: str, *, limit: int = 20) -> list[str]:
    tokens = tokenize(text)
    freq: dict[str, int] = {}
    for t in tokens:
        if t in STOPWORDS:
            continue
        if len(t) <= 2:
            continue
        freq[t] = freq.get(t, 0) + 1

    # Sort by frequency then alphabetically for stability
    ranked = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
    return [k for k, _ in ranked[:limit]]


def missing_keywords(job_keywords: Iterable[str], resume_text: str, *, limit: int = 15) -> list[str]:
    resume_tokens = set(tokenize(resume_text))
    missing = [kw for kw in job_keywords if kw.lower() not in resume_tokens]
    return missing[:limit]


def similarity_score(resume_text: str, job_description: str) -> float:
    model = get_embedding_model()
    emb = model.encode([resume_text, job_description], normalize_embeddings=True)
    sim = float(cos_sim(emb[0], emb[1]).item())  # [-1, 1] typically [0, 1] here

    # Convert cosine similarity to a human-friendly 0-100 score.
    # For MiniLM embeddings, cosine usually falls in [0.2, 0.9] for related texts.
    score = (sim + 1.0) / 2.0 * 100.0
    return max(0.0, min(100.0, score))


async def analyze_resume_vs_job(*, resume_file, job_description: str) -> dict:
    pdf_bytes = await resume_file.read()
    resume_text = pdf_to_text(pdf_bytes)
    job_text = normalize_text(job_description)

    score = similarity_score(resume_text, job_text)
    job_kw = top_keywords(job_text, limit=25)
    missing = missing_keywords(job_kw, resume_text, limit=15)

    return AnalysisResult(
        matchScore=round(score, 1),
        missingSkills=missing,
        topJobKeywords=job_kw[:15],
    ).__dict__

