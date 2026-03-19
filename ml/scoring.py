from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

from ml.keyword_config import DEFAULT_EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    # Cached to avoid reloading each request.
    return SentenceTransformer(DEFAULT_EMBEDDING_MODEL)


def similarity_score(resume_text: str, job_description: str) -> float:
    model = get_embedding_model()
    emb = model.encode([resume_text, job_description], normalize_embeddings=True)
    sim = float(cos_sim(emb[0], emb[1]).item())  # [-1, 1] typically [0, 1] here

    # Convert cosine similarity to a human-friendly 0-100 score.
    score = (sim + 1.0) / 2.0 * 100.0
    return max(0.0, min(100.0, score))
