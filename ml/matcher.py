from __future__ import annotations

from dataclasses import dataclass

from ml.keywords import extract_company_terms, missing_keywords, top_keywords
from ml.scoring import similarity_score
from ml.text_utils import normalize_text, pdf_to_text


@dataclass(frozen=True)
class AnalysisResult:
    matchScore: float
    missingSkills: list[str]
    topJobKeywords: list[str]


async def analyze_resume_vs_job(*, resume_file, job_description: str) -> dict:
    pdf_bytes = await resume_file.read()
    resume_text = pdf_to_text(pdf_bytes)
    job_text = normalize_text(job_description)
    company_terms = extract_company_terms(job_description)

    score = similarity_score(resume_text, job_text)
    # Pull a wider candidate set, then filter missing terms down.
    job_kw = top_keywords(job_description, limit=40)
    missing = missing_keywords(job_kw, resume_text, company_terms=company_terms, limit=20)

    return AnalysisResult(
        matchScore=round(score, 1),
        missingSkills=missing,
        topJobKeywords=job_kw[:15],
    ).__dict__

