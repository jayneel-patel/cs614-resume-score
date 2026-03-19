from __future__ import annotations

import re
from typing import Iterable

from ml.keyword_config import (
    BUSINESS_TERMS,
    JOB_RELEVANT_TERMS,
    SKILL_CONTEXT_CUES,
    SKILL_PHRASES,
    SKILL_TERMS,
    STOPWORDS,
)
from ml.text_utils import normalize_text, tokenize


def _is_noise_keyword(token: str) -> bool:
    if token in STOPWORDS or token in BUSINESS_TERMS:
        return True
    if "@" in token:
        return True
    if re.fullmatch(r"[a-z0-9\-]+\.(?:com|org|net|edu|io|gov|co)", token):
        return True
    if len(token) <= 2 and token not in {"r", "c", "go"}:
        return True
    return False


def _is_skill_keyword(keyword: str) -> bool:
    lowered = keyword.lower().strip()
    if not lowered:
        return False
    if lowered in SKILL_TERMS or lowered in SKILL_PHRASES:
        return True
    if lowered in BUSINESS_TERMS or lowered in STOPWORDS:
        return False
    if lowered in JOB_RELEVANT_TERMS:
        return True
    if any(ch in lowered for ch in "+#/"):
        return True
    if "." in lowered:
        # Dot-terms are usually domains; only keep known tech tokens.
        return lowered in SKILL_TERMS or lowered.endswith(".net")
    if " " in lowered:
        tokens = tokenize(lowered)
        # Multi-word terms count if they contain known skill or role-relevant words.
        return any(token in SKILL_TERMS or token in JOB_RELEVANT_TERMS for token in tokens)
    # Common technology token shape, e.g. kotlin, swift, graphql.
    if bool(re.fullmatch(r"[a-z][a-z0-9\+\#\-]{2,24}", lowered)) and lowered.endswith(
        ("sql", "sdk", "api", "ml", "ai", "js", "java", "python", "kotlin", "swift", "cloud")
    ):
        return True
    return False


def _extract_skill_phrase_counts(text: str) -> dict[str, int]:
    lowered = text.lower()
    counts: dict[str, int] = {}
    for phrase in SKILL_PHRASES:
        pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
        matches = re.findall(pattern, lowered)
        if matches:
            counts[phrase] = len(matches)
    return counts


def _extract_skill_context_boosts(text: str) -> dict[str, int]:
    boosts: dict[str, int] = {}
    segments = re.split(r"[\n\r\.;:•\-]+", text)
    for segment in segments:
        lowered = segment.lower()
        if not any(cue in lowered for cue in SKILL_CONTEXT_CUES):
            continue
        for token in tokenize(segment):
            if _is_noise_keyword(token):
                continue
            # Strongly boost terms that are likely skill/tool names.
            if token in SKILL_TERMS or re.search(r"[\+\#\/\.]", token):
                boosts[token] = boosts.get(token, 0) + 3
    return boosts


def extract_company_terms(text: str) -> set[str]:
    """
    Collect likely company-name tokens/phrases from a JD so they don't show
    up as "missing skills".
    """
    terms: set[str] = set()
    cue_pattern = (
        r"(?i:\b(?:company(?:\s+name)?|at|join|from|with)\b)"
        r"\s*[:\-]?\s+([A-Z][A-Za-z0-9&\.\-]*(?:\s+[A-Z][A-Za-z0-9&\.\-]*){0,2})"
    )
    for match in re.findall(cue_pattern, text):
        phrase = normalize_text(match).lower()
        if len(phrase) < 3:
            continue
        terms.add(phrase)
        for token in tokenize(phrase):
            if len(token) > 2:
                terms.add(token)

    # Also capture standard legal suffixes, e.g. "Foo Bar Inc".
    suffix_pattern = (
        r"\b([A-Z][A-Za-z0-9&\.\-]*(?:\s+[A-Z][A-Za-z0-9&\.\-]*){0,2})\s+"
        r"(?:Inc|LLC|Ltd|Corp|Corporation|Company)\b"
    )
    for match in re.findall(suffix_pattern, text):
        phrase = normalize_text(match).lower()
        if len(phrase) < 3:
            continue
        terms.add(phrase)
        for token in tokenize(phrase):
            if len(token) > 2:
                terms.add(token)
    return terms


def top_keywords(text: str, *, limit: int = 20) -> list[str]:
    tokens = tokenize(text)
    freq: dict[str, int] = {}
    for token in tokens:
        if _is_noise_keyword(token):
            continue
        freq[token] = freq.get(token, 0) + 1

    # Weighted ranking: frequency + explicit skill priority + skill-context boosts.
    weighted: dict[str, int] = dict(freq)
    for token in list(weighted):
        if token in SKILL_TERMS:
            weighted[token] += 3

    for token, boost in _extract_skill_context_boosts(text).items():
        weighted[token] = weighted.get(token, 0) + boost

    phrase_counts = _extract_skill_phrase_counts(text)
    for phrase, count in phrase_counts.items():
        weighted[phrase] = weighted.get(phrase, 0) + (count * 4)

    # If a multi-word skill phrase exists, avoid surfacing each component token.
    phrase_component_tokens = {token for phrase in phrase_counts for token in tokenize(phrase)}
    for token in phrase_component_tokens:
        if token in weighted and token not in SKILL_TERMS:
            weighted.pop(token, None)

    # Prevent organization names from appearing as top job keywords.
    company_terms = extract_company_terms(text)
    for company_term in company_terms:
        weighted.pop(company_term, None)

    # Sort by weighted score, then raw frequency, then alphabetically for stability.
    ranked = sorted(weighted.items(), key=lambda item: (-item[1], -freq.get(item[0], 0), item[0]))
    skill_like: list[tuple[str, int]] = []
    other: list[tuple[str, int]] = []
    for keyword, score in ranked:
        if keyword in SKILL_TERMS or keyword in SKILL_PHRASES or keyword in phrase_counts:
            skill_like.append((keyword, score))
        else:
            other.append((keyword, score))
    ordered = skill_like + other
    return [keyword for keyword, _ in ordered[:limit]]


def _keyword_in_resume(keyword: str, resume_text: str, resume_tokens: set[str]) -> bool:
    lowered = keyword.lower().strip()
    if lowered in resume_tokens:
        return True
    # For multi-word or punctuated skills, look for exact phrase boundaries.
    if " " in lowered or any(ch in lowered for ch in "+#./-"):
        pattern = rf"(?<!\w){re.escape(lowered)}(?!\w)"
        return re.search(pattern, resume_text.lower()) is not None
    return False


def missing_keywords(
    job_keywords: Iterable[str],
    resume_text: str,
    *,
    company_terms: set[str] | None = None,
    limit: int = 15,
) -> list[str]:
    resume_tokens = set(tokenize(resume_text))
    company_terms = company_terms or set()
    missing: list[str] = []
    for keyword in job_keywords:
        lowered = keyword.lower().strip()
        if not _is_skill_keyword(lowered):
            continue
        if lowered in company_terms:
            continue
        if lowered in BUSINESS_TERMS and lowered not in SKILL_TERMS:
            continue
        if _keyword_in_resume(keyword, resume_text, resume_tokens):
            continue
        missing.append(keyword)
    return missing[:limit]
