from __future__ import annotations

import io
import re

from pdfminer.high_level import extract_text


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\+\#]*(?:[\/\.\-][a-zA-Z0-9\+\#]+)*", text)
    return tokens


def pdf_to_text(pdf_bytes: bytes) -> str:
    # pdfminer expects a file-like object
    with io.BytesIO(pdf_bytes) as f:
        text = extract_text(f) or ""
    return normalize_text(text)
