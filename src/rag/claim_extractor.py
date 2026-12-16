"""Simple deterministic sentence-based claim extraction."""

import re


def extract_claims(answer: str) -> list[str]:
    """Split an answer into non-empty sentence-like factual statements."""
    if not isinstance(answer, str) or not answer.strip():
        return []
    return [
        statement.strip()
        for statement in re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
        if statement.strip()
    ]
