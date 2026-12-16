"""Simple deterministic sentence-based claim extraction."""

import re

_HEADING = re.compile(
    r"^(?:#{1,6}\s*)?(?:answer|response|explanation|summary|claims?)(?:\s*\d+)?\s*:?[\s#]*$",
    re.IGNORECASE,
)
_FILLER_PREFIX = re.compile(
    r"^(?:sure[,! ]+)?(?:here(?:'s| is) (?:the )?(?:answer|response)\s*:?|"
    r"based on the evidence\s*:)\s*",
    re.IGNORECASE,
)
_BULLET = re.compile(r"^(?:[-*•]\s+|\d+[.)]\s+)")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_BREAK = re.compile(
    r";\s+|,\s+(?:and|but)\s+(?=(?:it|they|he|she|this|that|these|those|the\s+[A-Z])\b)",
    re.IGNORECASE,
)
_NON_FACTUAL_FILLER = re.compile(
    r"^(?:i hope this helps[.!]?|let me know if you need anything else[.!]?|"
    r"feel free to ask(?: me)?(?: anything)?[.!]?|thanks!?|thank you!?|"
    r"you(?:'re| are) welcome[.!]?)$",
    re.IGNORECASE,
)


def extract_claims(answer: str) -> list[str]:
    """Extract non-empty claim-like statements while preserving their wording.

    Headings and common answer-prefaces are discarded. Bullets are unwrapped,
    and semicolons or clear independent clauses may be split. This remains a
    deterministic heuristic, not a guarantee of atomic factual claims.
    """
    if not isinstance(answer, str) or not answer.strip():
        return []
    claims: list[str] = []
    for line in answer.strip().splitlines():
        line = _BULLET.sub("", line.strip())
        if not line or _HEADING.fullmatch(line):
            continue
        line = _FILLER_PREFIX.sub("", line).strip()
        for sentence in _SENTENCE_BREAK.split(line):
            for clause in _CLAUSE_BREAK.split(sentence):
                statement = clause.strip().strip(",; ")
                if (
                    statement
                    and not _HEADING.fullmatch(statement)
                    and not _NON_FACTUAL_FILLER.fullmatch(statement)
                ):
                    claims.append(statement)
    return claims
