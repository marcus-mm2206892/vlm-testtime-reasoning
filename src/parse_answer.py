"""Robust extraction of multiple-choice answers (A/B/C/D) from model outputs."""

from __future__ import annotations

import re

# Ordered patterns: prefer explicit "final answer" lines, then looser matches.
_ANSWER_PATTERNS = [
    re.compile(
        r"final\s+answer\s*:\s*\(?\s*([ABCD])\s*\)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:the\s+)?answer\s+is\s*\(?\s*([ABCD])\s*\)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*([ABCD])\s*[\.\)\:]?\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(
        r"\b([ABCD])\b",
        re.IGNORECASE,
    ),
]


def parse_answer(raw_output: str) -> str:
    """
    Extract A, B, C, or D from model text.

    Returns an uppercase letter if found, otherwise an empty string.
    """
    if not raw_output or not raw_output.strip():
        return ""

    text = raw_output.strip()

    for pattern in _ANSWER_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).upper()

    return ""


def is_correct(parsed_answer: str, gold_answer: str) -> int:
    """Return 1 if parsed answer matches gold, else 0."""
    if not parsed_answer:
        return 0
    return int(parsed_answer.upper() == gold_answer.strip().upper())


_REGION_PATTERN = re.compile(
    r"region\s*:\s*(full|center|top_left|top_right|bottom_left|bottom_right)",
    re.IGNORECASE,
)

_VALID_REGIONS = frozenset(
    {"full", "center", "top_left", "top_right", "bottom_left", "bottom_right"}
)


def parse_region(raw_output: str) -> str:
    """
    Extract a region name from model text (question_guided_zoom region selection).

    Returns a lowercase region string, or empty string if parsing fails.
    """
    if not raw_output or not raw_output.strip():
        return ""

    match = _REGION_PATTERN.search(raw_output.strip())
    if match:
        region = match.group(1).lower()
        if region in _VALID_REGIONS:
            return region

    # Fallback: look for a standalone valid region token.
    for token in _VALID_REGIONS:
        if re.search(rf"\b{re.escape(token)}\b", raw_output, re.IGNORECASE):
            return token

    return ""
