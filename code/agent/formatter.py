"""CSV output formatting helpers."""

from __future__ import annotations

from typing import Any


OUTPUT_FIELDNAMES = [
    "issue",
    "subject",
    "company",
    "response",
    "product_area",
    "status",
    "request_type",
    "justification",
]

DEFAULTS = {
    "issue": "No issue provided",
    "subject": "No subject provided",
    "company": "Unknown",
    "response": "Escalate to a human",
    "product_area": "unknown",
    "status": "Escalated",
    "request_type": "invalid",
    "justification": "No justification provided.",
}

MAX_LENGTHS = {
    "response": 500,
    "justification": 300,
    "product_area": 100,
}


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(value != value)
    except TypeError:
        return False


def _clean_value(value: Any, default: str, max_length: int | None = None) -> str:
    if _is_missing(value):
        cleaned = default
    else:
        cleaned = " ".join(str(value).split())
        if not cleaned:
            cleaned = default

    if max_length is not None and len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip()
    return cleaned


def format_row(
    issue: Any,
    subject: Any,
    company: Any,
    response: Any,
    product_area: Any,
    status: Any,
    request_type: Any,
    justification: Any,
) -> dict[str, str]:
    """Return a clean output row with the evaluator's exact field names."""

    return {
        field: _clean_value(
            value,
            DEFAULTS[field],
            MAX_LENGTHS.get(field),
        )
        for field, value in {
            "issue": issue,
            "subject": subject,
            "company": company,
            "response": response,
            "product_area": product_area,
            "status": status,
            "request_type": request_type,
            "justification": justification,
        }.items()
    }
