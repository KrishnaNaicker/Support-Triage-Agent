"""Safety and classification routing for support tickets."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from prompts.templates import CLASSIFY_SYSTEM, SAFETY_SYSTEM


ROUTER_MODEL = "gpt-4o-mini"


class RouterJSONError(ValueError):
    """Raised when the router model returns invalid JSON."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _openai_client() -> OpenAI:
    load_dotenv(_repo_root() / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set in the environment.")
    return OpenAI(api_key=api_key)


def _parse_json_response(content: str) -> dict[str, Any]:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RouterJSONError(
            f"Router model returned invalid JSON: {content!r}"
        ) from exc

    if not isinstance(parsed, dict):
        raise RouterJSONError(
            f"Router model returned JSON that is not an object: {content!r}"
        )
    return parsed


def _call_router(system_prompt: str, ticket_text: str) -> dict[str, Any]:
    client = _openai_client()
    response = client.chat.completions.create(
        model=ROUTER_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": ticket_text},
        ],
    )

    content = response.choices[0].message.content
    if content is None:
        raise RouterJSONError("Router model returned an empty response.")
    return _parse_json_response(content)


def safety_check(ticket_text: str) -> dict[str, Any]:
    """Return escalation JSON for a ticket before any answer attempt."""

    return _call_router(SAFETY_SYSTEM, ticket_text)


def classify_ticket(ticket_text: str) -> dict[str, Any]:
    """Return domain, product_area, and request_type JSON for a ticket."""

    return _call_router(CLASSIFY_SYSTEM, ticket_text)
