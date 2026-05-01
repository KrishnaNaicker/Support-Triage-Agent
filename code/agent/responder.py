"""Generate customer-facing support responses from retrieved corpus chunks."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from prompts.templates import RESPOND_SYSTEM


RESPONDER_MODEL = "gpt-4o-mini"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _openai_client() -> OpenAI:
    load_dotenv(_repo_root() / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set in the environment.")
    return OpenAI(api_key=api_key)


def _format_context(chunks: list[dict[str, Any]]) -> str:
    formatted_chunks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        source_file = chunk.get("source_file", "unknown")
        text = str(chunk.get("text", "")).strip()
        formatted_chunks.append(f"{index}. Source: {source_file}\n{text}")
    return "\n\n".join(formatted_chunks)


def _fallback_escalation() -> dict[str, Any]:
    return {
        "response": (
            "I could not find enough relevant documentation to answer this "
            "confidently, so I am escalating this to a human support specialist."
        ),
        "justification": "No corpus documents were found for this ticket.",
        "escalate": True,
    }


def generate_response(
    ticket_text: str,
    chunks: list[dict[str, Any]],
    domain: str,
    product_area: str,
) -> dict[str, Any]:
    """Generate a support response using only retrieved corpus chunks."""

    if not chunks:
        return _fallback_escalation()

    context = _format_context(chunks)
    user_prompt = f"""
Ticket:
{ticket_text}

Domain:
{domain}

Product area:
{product_area}

Corpus chunks:
{context}
""".strip()

    client = _openai_client()
    response = client.chat.completions.create(
        model=RESPONDER_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": RESPOND_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw_text = response.choices[0].message.content or ""
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return {
            "response": raw_text,
            "justification": "Model response could not be parsed as JSON.",
            "escalate": True,
        }

    if not isinstance(parsed, dict):
        return {
            "response": raw_text,
            "justification": "Model response JSON was not an object.",
            "escalate": True,
        }

    return parsed
