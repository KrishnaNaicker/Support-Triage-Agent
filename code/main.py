"""Run the support ticket triage pipeline."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from agent.formatter import OUTPUT_FIELDNAMES, format_row
from agent.responder import generate_response
from agent.retriever import retrieve
from agent.router import classify_ticket, safety_check


REQUIRED_INPUT_COLUMNS = ["Issue", "Subject", "Company"]
VALID_DOMAINS = {"hackerrank", "claude", "visa"}
ESCALATE_RESPONSE = "Escalate to a human"


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _input_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _escalated_row(
    issue: Any,
    subject: Any,
    company: Any,
    product_area: Any,
    request_type: Any,
    justification: Any,
) -> dict[str, str]:
    return format_row(
        issue=issue,
        subject=subject,
        company=company,
        response=ESCALATE_RESPONSE,
        product_area=product_area,
        status="Escalated",
        request_type=request_type,
        justification=justification,
    )


def _read_tickets(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)
    df.columns = [str(column).strip() for column in df.columns]

    missing = [column for column in REQUIRED_INPUT_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "Input CSV is missing required columns: " + ", ".join(missing)
        )
    return df


def process_tickets(df: pd.DataFrame) -> tuple[list[dict[str, str]], dict[str, int]]:
    output_rows: list[dict[str, str]] = []
    stats = {
        "total": len(df),
        "replied": 0,
        "escalated": 0,
        "errors": 0,
    }

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Triaging tickets"):
        issue = _input_text(row.get("Issue"))
        subject = _input_text(row.get("Subject"))
        company = _input_text(row.get("Company"))
        product_area = "unknown"
        request_type = "invalid"

        try:
            safety_result = safety_check(issue)
            if safety_result.get("escalate") is True:
                output_rows.append(
                    _escalated_row(
                        issue,
                        subject,
                        company,
                        "safety escalation",
                        request_type,
                        safety_result.get(
                            "reason",
                            "Safety classifier requested human escalation.",
                        ),
                    )
                )
                stats["escalated"] += 1
                continue

            try:
                classification = classify_ticket(issue)
            except Exception as exc:
                output_rows.append(
                    _escalated_row(
                        issue,
                        subject,
                        company,
                        product_area,
                        request_type,
                        f"Classification failed: {exc}",
                    )
                )
                stats["escalated"] += 1
                stats["errors"] += 1
                continue

            domain = str(classification.get("domain", "")).lower().strip()
            product_area = classification.get("product_area", "unknown")
            request_type = classification.get("request_type", "invalid")

            if domain not in VALID_DOMAINS:
                output_rows.append(
                    _escalated_row(
                        issue,
                        subject,
                        company,
                        product_area,
                        request_type,
                        f"Classification returned unsupported domain: {domain}",
                    )
                )
                stats["escalated"] += 1
                stats["errors"] += 1
                continue

            chunks = retrieve(issue, domain)
            response_result = generate_response(
                ticket_text=issue,
                chunks=chunks,
                domain=domain,
                product_area=str(product_area),
            )

            if not chunks or response_result.get("escalate") is True:
                output_rows.append(
                    _escalated_row(
                        issue,
                        subject,
                        company,
                        product_area,
                        request_type,
                        response_result.get(
                            "justification",
                            "Response generation requested human escalation.",
                        ),
                    )
                )
                stats["escalated"] += 1
                continue

            output_rows.append(
                format_row(
                    issue=issue,
                    subject=subject,
                    company=company,
                    response=response_result.get("response"),
                    product_area=product_area,
                    status="Replied",
                    request_type=request_type,
                    justification=response_result.get("justification"),
                )
            )
            stats["replied"] += 1
        except Exception as exc:
            output_rows.append(
                _escalated_row(
                    issue,
                    subject,
                    company,
                    "processing error",
                    request_type,
                    f"Processing error: {exc}",
                )
            )
            stats["escalated"] += 1
            stats["errors"] += 1

    return output_rows, stats


def print_summary(stats: dict[str, int]) -> None:
    print()
    print(" Triage Complete")
    print(f" Total    : {stats['total']}")
    print(f" Replied  : {stats['replied']}")
    print(f" Escalated: {stats['escalated']}")
    print(f" Errors   : {stats['errors']}")


def main() -> int:
    root = repo_root()
    load_dotenv(root / ".env")

    input_path = root / "support_tickets" / "support_tickets.csv"
    output_path = root / "support_tickets" / "output.csv"

    try:
        df = _read_tickets(input_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_rows, stats = process_tickets(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output_rows, columns=OUTPUT_FIELDNAMES).to_csv(
        output_path,
        index=False,
    )
    print_summary(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
