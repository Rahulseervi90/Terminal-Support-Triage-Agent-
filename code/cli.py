"""Terminal CLI for running the multi-domain support triage agent."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Sequence

from .config import TriageConfig
from .models import TicketInput
from .triage import SupportTriageAgent

OUTPUT_COLUMNS = [
    "issue",
    "subject",
    "company",
    "response",
    "product_area",
    "status",
    "request_type",
    "justification",
]


def read_tickets_csv(input_path: Path) -> list[TicketInput]:
    """Read tickets from a CSV file tolerating Title Case or snake_case headers."""
    tickets: list[TicketInput] = []
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return tickets
        col_map = {name.strip().lower(): name for name in reader.fieldnames}
        issue_col = col_map.get("issue", "Issue")
        subject_col = col_map.get("subject", "Subject")
        company_col = col_map.get("company", "Company")

        for idx, row in enumerate(reader):
            tickets.append(
                TicketInput(
                    row_index=idx,
                    issue=(row.get(issue_col) or "").strip(),
                    subject=(row.get(subject_col) or "").strip(),
                    company=(row.get(company_col) or "").strip(),
                )
            )
    return tickets


def run_pipeline(
    input_path: Path,
    output_path: Path,
    config: TriageConfig,
    write_debug: bool = True,
) -> tuple[int, dict[str, int]]:
    """Run triage across all tickets in input_path and write output_path CSV."""
    _, counts, _ = run_pipeline_with_stats(input_path, output_path, config, write_debug=write_debug)
    return sum(counts.values()), counts


def run_pipeline_with_stats(
    input_path: Path,
    output_path: Path,
    config: TriageConfig,
    write_debug: bool = True,
) -> tuple[int, dict[str, int], dict[str, float | int]]:
    """Run triage across all tickets and return (total, status_counts, llm_stats)."""
    tickets = read_tickets_csv(input_path)
    agent = SupportTriageAgent(config)
    debug_dir = config.debug_dir / input_path.stem if write_debug else None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_counts: dict[str, int] = {"replied": 0, "escalated": 0}

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for ticket in tickets:
            decision = agent.triage_ticket(ticket, debug_dir=debug_dir)
            status_counts[decision.status] = status_counts.get(decision.status, 0) + 1
            writer.writerow(
                {
                    "issue": ticket.issue,
                    "subject": ticket.subject,
                    "company": ticket.company,
                    "response": decision.response,
                    "product_area": decision.product_area,
                    "status": decision.status,
                    "request_type": decision.request_type,
                    "justification": decision.justification,
                }
            )

    stats = {
        "http_calls": agent.llm.stats.http_calls,
        "cache_hits": agent.llm.stats.cache_hits,
        "retries_on_transient": agent.llm.stats.retries_on_transient,
        "total_latency_s": round(agent.llm.stats.total_latency_s, 3),
        "input_tokens": agent.llm.stats.input_tokens,
        "output_tokens": agent.llm.stats.output_tokens,
    }
    return len(tickets), status_counts, stats


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m code",
        description="Multi-domain terminal support triage agent (HackerRank, Claude, Visa).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Triage support tickets CSV and write predictions CSV.")
    run_cmd.add_argument(
        "--input",
        type=Path,
        default=Path("support_tickets/support_tickets.csv"),
        help="Path to input tickets CSV.",
    )
    run_cmd.add_argument(
        "--output",
        type=Path,
        default=Path("support_tickets/output.csv"),
        help="Path to output predictions CSV.",
    )
    run_cmd.add_argument(
        "--no-llm",
        action="store_true",
        help="Run deterministic rule-based offline fallback without LLM calls.",
    )
    run_cmd.add_argument(
        "--hybrid",
        action="store_true",
        help="Enable hybrid BM25 + embedding retrieval (when configured).",
    )
    run_cmd.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override cache directory (default: .cache/).",
    )
    run_cmd.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Override per-ticket debug trace directory (default: debug/).",
    )
    run_cmd.add_argument(
        "--no-debug",
        action="store_true",
        help="Disable writing per-ticket debug traces.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        cfg = TriageConfig.from_env(
            no_llm=args.no_llm,
            hybrid=args.hybrid,
            cache_dir=args.cache_dir,
            debug_dir=args.debug_dir,
        )
        total, counts = run_pipeline(
            input_path=args.input,
            output_path=args.output,
            config=cfg,
            write_debug=not args.no_debug,
        )
        mode = "offline-fallback" if not (not cfg.no_llm and bool(cfg.api_key)) else f"llm:{cfg.llm_provider}/{cfg.llm_model}"
        print(
            f"Triaged {total} tickets ({mode}) -> {args.output} | "
            f"replied={counts.get('replied', 0)} escalated={counts.get('escalated', 0)}"
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
