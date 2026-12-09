"""Evaluation script reporting per-column accuracy, escalation P/R, and mismatches."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .cli import read_tickets_csv, run_pipeline_with_stats
from .config import TriageConfig
from .corpus import corpus_url_set, load_corpus_chunks
from .models import extract_urls


@dataclass
class EvalReport:
    """Structured evaluation metrics and mismatch diagnostics."""

    total_rows: int
    status_accuracy: float
    request_type_accuracy: float
    product_area_accuracy: float
    url_grounding_accuracy: float
    escalation_precision: float
    escalation_recall: float
    tp_escalated: int
    fp_escalated: int
    fn_escalated: int
    mismatches: list[dict[str, str]]


def _load_rows_normalized(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, str]] = []
        for row in reader:
            norm = {(k or "").strip().lower().replace(" ", "_"): (v or "").strip() for k, v in row.items()}
            rows.append(norm)
        return rows


def evaluate_predictions(
    gold_path: Path,
    pred_path: Path,
    corpus_urls: set[str],
) -> EvalReport:
    """Compare predicted CSV against labeled gold CSV."""
    gold_rows = _load_rows_normalized(gold_path)
    pred_rows = _load_rows_normalized(pred_path)
    if len(gold_rows) != len(pred_rows):
        raise ValueError(f"Row count mismatch: gold={len(gold_rows)} vs pred={len(pred_rows)}")

    total = len(gold_rows)
    if total == 0:
        raise ValueError("Gold CSV has 0 rows")

    status_ok = 0
    req_ok = 0
    area_ok = 0
    url_ok = 0
    tp = fp = fn = 0
    mismatches: list[dict[str, str]] = []

    for idx, (g, p) in enumerate(zip(gold_rows, pred_rows)):
        g_status = g.get("status", "").lower()
        p_status = p.get("status", "").lower()
        g_req = g.get("request_type", "").lower()
        p_req = p.get("request_type", "").lower()
        g_area = g.get("product_area", "").lower()
        p_area = p.get("product_area", "").lower()

        s_match = g_status == p_status
        r_match = g_req == p_req
        a_match = g_area == p_area

        if s_match:
            status_ok += 1
        if r_match:
            req_ok += 1
        if a_match:
            area_ok += 1

        # Escalation precision & recall (positive class = "escalated")
        if p_status == "escalated" and g_status == "escalated":
            tp += 1
        elif p_status == "escalated" and g_status != "escalated":
            fp += 1
        elif p_status != "escalated" and g_status == "escalated":
            fn += 1

        emitted_urls = extract_urls(p.get("response", "")) + extract_urls(p.get("justification", ""))
        urls_valid = all(u.rstrip("/") in corpus_urls for u in emitted_urls)
        if urls_valid:
            url_ok += 1

        if not (s_match and r_match and a_match and urls_valid):
            mismatches.append(
                {
                    "row": str(idx),
                    "company": g.get("company", ""),
                    "issue_snippet": g.get("issue", "").replace("\n", " ")[:90],
                    "status": f"gold={g_status} pred={p_status}" + ("" if s_match else " [MISS]"),
                    "request_type": f"gold={g_req} pred={p_req}" + ("" if r_match else " [MISS]"),
                    "product_area": f"gold={g_area!r} pred={p_area!r}" + ("" if a_match else " [MISS]"),
                    "urls_valid": str(urls_valid),
                    "justification": p.get("justification", "")[:140],
                }
            )

    esc_precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    esc_recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

    return EvalReport(
        total_rows=total,
        status_accuracy=status_ok / total,
        request_type_accuracy=req_ok / total,
        product_area_accuracy=area_ok / total,
        url_grounding_accuracy=url_ok / total,
        escalation_precision=esc_precision,
        escalation_recall=esc_recall,
        tp_escalated=tp,
        fp_escalated=fp,
        fn_escalated=fn,
        mismatches=mismatches,
    )


def print_report(title: str, report: EvalReport) -> None:
    """Print formatted evaluation metrics and mismatch table."""
    print(f"=== Evaluation: {title} ({report.total_rows} rows) ===")
    print(f"status_accuracy       : {report.status_accuracy:.3f}")
    print(f"request_type_accuracy : {report.request_type_accuracy:.3f}")
    print(f"product_area_accuracy : {report.product_area_accuracy:.3f}")
    print(f"url_grounding_accuracy: {report.url_grounding_accuracy:.3f}")
    print(f"escalation_precision  : {report.escalation_precision:.3f} (TP={report.tp_escalated}, FP={report.fp_escalated})")
    print(f"escalation_recall     : {report.escalation_recall:.3f} (TP={report.tp_escalated}, FN={report.fn_escalated})")
    print(f"mismatches            : {len(report.mismatches)}")
    for m in report.mismatches:
        print(
            f"  [row {m['row']} | {m['company']}] {m['issue_snippet']}\n"
            f"    status: {m['status']} | type: {m['request_type']} | area: {m['product_area']} | urls_ok={m['urls_valid']}\n"
            f"    just: {m['justification']}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate triage predictions against labeled CSV.")
    parser.add_argument("--gold", type=Path, required=True, help="Labeled gold CSV path.")
    parser.add_argument("--pred", type=Path, default=None, help="Existing prediction CSV path.")
    parser.add_argument("--run", action="store_true", help="Run agent on --gold before evaluating.")
    parser.add_argument("--no-llm", action="store_true", help="Force offline fallback when --run is used.")
    parser.add_argument("--hybrid", action="store_true", help="Use hybrid retrieval when --run is used.")
    args = parser.parse_args(argv)

    cfg = TriageConfig.from_env(no_llm=args.no_llm, hybrid=args.hybrid)
    chunks, _ = load_corpus_chunks(cfg.data_dir)
    corpus_urls = corpus_url_set(chunks)

    pred_path = args.pred
    llm_stats: dict[str, float | int] | None = None
    if args.run:
        if pred_path is None:
            pred_path = cfg.debug_dir / f"pred_{args.gold.stem}.csv"
        _, _, llm_stats = run_pipeline_with_stats(args.gold, pred_path, cfg, write_debug=True)
    elif pred_path is None:
        parser.error("Provide --pred or pass --run")

    # Sanity check that gold tickets parsed cleanly
    _ = read_tickets_csv(args.gold)
    report = evaluate_predictions(args.gold, pred_path, corpus_urls)
    print_report(args.gold.name, report)
    if llm_stats and (llm_stats["http_calls"] or llm_stats["cache_hits"]):
        print(
            f"LLM telemetry: http_calls={llm_stats['http_calls']} "
            f"cache_hits={llm_stats['cache_hits']} "
            f"retries_on_transient={llm_stats['retries_on_transient']} "
            f"latency={llm_stats['total_latency_s']}s "
            f"tokens_in={llm_stats['input_tokens']} tokens_out={llm_stats['output_tokens']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
