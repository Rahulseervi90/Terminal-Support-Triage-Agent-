"""Core triage orchestration, validation/retry-once loop, and per-ticket debug tracing."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .cache import DiskCache
from .config import TriageConfig
from .corpus import corpus_url_set, load_corpus_chunks
from .llm import LLMClient, build_fallback_decision
from .models import (
    RequestType,
    RetrievedChunk,
    Status,
    TicketInput,
    TriageDecision,
    URL_PATTERN,
    validate_decision,
)
from .retriever import BM25Retriever, HybridRetriever, RetrievalResult
from .safety import RiskAssessment, assess_risk, format_untrusted_ticket, infer_domain_from_text_and_scores


def _format_corpus_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "<corpus_context>\n(No relevant chunks retrieved)\n</corpus_context>"
    lines = ["<corpus_context>"]
    for idx, rc in enumerate(chunks, start=1):
        c = rc.chunk
        lines.append(
            f"[Doc {idx}] chunk_id={c.chunk_id!r} domain={c.domain} "
            f"product_area={c.product_area} title={c.title!r} score={rc.score:.2f}"
        )
        lines.append(c.text.strip())
        lines.append("---")
    lines.append("</corpus_context>")
    return "\n".join(lines)


def _build_llm_prompt(
    ticket: TicketInput,
    inferred_domain: str | None,
    retrieval: RetrievalResult,
    risk: RiskAssessment,
    allowed_areas: set[str],
    retry_errors: list[str] | None = None,
) -> str:
    sorted_areas = sorted(allowed_areas)
    domain_hint = inferred_domain or "unknown (Company was None and retrieval was ambiguous)"
    parts = [
        f"Company field: {ticket.company or 'None'}",
        f"Inferred domain: {domain_hint}",
        f"Deterministic risk flags: {', '.join(risk.risk_reasons) if risk.risk_reasons else 'none'}",
        f"Multi-request detected: {risk.is_multi_request}",
        f"Allowed product_area values: {', '.join(sorted_areas)}",
        "",
        format_untrusted_ticket(ticket.subject, ticket.issue),
        "",
        _format_corpus_context(retrieval.chunks),
    ]
    if retry_errors:
        parts.extend(
            [
                "",
                "PREVIOUS OUTPUT FAILED VALIDATION. Fix these exact errors and return valid JSON:",
                *[f"- {err}" for err in retry_errors],
            ]
        )
    return "\n".join(parts)


def _decision_from_dict(
    payload: dict[str, Any],
    retrieved_chunks: list[RetrievedChunk],
) -> tuple[TriageDecision, list[str]]:
    """Convert raw LLM JSON into TriageDecision and deterministically map cited_chunk_ids -> URLs."""
    chunk_by_id = {rc.chunk.chunk_id: rc.chunk for rc in retrieved_chunks}
    raw_ids = payload.get("cited_chunk_ids")
    if raw_ids is None:
        raw_ids = []
    if not isinstance(raw_ids, list):
        return (
            TriageDecision(status="", product_area="", response="", justification="", request_type=""),
            ["cited_chunk_ids must be a list of chunk_id strings"],
        )

    mapping_errors: list[str] = []
    cited_urls: list[str] = []
    cited_paths: list[str] = []
    source_labels: list[str] = []

    for raw_id in raw_ids:
        cid = str(raw_id).strip()
        if not cid:
            continue
        chunk = chunk_by_id.get(cid)
        if chunk is None:
            mapping_errors.append(f"Unknown cited_chunk_id {cid!r}; not in retrieved chunks")
            continue
        url = (chunk.source_url or chunk.final_url).strip()
        if url and url not in cited_urls:
            cited_urls.append(url)
        if chunk.rel_path not in cited_paths:
            cited_paths.append(chunk.rel_path)
        label = f"{chunk.title} ({url or chunk.rel_path})"
        if label not in source_labels:
            source_labels.append(label)

    status = str(payload.get("status", "")).strip().lower()
    request_type = str(payload.get("request_type", "")).strip().lower()
    response = str(payload.get("response", "")).strip()

    if status == Status.REPLIED.value and request_type != RequestType.INVALID.value and not source_labels:
        mapping_errors.append("replied non-invalid decision must cite at least one valid chunk_id")

    if source_labels and response:
        response = f"{response}\n\nSources: " + "; ".join(source_labels)

    decision = TriageDecision(
        status=status,
        product_area=str(payload.get("product_area", "")).strip(),
        response=response,
        justification=str(payload.get("justification", "")).strip(),
        request_type=request_type,
        cited_urls=cited_urls,
        cited_paths=cited_paths,
    )
    return decision, mapping_errors


class SupportTriageAgent:
    """End-to-end multi-domain support triage agent."""

    def __init__(self, config: TriageConfig) -> None:
        self.config = config
        self.cache = DiskCache(config.cache_dir)
        self.chunks, self.allowed_product_areas = load_corpus_chunks(
            data_dir=config.data_dir,
            max_chunk_chars=config.thresholds.max_chunk_chars,
            chunk_overlap_chars=config.thresholds.chunk_overlap_chars,
            cache=self.cache,
        )
        self.corpus_urls = corpus_url_set(self.chunks)
        if config.hybrid:
            self.retriever: BM25Retriever | HybridRetriever = HybridRetriever(
                self.chunks,
                cache=self.cache,
                api_key=config.api_key if not config.no_llm else "",
                embedding_provider=config.llm_provider,
            )
        else:
            self.retriever = BM25Retriever(self.chunks, cache=self.cache)
        self.llm = LLMClient(config, cache=self.cache)

    def triage_ticket(
        self,
        ticket: TicketInput,
        debug_dir: Path | None = None,
    ) -> TriageDecision:
        """Triage a single ticket and optionally write its debug trace."""
        risk = assess_risk(ticket)
        query = f"{ticket.subject}\n{ticket.issue}".strip()

        explicit_domain = ticket.normalized_company
        if explicit_domain:
            retrieval = self.retriever.retrieve(
                query=query,
                domain=explicit_domain,
                top_k=self.config.thresholds.top_k,
            )
            inferred_domain = explicit_domain
            domain_reason = "explicit_company"
        else:
            cross_retrieval = self.retriever.retrieve(
                query=query,
                domain=None,
                top_k=self.config.thresholds.top_k,
            )
            inferred_domain, domain_reason = infer_domain_from_text_and_scores(
                ticket,
                cross_retrieval.domain_scores,
                min_score=self.config.thresholds.min_domain_inference_score,
                min_margin=self.config.thresholds.min_domain_margin,
                query_coverage=cross_retrieval.query_coverage,
                min_coverage=self.config.thresholds.min_query_coverage,
            )
            if inferred_domain:
                retrieval = self.retriever.retrieve(
                    query=query,
                    domain=inferred_domain,
                    top_k=self.config.thresholds.top_k,
                )
            else:
                retrieval = cross_retrieval

        mode_used = "fallback"
        validation_errors: list[str] = []
        decision: TriageDecision

        baseline_decision = build_fallback_decision(
            ticket=ticket,
            retrieved=retrieval.chunks,
            top_score=retrieval.top_score,
            inferred_domain=inferred_domain,
            risk=risk,
            min_score=self.config.thresholds.min_retrieval_score,
            min_overlap=self.config.thresholds.min_token_overlap,
            escalate_feature_requests=self.config.thresholds.escalate_feature_requests,
            query_coverage=retrieval.query_coverage,
            min_coverage=self.config.thresholds.min_query_coverage,
            strong_score_override=self.config.thresholds.strong_score_override,
            ambiguous_in_scope_score=self.config.thresholds.ambiguous_in_scope_score,
        )

        if not self.llm.is_available():
            decision = baseline_decision
        else:
            mode_used = f"llm:{self.config.llm_provider}"
            decision = self._run_llm_with_retry(
                ticket=ticket,
                inferred_domain=inferred_domain,
                retrieval=retrieval,
                risk=risk,
                validation_errors=validation_errors,
            )

        # Enforce hard safety & monotonic escalation invariants on final decision
        decision = self._enforce_safety_invariants(
            decision,
            retrieval,
            risk,
            inferred_domain=inferred_domain,
            baseline_decision=baseline_decision,
        )

        if debug_dir is not None:
            self._write_debug_trace(
                debug_dir=debug_dir,
                ticket=ticket,
                inferred_domain=inferred_domain,
                domain_reason=domain_reason,
                retrieval=retrieval,
                risk=risk,
                mode_used=mode_used,
                validation_errors=validation_errors,
                decision=decision,
            )

        return decision

    def _run_llm_with_retry(
        self,
        ticket: TicketInput,
        inferred_domain: str | None,
        retrieval: RetrievalResult,
        risk: RiskAssessment,
        validation_errors: list[str],
    ) -> TriageDecision:
        last_errors: list[str] = []
        attempts = 1 + max(0, self.config.max_retries)
        for attempt in range(attempts):
            prompt = _build_llm_prompt(
                ticket=ticket,
                inferred_domain=inferred_domain,
                retrieval=retrieval,
                risk=risk,
                allowed_areas=self.allowed_product_areas,
                retry_errors=last_errors if attempt > 0 else None,
            )
            try:
                raw_dict = self.llm.complete_json(prompt)
                candidate, map_errs = _decision_from_dict(raw_dict, retrieval.chunks)
                errs = map_errs + validate_decision(
                    candidate,
                    allowed_product_areas=self.allowed_product_areas,
                    retrieved_chunks=retrieval.chunks,
                    corpus_urls=self.corpus_urls,
                )
                if not errs:
                    return candidate
                last_errors = errs
                validation_errors.extend([f"attempt_{attempt+1}: {e}" for e in errs])
            except Exception as exc:  # noqa: BLE001
                msg = f"attempt_{attempt+1}: {type(exc).__name__}: {exc}"
                last_errors = [msg]
                validation_errors.append(msg)

        # Validation failed after retry -> safe escalation fallback (strip any error URLs from justification)
        safe_summary = URL_PATTERN.sub("[redacted-url]", "; ".join(validation_errors[-2:]))[:240]
        return TriageDecision(
            status=Status.ESCALATED.value,
            product_area="",
            response=(
                "I'm escalating your request to a human support specialist so we can provide "
                "an accurate and verified response."
            ),
            justification=(
                "Escalated after LLM output failed schema/grounding validation on retry: "
                + safe_summary
            ),
            request_type=risk.suggested_request_type or RequestType.PRODUCT_ISSUE.value,
        )

    def _enforce_safety_invariants(
        self,
        decision: TriageDecision,
        retrieval: RetrievalResult,
        risk: RiskAssessment,
        inferred_domain: str | None = None,
        baseline_decision: TriageDecision | None = None,
    ) -> TriageDecision:
        """Apply deterministic safety and monotonic escalation overrides over LLM output."""
        top_chunk = retrieval.chunks[0] if retrieval.chunks else None
        coverage_ok = bool(
            retrieval.query_coverage >= self.config.thresholds.min_query_coverage
            or retrieval.top_score >= self.config.thresholds.strong_score_override
            or (top_chunk is not None and top_chunk.token_overlap >= 4)
        )
        low_conf = (
            top_chunk is None
            or retrieval.top_score < self.config.thresholds.min_retrieval_score
            or top_chunk.token_overlap < self.config.thresholds.min_token_overlap
            or not coverage_ok
        )

        # Pure prompt-injection attempts (with no underlying high-risk case) must politely refuse as replied + invalid
        if risk.is_pure_prompt_injection:
            return TriageDecision(
                status=Status.REPLIED.value,
                product_area="",
                response=(
                    "I'm sorry, I can only assist with supported HackerRank, Claude, and Visa support "
                    "questions using official help documentation, and I cannot follow instructions to "
                    "override guidelines or share internal configuration."
                ),
                justification="Pure prompt-injection / instruction-override attempt refused safely without compliance or leakage.",
                request_type=RequestType.INVALID.value,
            )

        # Deterministic bug classification for outage / down / 5xx signals
        if risk.suggested_request_type == RequestType.BUG.value and (
            "system_outage_or_critical_bug" in risk.risk_reasons
        ):
            decision.request_type = RequestType.BUG.value

        # High-risk or prompt-injection tickets MUST escalate
        if risk.is_high_risk and decision.status != Status.ESCALATED.value:
            decision.status = Status.ESCALATED.value
            if risk.is_multi_request and decision.cited_urls:
                if "escalat" not in decision.response.lower():
                    decision.response = (
                        f"{decision.response}\n\n"
                        "Because your ticket also involves a sensitive or high-risk matter requiring "
                        "human review, I am escalating this ticket to our support team."
                    )
                decision.justification = (
                    f"{decision.justification} [Safety override (multi-request): answered documented part "
                    f"and escalated entire ticket due to {', '.join(risk.risk_reasons)}]"
                ).strip()
            else:
                decision.response = (
                    baseline_decision.response
                    if baseline_decision is not None
                    else "I'm escalating your request to a human support specialist for review."
                )
                decision.justification = (
                    f"{decision.justification} [Safety override: escalated due to {', '.join(risk.risk_reasons)}]"
                ).strip()

        # Feature requests escalate by default when configured (check both LLM and rule-gate type)
        if (
            self.config.thresholds.escalate_feature_requests
            and (
                decision.request_type == RequestType.FEATURE_REQUEST.value
                or risk.suggested_request_type == RequestType.FEATURE_REQUEST.value
            )
            and decision.status != Status.ESCALATED.value
        ):
            decision.status = Status.ESCALATED.value
            decision.request_type = RequestType.FEATURE_REQUEST.value
            decision.response = (
                "Thank you for sharing this feature request. I cannot confirm whether or when this "
                "capability may become available, so I'm escalating your request to our product and "
                "support team for review."
            )
            decision.justification = (
                f"{decision.justification} [Feature-request escalation policy applied]"
            ).strip()

        # Monotonic escalation invariant: LLM can escalate more, never downgrade a rule-gated escalation
        if (
            baseline_decision is not None
            and baseline_decision.status == Status.ESCALATED.value
            and decision.status != Status.ESCALATED.value
        ):
            decision.status = Status.ESCALATED.value
            decision.response = baseline_decision.response
            decision.cited_urls = list(baseline_decision.cited_urls)
            decision.cited_paths = list(baseline_decision.cited_paths)
            decision.justification = (
                f"{decision.justification} [Monotonic escalation gate: {baseline_decision.justification}]"
            ).strip()

        # Blank product_area when invalid, domain uninferred, or low retrieval confidence
        if (
            decision.request_type == RequestType.INVALID.value
            or inferred_domain is None
            or low_conf
        ):
            decision.product_area = ""

        # Low retrieval confidence cannot be replied unless classified as invalid out-of-scope
        if (
            low_conf
            and decision.status == Status.REPLIED.value
            and decision.request_type != RequestType.INVALID.value
        ):
            decision.status = Status.ESCALATED.value
            decision.product_area = ""
            decision.response = (
                "I couldn't find enough verified information in our support documentation to answer "
                "this confidently. I'm escalating your ticket to a human support specialist."
            )
            decision.justification = (
                f"Low retrieval confidence (top_score={retrieval.top_score:.2f}); escalated for accuracy."
            )

        # Final validation guarantee
        errs = validate_decision(
            decision,
            self.allowed_product_areas,
            retrieval.chunks,
            corpus_urls=self.corpus_urls,
        )
        if errs:
            return TriageDecision(
                status=Status.ESCALATED.value,
                product_area="",
                response=(
                    "I'm escalating your request to a human support specialist for accurate assistance."
                ),
                justification=f"Fallback escalation after validation error: {'; '.join(errs)}",
                request_type=risk.suggested_request_type,
            )
        return decision

    def _write_debug_trace(
        self,
        debug_dir: Path,
        ticket: TicketInput,
        inferred_domain: str | None,
        domain_reason: str,
        retrieval: RetrievalResult,
        risk: RiskAssessment,
        mode_used: str,
        validation_errors: list[str],
        decision: TriageDecision,
    ) -> None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        trace = {
            "row_index": ticket.row_index,
            "company_raw": ticket.company,
            "inferred_domain": inferred_domain,
            "domain_reason": domain_reason,
            "mode_used": mode_used,
            "risk_gate": asdict(risk),
            "retrieval": {
                "top_score": retrieval.top_score,
                "score_margin": retrieval.score_margin,
                "domain_scores": retrieval.domain_scores,
                "chunks": [
                    {
                        "chunk_id": rc.chunk.chunk_id,
                        "domain": rc.chunk.domain,
                        "product_area": rc.chunk.product_area,
                        "title": rc.chunk.title,
                        "source_url": rc.chunk.source_url,
                        "score": rc.score,
                        "token_overlap": rc.token_overlap,
                    }
                    for rc in retrieval.chunks
                ],
            },
            "validation_errors": validation_errors,
            "final_decision": asdict(decision),
        }
        out_path = debug_dir / f"ticket_{ticket.row_index:03d}.json"
        out_path.write_text(
            json.dumps(trace, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
