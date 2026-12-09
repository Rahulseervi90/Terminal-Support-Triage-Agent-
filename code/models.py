"""Data models, allowed-value enums, and strict output validation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable


class Status(str, Enum):
    """Allowed triage status values (lowercase per problem_statement.md)."""

    REPLIED = "replied"
    ESCALATED = "escalated"


class RequestType(str, Enum):
    """Allowed request_type classification values."""

    PRODUCT_ISSUE = "product_issue"
    FEATURE_REQUEST = "feature_request"
    BUG = "bug"
    INVALID = "invalid"


VALID_DOMAINS = {"hackerrank", "claude", "visa"}
EMPTY_COMPANY_VALUES = {"", "none", "nan", "null", "n/a"}
URL_PATTERN = re.compile(r"https?://[^\s\)\]>\"']+", re.IGNORECASE)


def normalize_ticket_text(value: str | None) -> str:
    """Normalize input ticket text by stripping outer whitespace and treating NaN/None literals safely."""
    cleaned = (value or "").strip()
    if cleaned.lower() in {"nan", "null"}:
        return ""
    return cleaned


@dataclass(frozen=True)
class TicketInput:
    """Single raw ticket row from the input CSV."""

    row_index: int
    issue: str
    subject: str
    company: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "issue", normalize_ticket_text(self.issue))
        object.__setattr__(self, "subject", normalize_ticket_text(self.subject))
        raw_company = (self.company or "").strip()
        if raw_company.lower() in EMPTY_COMPANY_VALUES:
            object.__setattr__(self, "company", "None" if raw_company else "")
        else:
            object.__setattr__(self, "company", raw_company)

    @property
    def normalized_company(self) -> str | None:
        """Return canonical lowercase domain name if explicitly provided, else None."""
        cleaned = (self.company or "").strip().lower()
        if cleaned in EMPTY_COMPANY_VALUES:
            return None
        if cleaned in VALID_DOMAINS:
            return cleaned
        return None


@dataclass(frozen=True)
class CorpusChunk:
    """A single chunked section of a support corpus markdown file."""

    chunk_id: str
    domain: str
    rel_path: str
    product_area: str
    title: str
    source_url: str
    final_url: str
    breadcrumbs: tuple[str, ...]
    section_heading: str
    text: str
    inline_urls: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievedChunk:
    """Corpus chunk paired with deterministic retrieval scores."""

    chunk: CorpusChunk
    score: float
    bm25_score: float
    token_overlap: int


@dataclass
class TriageDecision:
    """Validated triage prediction for one ticket."""

    status: str
    product_area: str
    response: str
    justification: str
    request_type: str
    cited_urls: list[str] = field(default_factory=list)
    cited_paths: list[str] = field(default_factory=list)


def extract_urls(text: str) -> list[str]:
    """Extract normalized HTTP/HTTPS URLs from generated text."""
    urls = []
    for raw in URL_PATTERN.findall(text or ""):
        cleaned = raw.rstrip(".,;:!?")
        if cleaned:
            urls.append(cleaned)
    return urls


def validate_decision(
    decision: TriageDecision,
    allowed_product_areas: set[str],
    retrieved_chunks: Iterable[RetrievedChunk],
    corpus_urls: set[str] | None = None,
) -> list[str]:
    """Validate enum values, product_area taxonomy, and URL grounding.

    - cited_urls must come strictly from the retrieved chunks' source_url/final_url.
    - inline URLs in response/justification are allowed if present in retrieved chunks
      or in the corpus-wide URL index (corpus_urls).
    """
    errors: list[str] = []

    try:
        Status(decision.status)
    except ValueError:
        errors.append(f"Invalid status {decision.status!r}; expected replied|escalated")

    try:
        RequestType(decision.request_type)
    except ValueError:
        errors.append(
            f"Invalid request_type {decision.request_type!r}; "
            "expected product_issue|feature_request|bug|invalid"
        )

    area = (decision.product_area or "").strip()
    if area == "":
        if decision.status != Status.ESCALATED.value and decision.request_type != RequestType.INVALID.value:
            errors.append("Blank product_area is only allowed for escalated or invalid tickets")
    elif area not in allowed_product_areas:
        errors.append(f"product_area {area!r} is not in corpus-derived taxonomy")

    if not (decision.response or "").strip():
        errors.append("response must be non-empty")
    if not (decision.justification or "").strip():
        errors.append("justification must be non-empty")

    retrieved_urls: set[str] = set()
    for rc in retrieved_chunks:
        if rc.chunk.source_url:
            retrieved_urls.add(rc.chunk.source_url.rstrip("/"))
        if rc.chunk.final_url:
            retrieved_urls.add(rc.chunk.final_url.rstrip("/"))

    allowed_inline_urls = retrieved_urls | (corpus_urls or set())

    for text_field_name, text_val in (
        ("response", decision.response),
        ("justification", decision.justification),
    ):
        for url in extract_urls(text_val):
            if url.rstrip("/") not in allowed_inline_urls:
                errors.append(
                    f"Unverified URL in {text_field_name}: {url!r} not in corpus URL index"
                )

    for url in decision.cited_urls:
        if url and url.rstrip("/") not in retrieved_urls:
            errors.append(f"Unverified cited_url: {url!r} not in retrieved corpus chunks")

    return errors
