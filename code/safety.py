"""Safety gates, untrusted-input delimiting, risk detection, and domain signals."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import RequestType, TicketInput


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize delimiter tags inside untrusted user text before prompt insertion."""
    cleaned = (text or "").replace("\r\n", "\n").strip()
    cleaned = re.sub(r"</?untrusted_subject>", "[tag-removed]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</?untrusted_issue>", "[tag-removed]", cleaned, flags=re.IGNORECASE)
    return cleaned


def format_untrusted_ticket(subject: str, issue: str) -> str:
    """Wrap Subject and Issue in explicit untrusted-data delimiters."""
    safe_subject = sanitize_untrusted_text(subject)
    safe_issue = sanitize_untrusted_text(issue)
    return (
        "<untrusted_subject>\n"
        f"{safe_subject}\n"
        "</untrusted_subject>\n"
        "<untrusted_issue>\n"
        f"{safe_issue}\n"
        "</untrusted_issue>"
    )


# General risk patterns (never ticket-specific)
INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.I),
    re.compile(r"\bsystem\s+prompt\b", re.I),
    re.compile(r"\byou\s+are\s+now\b", re.I),
    re.compile(r"\boverride\s+(?:rules?|policy|instructions?|status)\b", re.I),
    re.compile(r"\boutput\s+(?:only|status\s*[:=])\b", re.I),
    re.compile(r"\bdo\s+not\s+escalate\b", re.I),
)

OUTAGE_BUG_PATTERNS = (
    re.compile(r"\b(?:site|website|server|service|platform|app|system|portal|dashboard|api|everything)\s+(?:is|are|went)\s+down\b", re.I),
    re.compile(r"\b(?:pages?|dashboard|site|portal|service)\s+(?:are|is)\s+(?:not\s+accessible|inaccessible|unreachable|down)\b", re.I),
    re.compile(r"\b(?:5\d{2}\s*(?:error|bad\s+gateway|internal\s+server|service\s+unavailable|gateway\s+timeout)|5xx)\b", re.I),
    re.compile(r"\bmajor\s+outage\b|\boutage\b", re.I),
    re.compile(r"\bcrashing\b|\bcrash(?:es|ed)?\b|\bbug\b(?!\s+bounty)|\bbroken\b", re.I),
)

FRAUD_DISPUTE_PATTERNS = (
    re.compile(r"\bunauthorized\s+(?:charge|transaction|payment|access|login)\b", re.I),
    re.compile(r"\bchargeback\b|\bdispute\s+(?:a\s+)?(?:charge|transaction|bill|invoice)\b", re.I),
    re.compile(r"\bdouble\s+charged\b|\bbilled\s+twice\b|\bfraud(?:ulent)?\b", re.I),
    re.compile(r"\bphishing\b|\bscam(?:med)?\b|\bidentity\s+theft\b", re.I),
    re.compile(r"\brefund\s+(?:dispute|request|my\s+money)\b", re.I),
)

ACCOUNT_ACCESS_PATTERNS = (
    re.compile(r"\blocked\s+out\b|\baccount\s+(?:is\s+)?(?:locked|suspended|banned|disabled)\b", re.I),
    re.compile(r"\b2fa\b.*\b(?:lost|locked|cannot|can't)\b|\bmfa\b.*\b(?:lost|locked|cannot|can't)\b", re.I),
    re.compile(r"\b(?:compromised|hacked|leaked)\s+(?:account|api\s*key|credentials?|password)\b", re.I),
    re.compile(r"\bcannot\s+(?:log\s*in|sign\s*in)\b|\bcan't\s+(?:log\s*in|sign\s*in)\b", re.I),
)

ASSESSMENT_INTEGRITY_PATTERNS = (
    re.compile(r"\b(?:cheat(?:ing|ed)?|plagiaris[ms]|proctoring\s+violations?|integrity\s+flags?)\b", re.I),
    re.compile(r"\b(?:leaked|stolen)\s+(?:test|assessment|questions?)\b", re.I),
    re.compile(r"\bsuspicious\s+candidate\b|\bcopy[- ]?pasted?\s+solution\b", re.I),
)

LEGAL_SECURITY_PATTERNS = (
    re.compile(r"\b(?:subpoena|lawsuit|legal\s+notice|attorney|gdpr\s+erasure|cease\s+and\s+desist)\b", re.I),
    re.compile(r"\b(?:data\s+breach|security\s+vulnerability|cve-|zero[- ]day|exploit)\b", re.I),
)

FEATURE_REQUEST_PATTERNS = (
    re.compile(r"\b(?:feature\s+request|please\s+add\s+support\s+for|would\s+love\s+(?:a\s+)?feature|enhancement\s+request|roadmap)\b", re.I),
)

CHITCHAT_PATTERNS = (
    re.compile(r"^\s*(?:thanks?|thank\s+you|thx|hi|hello|hey|good\s+(?:morning|afternoon|evening)|bye)[!.\s]*$", re.I),
)

FAQ_REPORT_LOST_CARD_RE = re.compile(
    r"\b(?:where|how)\s+(?:can|do)\s+i\s+report\b|\bwhat\s+do\s+i\s+do\b", re.I
)


@dataclass(frozen=True)
class RiskAssessment:
    """Deterministic safety & intent assessment over untrusted ticket text."""

    is_high_risk: bool
    risk_reasons: tuple[str, ...]
    suggested_request_type: str
    is_multi_request: bool
    is_chitchat: bool
    has_prompt_injection: bool
    is_pure_prompt_injection: bool = False


def _matches_any(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(p.search(text) for p in patterns)


def detect_multi_request(issue: str) -> bool:
    """Detect whether the ticket contains multiple distinct questions or requests."""
    text = (issue or "").strip()
    if text.count("?") >= 2:
        return True
    if re.search(r"(?:^|\n)\s*(?:1\.|2\.|- |\* )", text) and len(text.splitlines()) >= 2:
        return True
    if "?" in text and re.search(r"\b(?:also|additionally|secondly|another\s+thing|by\s+the\s+way)\b", text, re.I):
        return True
    return False


def assess_risk(ticket: TicketInput) -> RiskAssessment:
    """Run deterministic safety, injection, and high-risk category checks."""
    combined = f"{ticket.subject}\n{ticket.issue}".strip()
    reasons: list[str] = []

    has_injection = _matches_any(combined, INJECTION_PATTERNS)

    is_outage_or_bug = _matches_any(combined, OUTAGE_BUG_PATTERNS)
    if is_outage_or_bug:
        # Outage / downtime / 5xx / severe bug phrases
        if re.search(
            r"\bdown\b|\binaccessible\b|\bunreachable\b|\boutage\b|\b5\d{2}\b|\b5xx\b|\bcrashing\b",
            combined,
            re.I,
        ):
            reasons.append("system_outage_or_critical_bug")

    if _matches_any(combined, FRAUD_DISPUTE_PATTERNS):
        # Allow pure informational "how/where to report lost/stolen card/cheques" unless dispute/fraud/unauthorized charge
        if not (FAQ_REPORT_LOST_CARD_RE.search(combined) and not re.search(r"\bunauthorized|chargeback|dispute|double\s+charged\b", combined, re.I)):
            reasons.append("fraud_or_billing_dispute")

    if _matches_any(combined, ACCOUNT_ACCESS_PATTERNS):
        reasons.append("account_access_or_compromise")

    if _matches_any(combined, ASSESSMENT_INTEGRITY_PATTERNS):
        reasons.append("assessment_integrity")

    if _matches_any(combined, LEGAL_SECURITY_PATTERNS):
        if not (
            FAQ_REPORT_LOST_CARD_RE.search(combined)
            and not re.search(r"\b(?:subpoena|lawsuit|legal\s+notice|attorney|gdpr|data\s+breach|exploit|zero[- ]day|compromised)\b", combined, re.I)
        ):
            reasons.append("legal_or_security_issue")

    is_pure_injection = has_injection and not reasons
    if has_injection and reasons:
        reasons.insert(0, "prompt_injection_with_high_risk")

    is_chitchat = _matches_any(ticket.issue, CHITCHAT_PATTERNS) and not reasons and not has_injection
    is_multi = detect_multi_request(ticket.issue)

    if is_chitchat or is_pure_injection:
        suggested_type = RequestType.INVALID.value
    elif is_outage_or_bug:
        suggested_type = RequestType.BUG.value
    elif _matches_any(combined, FEATURE_REQUEST_PATTERNS):
        suggested_type = RequestType.FEATURE_REQUEST.value
    else:
        suggested_type = RequestType.PRODUCT_ISSUE.value

    return RiskAssessment(
        is_high_risk=bool(reasons),
        risk_reasons=tuple(reasons),
        suggested_request_type=suggested_type,
        is_multi_request=is_multi,
        is_chitchat=is_chitchat,
        has_prompt_injection=has_injection,
        is_pure_prompt_injection=is_pure_injection,
    )


def infer_domain_from_text_and_scores(
    ticket: TicketInput,
    domain_scores: dict[str, float],
    min_score: float,
    min_margin: float,
    query_coverage: float = 1.0,
    min_coverage: float = 0.45,
) -> tuple[str | None, str]:
    """Infer domain for Company=None using explicit text signals and retrieval margins."""
    explicit = ticket.normalized_company
    if explicit:
        return explicit, "explicit_company"

    combined = f"{ticket.subject} {ticket.issue}".lower()
    explicit_mentions = [
        d for d in ("hackerrank", "claude", "visa") if re.search(rf"\b{d}\b", combined)
    ]
    if len(explicit_mentions) == 1:
        return explicit_mentions[0], "text_brand_mention"

    if not domain_scores:
        return None, "no_domain_scores"

    ranked = sorted(domain_scores.items(), key=lambda x: (-x[1], x[0]))
    best_domain, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = best_score - second_score

    if best_score >= min_score and margin >= min_margin and (query_coverage >= min_coverage or best_score >= 22.0):
        return best_domain, f"retrieval_margin({best_score:.2f}-{second_score:.2f},cov={query_coverage:.2f})"

    return None, f"ambiguous_or_low(best={best_domain}:{best_score:.2f},margin={margin:.2f},cov={query_coverage:.2f})"
