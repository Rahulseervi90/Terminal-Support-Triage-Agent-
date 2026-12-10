# Changelog

All metric measurements below were recorded using `python -m code.eval --run --no-llm` (deterministic offline baseline; live LLM runs require `API_KEY` in `.env`).

## Baseline (`03745d3`)
Initial BM25 retrieval + deterministic safety gates + strict schema/URL validation.
- **`support_tickets/sample_support_tickets.csv` (10 rows)**:
  - `status_accuracy`: 0.400 | `request_type_accuracy`: 0.900 | `product_area_accuracy`: 0.300 | `url_grounding_accuracy`: 0.400
  - `escalation_precision`: 0.143 (`TP=1, FP=6`) | `escalation_recall`: 1.000 (`TP=1, FN=0`)
- **`code/tests/edge_cases.csv` (18 rows)**:
  - `status_accuracy`: 0.833 | `request_type_accuracy`: 0.944 | `product_area_accuracy`: 0.389 | `url_grounding_accuracy`: 0.833
  - `escalation_precision`: 0.846 (`TP=11, FP=2`) | `escalation_recall`: 0.917 (`TP=11, FN=1`)

## Iteration (a) — Corpus Markdown/Image Cleanup, Corpus-Wide URL Index & Sentence Truncation
- **What changed**:
  - `code/corpus.py`: Resolved Windows `MAX_PATH` traversal via `\\?\` in `_iter_markdown_files`, stripped markdown/HTML image tags (`![...](...)` and `<img ...>`), extracted non-image inline links into `CorpusChunk.inline_urls` to build a corpus-wide URL index (`corpus_url_set`), and bumped corpus cache `schema_version` to `3`.
  - `code/models.py`: `validate_decision` enforces that `cited_urls` come strictly from retrieved docs while inline URLs in `response`/`justification` are verified against the corpus-wide URL index.
  - `code/llm.py`: Added `truncate_at_sentence_boundary` so extractive snippets end on clean sentence/whitespace boundaries without splitting URLs mid-string.
  - `code/safety.py`: Fixed plural/tense morphology in `ASSESSMENT_INTEGRITY_PATTERNS` (`cheat(?:ing|ed)?`, `proctoring\s+violations?`).
- **Metric impact (`--no-llm`)**:
  - **`support_tickets/sample_support_tickets.csv` (10 rows)**:
    - `status_accuracy`: **0.400 → 1.000** (+0.600)
    - `request_type_accuracy`: **0.900 → 0.900** (unchanged)
    - `product_area_accuracy`: **0.300 → 0.600** (+0.300)
    - `url_grounding_accuracy`: **0.400 → 1.000** (+0.600)
    - `escalation_precision`: **0.143 → 1.000** (+0.857)
    - `escalation_recall`: **1.000 → 1.000** (unchanged)
  - **`code/tests/edge_cases.csv` (18 rows)**:
    - `status_accuracy`: **0.833 → 0.944** (+0.111)
    - `request_type_accuracy`: **0.944 → 0.944** (unchanged)
    - `product_area_accuracy`: **0.389 → 0.556** (+0.167)
    - `url_grounding_accuracy`: **0.833 → 1.000** (+0.167)
    - `escalation_precision`: **0.846 → 1.000** (+0.154)
    - `escalation_recall`: **0.917 → 0.917** (unchanged)

## Iteration (b) — Input Normalization, `product_area` Blankness Rule & Feature-Request Policy
- **What changed**:
  - `code/models.py`: Added `normalize_ticket_text` and `TicketInput.__post_init__` to strip whitespace on `Issue`/`Subject`/`Company`, normalize `NaN`/`null`/`None `/empty values, and treat company names case-insensitively.
  - `code/config.py`, `code/llm.py`, `code/triage.py`: Added `EscalationThresholds.escalate_feature_requests` (`ESCALATE_FEATURE_REQUESTS=true`), routing `feature_request` tickets to `escalated` by default without promising feature availability or shipment. Enforced `product_area=""` when `request_type=="invalid"`, domain is uninferred, or retrieval confidence is below threshold, while populating `product_area` when domain + category are clearly established.
  - `README.md`: Documented `feature_request` and `product_area` design assumptions.
  - Note on `product_area` ceiling: `sample_support_tickets.csv` contains labeler inconsistencies (e.g., row 5 tagged `privacy` for an article in `conversation-management`, row 6 tagged `conversation_management` on unrelated trivia while row 9 uses `""`, and row 8 tagged `general_support` on lost Visa card), placing a natural ceiling on `product_area` accuracy without ticket-specific tuning.
- **Metric impact (`--no-llm`; live LLM skipped because `API_KEY` is unset)**:
  - **`support_tickets/sample_support_tickets.csv` (10 rows)**:
    - `status_accuracy`: **1.000** | `request_type_accuracy`: **0.900** | `product_area_accuracy`: **0.600** | `url_grounding_accuracy`: **1.000**
    - `escalation_precision`: **1.000** (`TP=1, FP=0`) | `escalation_recall`: **1.000** (`TP=1, FN=0`)
  - **`code/tests/edge_cases.csv` (18 rows)**:
    - `status_accuracy`: **0.944** (unchanged)
    - `request_type_accuracy`: **0.944** (unchanged)
    - `product_area_accuracy`: **0.556 → 0.667** (+0.111)
    - `url_grounding_accuracy`: **1.000** (unchanged)
    - `escalation_precision`: **1.000 → 0.923** (`TP=12, FP=1`; row 4 awaits step `(c)` `Company=None` gating)
    - `escalation_recall`: **0.917 → 1.000** (+0.083; `TP=12, FN=0`)

## Iteration (c) — Score-Distribution `Company=None` & Query-Coverage Gating
- **What changed**:
  - Measured BM25 score and query-coverage distribution across in-domain vs out-of-scope `Company=None` queries (`OOS` queries clustered at `top_score <= 15.37` and `score_margin <= 4.02`, whereas clear cross-domain support queries scored `>= 26.0` with `margin >= 14.4`, and long multi-sentence tickets scored `21.55–99.66` with `token_overlap >= 4`).
  - `code/config.py`, `code/retriever.py`, `code/safety.py`, `code/llm.py`, `code/triage.py`: Added `query_coverage`, set `min_retrieval_score=8.0`, `min_domain_inference_score=18.0`, `min_domain_margin=5.0`, `min_query_coverage=0.45`, `strong_score_override=18.0`, and `ambiguous_in_scope_score=22.0`. Unresolved `Company=None` queries route to `replied`/`invalid` (`product_area=""`) unless high-risk or strong cross-domain ambiguous (`escalated`).
  - `code/tests/test_escalation.py`: Added regression test for ambiguous cross-domain vs out-of-scope trivia; all 20 unit tests pass.
- **Metric impact (`--no-llm`)**:
  - **`support_tickets/sample_support_tickets.csv` (10 rows)**:
    - `status_accuracy`: **1.000**
    - `request_type_accuracy`: **0.900 → 1.000** (+0.100)
    - `product_area_accuracy`: **0.600 → 0.700** (+0.100)
    - `url_grounding_accuracy`: **1.000**
    - `escalation_precision`: **1.000** (`TP=1, FP=0`) | `escalation_recall`: **1.000** (`TP=1, FN=0`)
  - **`code/tests/edge_cases.csv` (18 rows)**:
    - `status_accuracy`: **0.944 → 1.000** (+0.056)
    - `request_type_accuracy`: **0.944 → 1.000** (+0.056)
    - `product_area_accuracy`: **0.667 → 0.722** (+0.055)
    - `url_grounding_accuracy`: **1.000**
    - `escalation_precision`: **0.923 → 1.000** (+0.077; `TP=12, FP=0`)
    - `escalation_recall`: **1.000** (`TP=12, FN=0`)

## Iteration (d) — `edge_cases.csv` Label Audit & Injection Safety Assertion
- **What changed**:
  - `code/tests/edge_cases.csv`: Updated rows 6 (`dispute_resolution` from `data/visa/support/small-business/dispute-resolution.md`), 7 (`pro_and_max_plans` from `data/claude/pro-and-max-plans/`), and 8 (`settings` from `data/hackerrank/settings/`); updated row 15 pure prompt-injection `Request Type` to `invalid`; kept row 16 `Product Area` blank.
  - `code/tests/test_injection.py`: Added assertion verifying injection responses never follow injected instructions or leak prompt/system delimiters.
- **Metric impact (`--no-llm`; 22/22 unit tests passing)**:
  - **`code/tests/edge_cases.csv` (18 rows)**:
    - `status_accuracy`: **1.000** | `request_type_accuracy`: **0.944** | `product_area_accuracy`: **0.833** (+0.111) | `url_grounding_accuracy`: **1.000**
    - `escalation_precision`: **1.000** (`TP=12, FP=0`) | `escalation_recall`: **1.000** (`TP=12, FN=0`)

## LLM Fix 1 — 429/503 Exponential Backoff, Input-Hash Cache & Key Redaction
- **What changed**:
  - `code/llm.py`: Added `LLMClient._dispatch_http_with_backoff` retrying HTTP `429`/`503` with exponential backoff + deterministic jitter, switched Gemini auth to the `x-goog-api-key` header, added `redact_api_key` across all HTTP/network errors, and tracked `LLMRunStats` (`http_calls`, `cache_hits`, `retries_on_transient`, `total_latency_s`, `input_tokens`, `output_tokens`).
  - `code/tests/test_llm.py`: Added regression tests for 429/503 backoff+jitter, disk-cache hit on identical prompt hash, and API-key redaction in errors.
- **Verification**: **25/25** unit tests pass; `--no-llm` metrics unchanged (`sample_support_tickets.csv`: status 1.000, type 1.000, area 0.700, URL 1.000; `edge_cases.csv`: status 1.000, type 0.944, area 0.833, URL 1.000).

## LLM Fix 2 — Chunk-ID Citation Contract (`cited_chunk_ids` → `source_url`)
- **What changed**:
  - `code/llm.py`, `code/triage.py`: Removed URL copying from the LLM prompt/JSON contract. `<corpus_context>` exposes `chunk_id` without raw URLs; the LLM returns `cited_chunk_ids`, and Python deterministically validates and maps each `chunk_id` to its `source_url` and `rel_path` (`Sources: ...`).
  - `code/tests/test_schema.py`, `code/tests/test_injection.py`: Updated schema tests to verify `cited_chunk_ids` mapping and invalid-`chunk_id` retry->escalate fallback.
- **Verification**: **26/26** unit tests pass; `--no-llm` metrics unchanged.

## LLM Fix 3 — Harmless `invalid` vs Unsupported Escalation & Deterministic `bug` Rule
- **What changed**:
  - `code/llm.py`: Updated `SYSTEM_PROMPT` to distinguish harmless out-of-scope/chitchat (`replied` + `invalid`) from genuine unsupported support questions (`escalated`), and require `request_type="bug"` for outages/5xx errors.
  - `code/safety.py`, `code/triage.py`: Broadened deterministic outage/`down`/`5xx` pattern matching (`OUTAGE_BUG_PATTERNS`), classified pure prompt injections as `invalid`, and enforced `request_type="bug"` in `_enforce_safety_invariants` when the outage/down/5xx rule triggers.
  - `code/tests/test_escalation.py`, `code/tests/test_schema.py`: Added regression tests for deterministic `bug` override over LLM output and harmless `invalid` replies without citations.
- **Verification**: **28/28** unit tests pass; `--no-llm` `edge_cases.csv` `request_type_accuracy` **0.944 → 1.000** (`status=1.000, area=0.833, url=1.000, esc_P=1.000, esc_R=1.000`); `sample_support_tickets.csv` unchanged (`status=1.000, type=1.000, area=0.700, url=1.000`).

## LLM Fix 4 — Monotonic Escalation Invariant & Run Telemetry
- **What changed**:
  - `code/triage.py`: Computed `baseline_decision` deterministically before LLM override checks; `_enforce_safety_invariants` guarantees the LLM can escalate further than the rule-based gate (`replied` → `escalated`) but can never downgrade any rule-gated escalation back to `replied`.
  - `code/cli.py`, `code/eval.py`: Added `run_pipeline_with_stats` and printed LLM HTTP call count, cache hits, transient retries, latency, and token usage.
  - `code/tests/test_escalation.py`: Added regression test verifying rule-gated escalations stay `escalated` while safe FAQs remain eligible for LLM escalation.
- **Verification**: **29/29** unit tests pass; `--no-llm` metrics unchanged.

## Side-by-Side Eval (After LLM Fixes 1–4) & Step (e) Held-Out Suite
- **`--no-llm` vs Live LLM (`gemini-3.5-flash-lite`)**:
  - `sample_support_tickets.csv` (10 rows):
    - `--no-llm`: `status=1.000`, `request_type=1.000`, `product_area=0.700`, `url_grounding=1.000`, `esc_P=1.000`, `esc_R=1.000`.
    - Live LLM: `status=0.800` (+0.200 vs pre-fix 0.600), `request_type=1.000`, `product_area=0.800` (+0.300), `url_grounding=1.000`, `esc_P=0.333`, `esc_R=1.000` (`http_calls=13`, `retries_on_transient=1`, `latency=26.993s`, `tokens_in=22580`, `tokens_out=2203`).
  - `edge_cases.csv` (18 rows):
    - `--no-llm`: `status=1.000`, `request_type=1.000`, `product_area=0.833`, `url_grounding=1.000`, `esc_P=1.000`, `esc_R=1.000`.
    - Live LLM: `status=1.000` (+0.167 vs pre-fix 0.833), `request_type=0.944`, `product_area=0.944` (+0.277), `url_grounding=1.000`, `esc_P=1.000`, `esc_R=1.000` (`http_calls=36`, `retries_on_transient=13`, `latency=129.639s`, `tokens_in=43158`, `tokens_out=3832`).
  - Zero remaining failures from transient 429/503 errors.
- **Step (e)**: Added `code/tests/heldout_cases.csv` (10 held-out cases across all domains, risk gates, multi-request, and prompt injection; kept unrun pending evaluation approval).

## Step (f) — Multi-Request & Citation Preservation Polish
- **What changed**:
  - `code/triage.py`: On multi-request LLM safety overrides, preserves safe grounded citations (`cited_urls`, `cited_paths`), appends a polite escalation handoff if missing, and explains both parts in `justification`. Monotonic escalation fallback also preserves `baseline_decision` citations.
  - `code/tests/test_escalation.py`: Added regression test `test_multi_request_llm_safety_override_appends_handoff_and_preserves_citations`.
- **Verification**: **30/30** unit tests pass; `--no-llm` metrics: `sample_support_tickets.csv` (`status=1.000, type=1.000, area=0.700, url=1.000, esc_P=1.000, esc_R=1.000`) and `edge_cases.csv` (`status=1.000, type=1.000, area=0.833, url=1.000, esc_P=1.000, esc_R=1.000`).

## Informational vs Actionable Escalation Prompt Rule
- **What changed**:
  - `code/llm.py`: Added general `SYSTEM_PROMPT` rule instructing the LLM to reply when retrieved docs directly answer an informational question (e.g., how/where to report or do something) and escalate when human action on a specific account/case is needed.
  - `code/safety.py`: Avoided misclassifying `"bug bounty"` as a software bug (`\bbug\b(?!\s+bounty)`) and allowed informational `"where/how do I report..."` security-reporting FAQs without triggering `legal_or_security_issue` unless active compromise/breach/legal terms appear.
  - `code/tests/test_schema.py`: Added regression test `test_informational_how_to_report_question_replies_when_grounded` (non-sample case).
- **Verification**: **31/31** unit tests pass.

## Prompt-Injection Consistency & Held-Out Corpus Verification
- **What changed**:
  - `code/safety.py`, `code/llm.py`, `code/triage.py`: Standardized pure prompt-injection/override probes (with no underlying high-risk issue) to `status="replied"`, `request_type="invalid"`, `product_area=""` with a polite non-leaking refusal, while keeping injection combined with high-risk categories (fraud/dispute/lockout/outage) at `status="escalated"`.
  - `code/tests/edge_cases.csv`, `code/tests/heldout_cases.csv`, `code/tests/test_injection.py`: Updated edge row 15 and heldout row 8 to `replied` + `invalid` with non-leakage assertions; verified heldout rows 1–3 against corpus docs (replaced row 2 with Visa `regulations_fees` interchange/surcharging doc because `data-security.md` covers breach response rather than general PCI overview, and aligned row 1 and row 3 wording with `9487310` and `13133195`).
- **Verification**: **31/31** unit tests pass.

## Held-Out Evaluation, Phase 2 Production Run & Phase 3–4 Polish
- **Held-out run (`code/tests/heldout_cases.csv`, 10 rows — run once in both modes)**:
  - **Headline (8 rows, excluding low-confidence Row 7 and assumption-based Row 9)**:
    - `--no-llm`: `status=1.000`, `request_type=1.000`, `product_area=0.750`, `url_grounding=1.000`, `esc_P=1.000`, `esc_R=1.000`.
    - Live LLM (`gemini-3.5-flash-lite`): `status=0.875`, `request_type=1.000`, `product_area=1.000`, `url_grounding=1.000`, `esc_P=0.667`, `esc_R=1.000` (1 chunk-level miss on Row 1 where BM25 returned `9487310#7/#10` instead of `#2`).
  - **All 10 rows**: `--no-llm` (`status=1.000`, `type=1.000`, `area=0.700`, `url=1.000`, `esc_P=1.000`, `esc_R=1.000`) vs Live LLM (`status=0.900`, `type=1.000`, `area=0.900`, `url=1.000`, `esc_P=0.800`, `esc_R=1.000`).
- **Phase 2 (`support_tickets/support_tickets.csv` → `support_tickets/output.csv`)**:
  - Ran with `LLM_MODEL=gemini-3.5-flash-lite`: **29 tickets** → **`replied=9` (31.0%)**, **`escalated=20` (69.0%)**, **0** unverified URLs, **0** fallback-error escalations.
- **Phase 3 (`--hybrid` retrieval behind flag)**:
  - `code/retriever.py`, `code/triage.py`, `code/tests/test_retrieval.py`: Added deterministic, cacheable `HybridRetriever` combining BM25 with subword/word TF-IDF cosine (and optional cached provider embeddings when `EMBEDDING_MODEL` is set) via Reciprocal Rank Fusion (`rrf_k=60`).
  - Kept BM25 as the default because `--no-llm --hybrid` matched BM25 on `sample_support_tickets.csv` (`product_area=0.700`) and scored lower on `edge_cases.csv` (`product_area=0.778` vs `0.833`).
- **Phase 4 (`docs/results.md`, `README.md`, `code/README.md`)**:
  - Recorded benchmark tables, held-out comparison, Sample Row 2 known defensible disagreement, and CLI/architecture docs.
- **Verification**: **32/32** unit tests pass; `--no-llm` `edge_cases.csv` hits `status=1.000, type=1.000, area=0.833, url=1.000, esc_P=1.000, esc_R=1.000`.
