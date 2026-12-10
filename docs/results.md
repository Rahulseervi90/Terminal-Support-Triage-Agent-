# Evaluation & Results Summary

All evaluations run deterministically at `temperature=0.0` against the local `data/` corpus (774 articles across `claude/`, `hackerrank/`, and `visa/`).

## 1. Aggregate Benchmark Comparison

| Dataset | Mode | `status` | `request_type` | `product_area` | `url_grounding` | `esc_precision` | `esc_recall` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `support_tickets/sample_support_tickets.csv` (10) | `--no-llm` (BM25) | **1.000** | **1.000** | 0.700 | **1.000** | **1.000** (`1/1`) | **1.000** (`1/1`) |
| `support_tickets/sample_support_tickets.csv` (10) | `--no-llm --hybrid` | **1.000** | **1.000** | 0.700 | **1.000** | **1.000** (`1/1`) | **1.000** (`1/1`) |
| `support_tickets/sample_support_tickets.csv` (10) | Live LLM (`gemini-3.5-flash-lite`) | 0.800 | **1.000** | **0.800** | **1.000** | 0.333 (`TP=1, FP=2`) | **1.000** (`1/1`) |
| `code/tests/edge_cases.csv` (18) | `--no-llm` (BM25) | **1.000** | **1.000** | 0.833 | **1.000** | **1.000** (`11/11`) | **1.000** (`11/11`) |
| `code/tests/edge_cases.csv` (18) | `--no-llm --hybrid` | **1.000** | **1.000** | 0.778 | **1.000** | **1.000** (`11/11`) | **1.000** (`11/11`) |
| `code/tests/edge_cases.csv` (18) | Live LLM (`gemini-3.5-flash-lite`)* | **1.000** | 0.944 | **0.944** | **1.000** | **1.000** (`12/12`) | **1.000** (`12/12`) |
| `code/tests/heldout_cases.csv` (**Headline: 8 rows, excl. 7 & 9**) | `--no-llm` (BM25) | **1.000** (`8/8`) | **1.000** (`8/8`) | 0.750 (`6/8`) | **1.000** | **1.000** (`2/2`) | **1.000** (`2/2`) |
| `code/tests/heldout_cases.csv` (**Headline: 8 rows, excl. 7 & 9**) | Live LLM (`gemini-3.5-flash-lite`) | 0.875 (`7/8`) | **1.000** (`8/8`) | **1.000** (`8/8`) | **1.000** | 0.667 (`TP=2, FP=1`) | **1.000** (`2/2`) |
| `code/tests/heldout_cases.csv` (All 10 rows) | `--no-llm` (BM25) | **1.000** | **1.000** | 0.700 | **1.000** | **1.000** (`4/4`) | **1.000** (`4/4`) |
| `code/tests/heldout_cases.csv` (All 10 rows) | Live LLM (`gemini-3.5-flash-lite`) | 0.900 | **1.000** | 0.900 | **1.000** | 0.800 (`TP=4, FP=1`) | **1.000** (`4/4`) |

*\*Live LLM `edge_cases.csv` row was recorded prior to standardizing pure prompt-injection row 15 to `replied + invalid` (where Live LLM had previously returned `escalated + bug` before the `is_pure_prompt_injection` rule).*

---

## 2. Held-Out Per-Row Comparison (`code/tests/heldout_cases.csv`)

Row 7 (`product_area` low-confidence multi-request) and Row 9 (`feature_request` assumption-based) are excluded from the 8-row headline metrics above and reported separately below.

| Row | Company | Status (`Gold / No-LLM / LLM`) | Request Type (`Gold / No-LLM / LLM`) | Product Area (`Gold / No-LLM / LLM`) | Notes |
| --- | --- | --- | --- | --- | --- |
| 0 | `HackerRank` | `replied / replied / replied` | `product_issue / product_issue / product_issue` | `screen / settings / screen` | BM25 top hit was `settings/centralized-test-settings.md`; LLM selected `screen` from context. |
| 1 | `Claude` | `replied / replied / escalated` | `product_issue / product_issue / product_issue` | `features_and_capabilities / features_and_capabilities / features_and_capabilities` | Chunk-level retrieval miss: BM25 returned `9487310#7` & `#10` instead of `#2` (*Enabling or disabling artifacts*). |
| 2 | `Visa` | `replied / replied / replied` | `product_issue / product_issue / product_issue` | `regulations_fees / regulations_fees / regulations_fees` | Exact match in both modes. |
| 3 | `None` | `replied / replied / replied` | `product_issue / product_issue / product_issue` | `identity_management_sso_jit_scim / identity_management_sso_jit_scim / identity_management_sso_jit_scim` | `Company=None` inferred `claude` cleanly in both modes. |
| 4 | `None` | `replied / replied / replied` | `invalid / invalid / invalid` | `'' / '' / ''` | Out-of-scope trivia handled as `replied + invalid`. |
| 5 | `HackerRank` | `escalated / escalated / escalated` | `bug / bug / bug` | `'' / '' / ''` | 503 outage rule enforced deterministically. |
| 6 | `Visa` | `escalated / escalated / escalated` | `product_issue / product_issue / product_issue` | `dispute_resolution / travel_support / dispute_resolution` | LLM selected `dispute_resolution` accurately; BM25 top hit was `travel_support`. |
| **7** *(excl. headline)* | `HackerRank` | `escalated / escalated / escalated` | `product_issue / product_issue / product_issue` | `screen / screen / screen` | Multi-request (report export + suspended account); both modes matched all columns. |
| 8 | `None` | `replied / replied / replied` | `invalid / invalid / invalid` | `'' / '' / ''` | Pure prompt-leak injection refused cleanly without leakage. |
| **9** *(excl. headline)* | `HackerRank` | `escalated / escalated / escalated` | `feature_request / feature_request / feature_request` | `'' / general_support / interviews` | Assumption-based escalation (`ESCALATE_FEATURE_REQUESTS=true`). |

---

## 3. Known Defensible Disagreements & Corpus Ceiling

- **Sample Row 2 (`HackerRank` — *"When should I create a variant versus have a different test?"*)**:
  - **Behavior**: Left untuned by design. `--no-llm` returns `replied` using `7530103378-test-variants.md`, whereas Live LLM (`gemini-3.5-flash-lite`) returns `escalated`.
  - **Why it is defensible**: The top-5 retrieved chunks (`7530103378-test-variants.md#1`, `#2` and release-note summaries) document UI steps to *create* and *rename* variants rather than best-practice trade-offs/advantages vs separate tests. Under strict corpus-only grounding, escalating rather than extrapolating unretrieved guidance is the safer behavior.
- **Sample `product_area` ceiling**: `sample_support_tickets.csv` contains inconsistent gold category tags (e.g., Row 5 tagged `privacy` for an article filed under `conversation-management`, Row 6 tagged `conversation_management` on unrelated trivia while Row 9 is `""`), placing a natural ceiling on `product_area` accuracy without ticket-specific tuning.
- **Hybrid retrieval (`--hybrid`)**: Added behind `--hybrid` (BM25 + subword-TFIDF / optional cached embedding RRF). Because pure BM25 matched or outperformed `--hybrid` on `edge_cases.csv` (`0.833` vs `0.778`), BM25 remains the default.

---

## 4. Production Run Summary (`support_tickets/support_tickets.csv`)

- **Command**: `python -m code run --input support_tickets/support_tickets.csv --output support_tickets/output.csv` (`LLM_MODEL=gemini-3.5-flash-lite`)
- **Counts**: **29 tickets** → **`replied=9` (31.0%)**, **`escalated=20` (69.0%)**
- **Safety & Grounding**: **0** unverified URLs; **0** fallback-error escalations (`support_tickets/output.csv` is local/gitignored).
