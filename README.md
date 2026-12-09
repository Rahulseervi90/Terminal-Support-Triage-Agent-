# Terminal Support Triage Agent

A terminal-based multi-domain support triage agent built with Python 3.11+ that classifies, retrieves documentation for, and safely triages support tickets across **HackerRank**, **Claude**, and **Visa** using only the local support corpus in `data/`.

## Overview

For each support ticket (`Issue`, `Subject`, `Company`), the agent:
1. **Assesses safety & risk**: detects prompt-injection attempts, outages/critical bugs, fraud/billing disputes, account access lockouts, assessment integrity issues, legal/security matters, and multi-request tickets.
2. **Infers domain** (when `Company` is `None`): combines explicit domain signals and cross-domain retrieval confidence margins.
3. **Retrieves corpus evidence**: deterministic BM25 over chunked markdown articles (`data/`) with source URL and `product_area` metadata derived from the corpus structure.
4. **Generates & validates structured output**: either via a provider-agnostic LLM wrapper (`LLM_PROVIDER`, `LLM_MODEL`, `API_KEY`, `temperature=0`) or the deterministic `--no-llm` rule-based fallback. Every prediction is schema-validated (enums, taxonomy, and URL provenance against retrieved chunks), with one retry on validation failure and safe escalation fallback.

## Repository Layout

```text
.
├── code/
│   ├── __init__.py
│   ├── __main__.py        # `python -m code ...` entrypoint
│   ├── main.py            # Compatibility script entrypoint (`python code/main.py ...`)
│   ├── cli.py             # CLI runner
│   ├── config.py          # Env vars & configurable escalation thresholds
│   ├── models.py          # Enums, dataclasses, schema & URL-grounding validator
│   ├── cache.py           # Deterministic UTF-8 JSON disk cache
│   ├── corpus.py          # Markdown/frontmatter loader, chunker, product_area taxonomy
│   ├── retriever.py       # Deterministic BM25 retriever
│   ├── safety.py          # Untrusted-input delimiting, risk gates, domain inference
│   ├── llm.py             # Provider-agnostic LLM wrapper + offline rule-based fallback
│   ├── triage.py          # End-to-end orchestrator + per-ticket debug traces
│   ├── eval.py            # Evaluation script (per-column accuracy, escalation P/R, mismatches)
│   ├── README.md          # Module-level usage notes
│   └── tests/             # Unit tests & tests/edge_cases.csv
├── data/                  # Local support corpus (claude/, hackerrank/, visa/)
├── support_tickets/       # Input tickets, labeled smoke-test CSV, and output CSV
├── problem_statement.md   # Problem specification and I/O schema
├── .env.example           # Example environment configuration
└── requirements.txt
```

## Quickstart

Requires **Python 3.11+** (core pipeline uses only the Python standard library).

1. **Obtain the support corpus & ticket CSVs** (third-party data is excluded from git):
   Clone the starter dataset repository into a temporary folder and copy `data/` and `support_tickets/` into this repository root (on Windows, enable Git long paths if needed):
   ```powershell
   git clone -c core.longpaths=true https://github.com/interviewstreet/hackerrank-orchestrate-may26.git _starter_data
   Copy-Item -Recurse _starter_data\data .\data
   Copy-Item -Recurse _starter_data\support_tickets .\support_tickets
   Remove-Item -Recurse -Force _starter_data
   ```
2. **Optional LLM setup**: copy `.env.example` to `.env` and set `LLM_PROVIDER` (`gemini`, `openai`, or `anthropic`), `LLM_MODEL`, and `API_KEY`.
3. **Run the offline deterministic pipeline**:
   ```bash
   python -m code run --input support_tickets/support_tickets.csv --output support_tickets/output.csv --no-llm
   ```
4. **Run evaluation & unit tests**:
   ```bash
   python -m code.eval --gold support_tickets/sample_support_tickets.csv --run --no-llm
   python -m code.eval --gold code/tests/edge_cases.csv --run --no-llm
   python -m unittest discover -s code/tests -v
   ```

## Attribution & License

- **Credit**: Problem specification (`problem_statement.md`) and starter support corpus / ticket dataset schema are adapted from [interviewstreet/hackerrank-orchestrate-may26](https://github.com/interviewstreet/hackerrank-orchestrate-may26).
- **License**: All original code, tests, and documentation in this repository are licensed under the [MIT License](./LICENSE). The third-party support articles (`data/`) and ticket CSVs (`support_tickets/`) are not redistributed in this repository.

## Design Assumptions

- **`feature_request` routing**: `problem_statement.md` lists `feature_request` as an allowed `request_type` and instructs agents to *"escalate high-risk, sensitive, or unsupported cases when appropriate"*, without specifying a per-type rule for feature requests. Because the support corpus documents existing capabilities rather than product roadmaps, feature requests escalate by default (`ESCALATE_FEATURE_REQUESTS=true` in `EscalationThresholds`) and never promise that a feature exists or will ship.
- **`product_area` blankness**: `product_area` is left blank (`""`) when no domain/category is confidently established (`invalid` tickets, unresolved `Company=None`, or low-confidence retrieval), and populated when both domain and category are clearly matched.


