# Terminal Support Triage Agent

A terminal-based multi-domain support triage agent built with Python 3.11+ that classifies, retrieves documentation for, and safely triages support tickets across **HackerRank**, **Claude**, and **Visa** using only the local support corpus in `data/`.

## Overview

For each support ticket (`Issue`, `Subject`, `Company`), the agent:
1. **Assesses safety & risk**: detects pure prompt-injection probes (refused safely as `replied + invalid`), outages/`5xx` bugs (`escalated + bug`), active fraud/billing disputes, account access lockouts/compromise, assessment integrity issues, legal/security matters, and multi-request tickets (answering grounded parts while escalating the whole ticket).
2. **Infers domain** (when `Company` is `None`): combines explicit domain mentions and score-distribution retrieval margins (`min_domain_inference_score=18.0`, `min_domain_margin=5.0`).
3. **Retrieves corpus evidence**: deterministic BM25 (default) or `--hybrid` (BM25 + cached vector/embedding Reciprocal Rank Fusion) over chunked markdown articles (`data/`) with `source_url` and corpus-derived `product_area` metadata.
4. **Generates & validates structured output**: either via a provider-agnostic LLM wrapper (`LLM_PROVIDER`, `LLM_MODEL`, `API_KEY`, `temperature=0`, 429/503 exponential backoff, `cited_chunk_ids` → `source_url` mapping) or the deterministic `--no-llm` rule-based fallback. Every prediction passes enum, taxonomy, URL-provenance, and monotonic escalation invariants (with one retry on validation failure, then safe escalation fallback).

See [docs/results.md](./docs/results.md) for benchmark tables across `sample_support_tickets.csv`, `edge_cases.csv`, and `heldout_cases.csv`, and [CHANGELOG.md](./CHANGELOG.md) for the full iteration history.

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
│   ├── retriever.py       # Deterministic BM25 + optional `--hybrid` RRF retriever
│   ├── safety.py          # Untrusted-input delimiting, risk gates, domain inference
│   ├── llm.py             # Provider-agnostic LLM wrapper + offline rule-based fallback
│   ├── triage.py          # End-to-end orchestrator + per-ticket debug traces
│   ├── eval.py            # Evaluation script (per-column accuracy, escalation P/R, mismatches)
│   ├── README.md          # Module-level usage notes
│   └── tests/             # Unit tests, edge_cases.csv, and heldout_cases.csv
├── docs/
│   └── results.md         # Benchmark tables, held-out comparison, and known disagreements
├── data/                  # Local support corpus (gitignored; fetch instructions below)
├── support_tickets/       # Input/sample/output CSVs (gitignored; fetch instructions below)
├── problem_statement.md   # Problem specification and I/O schema
├── CHANGELOG.md           # Iteration log with metric deltas
├── LICENSE                # MIT License (code only; third-party data excluded)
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


