# Support Triage Agent (`code/`)

Terminal-based multi-domain support triage agent for **HackerRank**, **Claude**, and **Visa** support tickets, grounded strictly in the local `data/` corpus.

## Setup

Requires **Python 3.11+** (uses only the Python standard library; no third-party installs required).

1. Copy `.env.example` to `.env` if you want to enable LLM synthesis:
   - `LLM_PROVIDER` (`gemini` default, `openai`, or `anthropic`)
   - `LLM_MODEL` (e.g. `gemini-3.5-flash-lite`)
   - `API_KEY` (read from environment variables only; never committed)
2. Without an `API_KEY` (or with `--no-llm`), the agent runs the deterministic rule-based offline baseline.

## Usage

Run triage on a tickets CSV:

```bash
python -m code run --input support_tickets/support_tickets.csv --output support_tickets/output.csv
```

Force the deterministic offline baseline or hybrid RRF retrieval:

```bash
python -m code run --input support_tickets/support_tickets.csv --output support_tickets/output.csv --no-llm
python -m code run --input support_tickets/support_tickets.csv --output support_tickets/output.csv --hybrid
```

Compatibility entrypoint:

```bash
python code/main.py run --input support_tickets/support_tickets.csv --output support_tickets/output.csv --no-llm
```

Per-ticket debug traces (retrieved chunks, scores, risk-gate output, final decision) are written to `debug/` (gitignored).

## Evaluation & Tests

Run evaluation on labeled CSVs:

```bash
python -m code.eval --gold support_tickets/sample_support_tickets.csv --run --no-llm
python -m code.eval --gold code/tests/edge_cases.csv --run --no-llm
```

Run the unit test suite:

```bash
python -m unittest discover -s code/tests -v
```
