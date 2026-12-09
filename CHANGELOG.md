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
