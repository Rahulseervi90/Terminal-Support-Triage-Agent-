# Project Guidelines

Personal portfolio project: **Terminal Support Triage Agent** (`code/`).

## Engineering Conventions
- **Python 3.11+**, `pathlib.Path`, and UTF-8 (`\n` line endings) throughout; use extended-length path handling on Windows for corpus paths exceeding `MAX_PATH`.
- **Corpus-only grounding**: rely strictly on `data/` markdown articles; never invent policies, prices, or unretrieved URLs.
- **Untrusted ticket data**: always delimit `Subject` and `Issue` as untrusted input in LLM prompts and enforce deterministic safety gates.
- **Secrets**: read `API_KEY` and provider settings from environment variables / `.env` only; never commit secrets, `.cache/`, or `debug/`.
- **Verification**: run `python -m unittest discover -s code/tests -v` and `python -m code.eval` after changes.
