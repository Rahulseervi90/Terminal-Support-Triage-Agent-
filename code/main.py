"""Compatibility script entrypoint (`python code/main.py ...`)."""

import sys
from pathlib import Path

# Ensure repo root is on sys.path when invoked directly as `python code/main.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from code.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
