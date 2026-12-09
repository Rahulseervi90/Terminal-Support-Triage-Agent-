"""Deterministic UTF-8 JSON disk cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def stable_hash(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest for JSON-serializable data."""
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class DiskCache:
    """Simple namespace-partitioned UTF-8 JSON cache stored under .cache/."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir

    def _path(self, namespace: str, key: str) -> Path:
        return self.cache_dir / namespace / f"{key}.json"

    def get(self, namespace: str, key: str) -> Any | None:
        """Return cached JSON payload or None on miss/corrupt entry."""
        target = self._path(namespace, key)
        if not target.is_file():
            return None
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, namespace: str, key: str, value: Any) -> Path:
        """Persist JSON payload deterministically with UTF-8 encoding."""
        target = self._path(namespace, key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target
