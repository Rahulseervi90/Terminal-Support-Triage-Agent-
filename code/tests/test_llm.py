"""Unit tests for LLM client backoff, caching, and API-key redaction."""

from __future__ import annotations

import io
import json
import random
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from code.cache import DiskCache
from code.config import TriageConfig
from code.llm import LLMClient, redact_api_key


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestLLMClient(unittest.TestCase):
    """Verify 429/503 exponential backoff, disk caching, and secret redaction."""

    def _make_config(self, tmp_dir: Path) -> TriageConfig:
        cfg = TriageConfig.from_env(repo_root=tmp_dir, no_llm=False)
        object.__setattr__(cfg, "api_key", "super-secret-test-key-12345")
        object.__setattr__(cfg, "no_llm", False)
        return cfg

    def test_retries_429_and_503_with_exponential_backoff_and_jitter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(Path(tmp))
            sleeps: list[float] = []
            client = LLMClient(
                cfg,
                cache=DiskCache(Path(tmp) / "cache"),
                max_http_retries=3,
                base_backoff_s=0.5,
                sleep_fn=sleeps.append,
                rng=random.Random(42),
            )
            err_429 = urllib.error.HTTPError(
                "https://example.com", 429, "Too Many Requests", {}, io.BytesIO(b"rate limit")
            )
            err_503 = urllib.error.HTTPError(
                "https://example.com", 503, "Unavailable", {}, io.BytesIO(b"busy")
            )
            ok_resp = _FakeHTTPResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "status": "replied",
                                                "request_type": "product_issue",
                                                "product_area": "screen",
                                                "response": "Grounded reply.",
                                                "justification": "Test.",
                                                "cited_chunk_ids": [],
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }
            )
            with patch("urllib.request.urlopen", side_effect=[err_429, err_503, ok_resp]):
                out = client.complete_json("test prompt")
            self.assertEqual(out["status"], "replied")
            self.assertEqual(len(sleeps), 2)
            # Attempt 0: ~0.5 + jitter [0, 0.5], Attempt 1: ~1.0 + jitter [0, 0.5]
            self.assertGreaterEqual(sleeps[0], 0.5)
            self.assertLessEqual(sleeps[0], 1.0)
            self.assertGreaterEqual(sleeps[1], 1.0)
            self.assertLessEqual(sleeps[1], 1.5)

    def test_caches_response_by_input_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(Path(tmp))
            cache = DiskCache(Path(tmp) / "cache")
            client = LLMClient(cfg, cache=cache)
            ok_resp = _FakeHTTPResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": '{"status": "replied", "cited_chunk_ids": []}'}]
                            }
                        }
                    ]
                }
            )
            with patch("urllib.request.urlopen", return_value=ok_resp) as mock_open:
                first = client.complete_json("identical prompt")
                second = client.complete_json("identical prompt")
            self.assertEqual(first, second)
            self.assertEqual(mock_open.call_count, 1)
            self.assertEqual(client.stats.http_calls, 1)
            self.assertEqual(client.stats.cache_hits, 1)

    def test_error_messages_never_include_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(Path(tmp))
            client = LLMClient(cfg, max_http_retries=0)
            secret = cfg.api_key
            err = urllib.error.HTTPError(
                f"https://example.com?key={secret}",
                400,
                "Bad Request",
                {},
                io.BytesIO(f"Invalid key {secret}".encode("utf-8")),
            )
            with patch("urllib.request.urlopen", side_effect=err):
                with self.assertRaises(RuntimeError) as ctx:
                    client.complete_json("prompt")
            self.assertNotIn(secret, str(ctx.exception))
            self.assertNotIn(secret, redact_api_key(f"https://x?key={secret}", secret))


if __name__ == "__main__":
    unittest.main()
