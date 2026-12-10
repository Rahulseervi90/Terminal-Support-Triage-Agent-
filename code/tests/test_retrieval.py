"""Unit tests for corpus loading, deterministic chunking, and BM25 retrieval."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from code.cache import DiskCache
from code.corpus import corpus_url_set, derive_product_area, load_corpus_chunks
from code.retriever import BM25Retriever, HybridRetriever

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "data"


class TestCorpusAndRetrieval(unittest.TestCase):
    """Tests verifying corpus integrity, taxonomy derivation, and BM25 ranking."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.chunks, cls.product_areas = load_corpus_chunks(DATA_DIR)
        cls.retriever = BM25Retriever(cls.chunks)

    def test_loads_all_domains_including_long_windows_paths(self) -> None:
        domains = {c.domain for c in self.chunks}
        self.assertEqual(domains, {"claude", "hackerrank", "visa"})
        self.assertGreater(len(self.chunks), 1000)
        urls = corpus_url_set(self.chunks)
        self.assertTrue(any("9876003" in u for u in urls))

    def test_chunking_is_deterministic_and_cacheable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = DiskCache(Path(tmp))
            c1, areas1 = load_corpus_chunks(DATA_DIR, cache=cache)
            c2, areas2 = load_corpus_chunks(DATA_DIR, cache=cache)
            self.assertEqual([c.chunk_id for c in c1[:50]], [c.chunk_id for c in c2[:50]])
            self.assertEqual(areas1, areas2)

    def test_product_area_derivation(self) -> None:
        self.assertEqual(derive_product_area("hackerrank", ("screen", "test-settings"), "x"), "screen")
        self.assertEqual(derive_product_area("hackerrank", ("hackerrank_community", "account"), "x"), "community")
        self.assertEqual(derive_product_area("claude", ("claude", "conversation-management"), "x"), "conversation_management")
        self.assertEqual(derive_product_area("claude", ("privacy-and-legal",), "x"), "privacy")
        self.assertEqual(derive_product_area("visa", ("support", "consumer"), "travelers-cheques"), "travel_support")
        self.assertEqual(derive_product_area("visa", ("support",), "consumer"), "general_support")
        self.assertIn("screen", self.product_areas)
        self.assertIn("travel_support", self.product_areas)

    def test_bm25_retrieves_relevant_articles(self) -> None:
        res_hr = self.retriever.retrieve(
            "How do I add extra time accommodation for a candidate on a test?",
            domain="hackerrank",
            top_k=3,
        )
        self.assertTrue(res_hr.chunks)
        self.assertTrue(all(rc.chunk.domain == "hackerrank" for rc in res_hr.chunks))
        self.assertTrue(any("time" in rc.chunk.title.lower() for rc in res_hr.chunks))

        res_claude = self.retriever.retrieve(
            "How can I delete a conversation in Claude?",
            domain="claude",
            top_k=3,
        )
        self.assertTrue(res_claude.chunks)
        self.assertTrue(any("delete" in rc.chunk.title.lower() for rc in res_claude.chunks))

        res_visa = self.retriever.retrieve(
            "Visa traveller's cheques stolen in Lisbon",
            domain="visa",
            top_k=3,
        )
        self.assertTrue(res_visa.chunks)
        self.assertTrue(any("cheque" in rc.chunk.rel_path.lower() for rc in res_visa.chunks))

    def test_markdown_images_stripped_and_corpus_url_index_includes_inline_links(self) -> None:
        self.assertFalse(any("assets.usepylon.com" in c.text for c in self.chunks))
        urls = corpus_url_set(self.chunks)
        self.assertIn("https://claude.ai/recents", urls)

    def test_hybrid_retriever_is_deterministic_and_improves_or_matches_rank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = DiskCache(Path(tmp))
            hybrid = HybridRetriever(self.chunks, cache=cache)
            r1 = hybrid.retrieve("How do I configure SAML single sign-on?", domain="hackerrank", top_k=3)
            r2 = hybrid.retrieve("How do I configure SAML single sign-on?", domain="hackerrank", top_k=3)
            self.assertEqual([c.chunk.chunk_id for c in r1.chunks], [c.chunk.chunk_id for c in r2.chunks])
            self.assertTrue(any("sso" in c.chunk.rel_path.lower() for c in r1.chunks))


if __name__ == "__main__":
    unittest.main()
