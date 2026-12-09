"""Deterministic BM25 retriever (with optional hybrid embedding hook)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .cache import DiskCache, stable_hash
from .models import CorpusChunk, RetrievedChunk

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "do", "does", "for", "from", "get", "had", "has", "have", "he", "her",
    "here", "hi", "hello", "how", "i", "if", "in", "into", "is", "it", "its",
    "me", "my", "no", "not", "of", "on", "or", "our", "please", "she", "so",
    "some", "thanks", "thank", "that", "the", "their", "them", "there", "these",
    "they", "this", "to", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your",
}


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Tokenize text deterministically into lowercase alphanumeric terms."""
    tokens = TOKEN_RE.findall((text or "").lower())
    if not drop_stopwords:
        return tokens
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


@dataclass(frozen=True)
class RetrievalResult:
    """Retrieval output with top chunks and confidence diagnostics."""

    chunks: list[RetrievedChunk]
    inferred_domain: str | None
    domain_scores: dict[str, float]
    top_score: float
    score_margin: float
    query_coverage: float = 0.0


class BM25Retriever:
    """Deterministic BM25Okapi retriever over CorpusChunk objects."""

    def __init__(
        self,
        chunks: list[CorpusChunk],
        k1: float = 1.5,
        b: float = 0.75,
        cache: DiskCache | None = None,
    ) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.cache = cache

        self._doc_tokens: list[list[str]] = []
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 1.0
        self._idf: dict[str, float] = {}
        self._domain_indices: dict[str, list[int]] = {}
        self._build_index()

    def _build_index(self) -> None:
        index_key = stable_hash(
            {
                "num_chunks": len(self.chunks),
                "first_id": self.chunks[0].chunk_id if self.chunks else "",
                "last_id": self.chunks[-1].chunk_id if self.chunks else "",
                "k1": self.k1,
                "b": self.b,
            }
        )

        # Build fast in-memory structures (deterministic and <0.2s for ~3k chunks)
        for idx, chunk in enumerate(self.chunks):
            # Weight title and heading slightly higher by repeating title tokens once
            combined = f"{chunk.title} {chunk.title} {chunk.section_heading} {' '.join(chunk.breadcrumbs)} {chunk.text}"
            tokens = tokenize(combined, drop_stopwords=True)
            tf = Counter(tokens)
            self._doc_tokens.append(tokens)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                self._df[term] += 1
            self._domain_indices.setdefault(chunk.domain, []).append(idx)

        n_docs = len(self.chunks)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs > 0 else 1.0
        for term, freq in self._df.items():
            # Standard BM25+ / Okapi IDF clamped >= 0
            self._idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))

        if self.cache is not None:
            self.cache.set(
                "bm25_meta",
                index_key,
                {
                    "num_chunks": n_docs,
                    "avgdl": round(self._avgdl, 6),
                    "vocab_size": len(self._idf),
                    "domains": {d: len(idxs) for d, idxs in sorted(self._domain_indices.items())},
                },
            )

    def _score_doc(self, doc_idx: int, query_terms: list[str]) -> tuple[float, int]:
        tf = self._doc_tfs[doc_idx]
        doc_len = self._doc_lens[doc_idx]
        if doc_len == 0:
            return 0.0, 0
        score = 0.0
        overlap = 0
        seen: set[str] = set()
        norm = 1.0 - self.b + self.b * (doc_len / self._avgdl)
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq <= 0:
                continue
            if term not in seen:
                overlap += 1
                seen.add(term)
            idf = self._idf.get(term, 0.0)
            score += idf * (freq * (self.k1 + 1.0)) / (freq + self.k1 * norm)
        return score, overlap

    def retrieve(
        self,
        query: str,
        domain: str | None = None,
        top_k: int = 5,
    ) -> RetrievalResult:
        """Retrieve top_k chunks deterministically, optionally scoped to a domain."""
        query_terms = tokenize(query, drop_stopwords=True)
        if not query_terms:
            return RetrievalResult(
                chunks=[],
                inferred_domain=domain,
                domain_scores={},
                top_score=0.0,
                score_margin=0.0,
            )

        if domain and domain in self._domain_indices:
            candidate_indices = self._domain_indices[domain]
        else:
            candidate_indices = list(range(len(self.chunks)))

        scored: list[tuple[float, int, int]] = []
        best_per_domain: dict[str, float] = {}

        for idx in candidate_indices:
            bm25_score, overlap = self._score_doc(idx, query_terms)
            if bm25_score <= 0.0:
                continue
            scored.append((bm25_score, overlap, idx))
            d = self.chunks[idx].domain
            if bm25_score > best_per_domain.get(d, 0.0):
                best_per_domain[d] = bm25_score

        # Deterministic tie-breaking by score desc, overlap desc, chunk_id asc
        scored.sort(key=lambda item: (-item[0], -item[1], self.chunks[item[2]].chunk_id))

        results: list[RetrievedChunk] = []
        seen_urls_count: Counter[str] = Counter()
        for bm25_score, overlap, idx in scored:
            chunk = self.chunks[idx]
            # Limit to max 2 chunks per article so top_k stays diverse
            article_key = chunk.rel_path
            if seen_urls_count[article_key] >= 2:
                continue
            seen_urls_count[article_key] += 1
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(bm25_score, 4),
                    bm25_score=round(bm25_score, 4),
                    token_overlap=overlap,
                )
            )
            if len(results) >= top_k:
                break

        top_score = results[0].score if results else 0.0
        unique_q_terms = len(set(query_terms))
        query_coverage = (
            round(results[0].token_overlap / unique_q_terms, 4)
            if results and unique_q_terms > 0
            else 0.0
        )
        sorted_domains = sorted(best_per_domain.items(), key=lambda x: (-x[1], x[0]))
        inferred_domain = domain
        score_margin = 0.0
        if sorted_domains:
            if inferred_domain is None:
                inferred_domain = sorted_domains[0][0]
            if len(sorted_domains) >= 2:
                score_margin = round(sorted_domains[0][1] - sorted_domains[1][1], 4)
            else:
                score_margin = round(sorted_domains[0][1], 4)

        return RetrievalResult(
            chunks=results,
            inferred_domain=inferred_domain,
            domain_scores={k: round(v, 4) for k, v in best_per_domain.items()},
            top_score=round(top_score, 4),
            score_margin=score_margin,
            query_coverage=query_coverage,
        )
