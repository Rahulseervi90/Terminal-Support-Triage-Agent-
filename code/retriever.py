"""Deterministic BM25 and optional cached hybrid (RRF) retrievers."""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Any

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


def _char_word_ngrams(text: str) -> Counter[str]:
    """Build deterministic word + character 3-5-gram features for lexical-semantic vector similarity."""
    cleaned = re.sub(r"\s+", " ", (text or "").lower()).strip()
    feats: Counter[str] = Counter()
    words = tokenize(cleaned, drop_stopwords=True)
    for w in words:
        feats[f"w:{w}"] += 1.0
        padded = f"<{w}>"
        for n in (3, 4, 5):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    feats[f"c:{padded[i:i+n]}"] += 0.35
    for i in range(len(words) - 1):
        feats[f"b:{words[i]}_{words[i+1]}"] += 1.25
    return feats


def _cosine_sparse(a: dict[str, float], norm_a: float, b: dict[str, float], norm_b: float) -> float:
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(val * b.get(k, 0.0) for k, val in a.items())
    return dot / (norm_a * norm_b)


def _cosine_dense(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


class HybridRetriever:
    """Combines BM25Retriever with cached embedding/subword-vector similarity via Reciprocal Rank Fusion."""

    def __init__(
        self,
        chunks: list[CorpusChunk],
        cache: DiskCache | None = None,
        api_key: str = "",
        embedding_provider: str = "gemini",
        embedding_model: str = "",
        rrf_k: int = 60,
    ) -> None:
        self.chunks = chunks
        self.bm25 = BM25Retriever(chunks, cache=cache)
        self.cache = cache
        self.api_key = api_key
        self.embedding_provider = embedding_provider.lower()
        self.embedding_model = embedding_model.strip()
        self.rrf_k = rrf_k

        self._vec_weights: list[dict[str, float]] = []
        self._vec_norms: list[float] = []
        self._idf_vec: dict[str, float] = {}
        self._dense_vectors: list[list[float]] | None = None
        self._build_vector_index()

    def _build_vector_index(self) -> None:
        raw_feats: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for c in self.chunks:
            txt = f"{c.title} {c.section_heading} {' '.join(c.breadcrumbs)} {c.text}"
            feats = _char_word_ngrams(txt)
            raw_feats.append(feats)
            for term in feats:
                df[term] += 1

        n_docs = max(1, len(self.chunks))
        self._idf_vec = {
            term: math.log(1.0 + n_docs / (1.0 + freq))
            for term, freq in df.items()
        }
        for feats in raw_feats:
            weighted = {
                t: (1.0 + math.log(val)) * self._idf_vec.get(t, 1.0)
                for t, val in feats.items()
            }
            norm = math.sqrt(sum(v * v for v in weighted.values()))
            self._vec_weights.append(weighted)
            self._vec_norms.append(norm)

        if self.cache is not None:
            vec_key = stable_hash(
                {
                    "num_chunks": len(self.chunks),
                    "first_id": self.chunks[0].chunk_id if self.chunks else "",
                    "vocab": len(self._idf_vec),
                    "mode": "subword_tfidf_v1",
                }
            )
            self.cache.set(
                "embeddings",
                vec_key,
                {"num_chunks": len(self.chunks), "vocab_size": len(self._idf_vec)},
            )

        if self.embedding_model and self.api_key:
            self._load_or_compute_dense_embeddings()

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Fetch deterministic embeddings from provider REST API (only when EMBEDDING_MODEL is set)."""
        if self.embedding_provider == "gemini":
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.embedding_model}:batchEmbedContents"
            )
            requests_body = [
                {"model": f"models/{self.embedding_model}", "content": {"parts": [{"text": t[:2000]}]}}
                for t in texts
            ]
            body = json.dumps({"requests": requests_body}).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return [list(e["values"]) for e in data["embeddings"]]
        raise ValueError(f"Unsupported embedding provider: {self.embedding_provider!r}")

    def _load_or_compute_dense_embeddings(self) -> None:
        key = stable_hash(
            {
                "provider": self.embedding_provider,
                "model": self.embedding_model,
                "ids": [c.chunk_id for c in self.chunks],
            }
        )
        if self.cache is not None:
            cached = self.cache.get("embeddings", key)
            if isinstance(cached, dict) and isinstance(cached.get("vectors"), list):
                self._dense_vectors = cached["vectors"]
                return
        try:
            vectors: list[list[float]] = []
            batch_size = 100
            for start in range(0, len(self.chunks), batch_size):
                batch = [
                    f"{c.title} | {c.section_heading}\n{c.text}"
                    for c in self.chunks[start : start + batch_size]
                ]
                vectors.extend(self._embed_texts(batch))
            self._dense_vectors = vectors
            if self.cache is not None:
                self.cache.set("embeddings", key, {"vectors": vectors})
        except (urllib.error.URLError, urllib.error.HTTPError, RuntimeError, ValueError):
            # Gracefully fall back to cached local subword vector similarity
            self._dense_vectors = None

    def retrieve(
        self,
        query: str,
        domain: str | None = None,
        top_k: int = 5,
    ) -> RetrievalResult:
        """Fuse BM25 and vector rankings via RRF while keeping BM25 confidence scales."""
        query_terms = tokenize(query, drop_stopwords=True)
        if not query_terms:
            return RetrievalResult(
                chunks=[],
                inferred_domain=domain,
                domain_scores={},
                top_score=0.0,
                score_margin=0.0,
                query_coverage=0.0,
            )

        bm25_pool = self.bm25.retrieve(query=query, domain=domain, top_k=max(25, top_k * 5))
        if domain and domain in self.bm25._domain_indices:
            candidate_indices = self.bm25._domain_indices[domain]
        else:
            candidate_indices = list(range(len(self.chunks)))

        # Compute vector similarity over candidates
        vec_scores: dict[int, float] = {}
        if self._dense_vectors is not None:
            try:
                q_vec = self._embed_texts([query])[0]
                for idx in candidate_indices:
                    vec_scores[idx] = _cosine_dense(q_vec, self._dense_vectors[idx])
            except Exception:  # noqa: BLE001
                vec_scores = {}

        if not vec_scores:
            q_feats = _char_word_ngrams(query)
            q_weighted = {
                t: (1.0 + math.log(v)) * self._idf_vec.get(t, 1.0)
                for t, v in q_feats.items()
                if t in self._idf_vec
            }
            q_norm = math.sqrt(sum(v * v for v in q_weighted.values()))
            for idx in candidate_indices:
                sim = _cosine_sparse(q_weighted, q_norm, self._vec_weights[idx], self._vec_norms[idx])
                if sim > 0.0:
                    vec_scores[idx] = sim

        # Build BM25 ranks across all positive candidates
        bm25_ranked_indices: list[tuple[float, int, int]] = []
        best_per_domain: dict[str, float] = {}
        for idx in candidate_indices:
            b_score, overlap = self.bm25._score_doc(idx, query_terms)
            if b_score > 0.0:
                bm25_ranked_indices.append((b_score, overlap, idx))
                d = self.chunks[idx].domain
                if b_score > best_per_domain.get(d, 0.0):
                    best_per_domain[d] = b_score

        bm25_ranked_indices.sort(key=lambda x: (-x[0], -x[1], self.chunks[x[2]].chunk_id))
        bm25_rank_map = {idx: rank for rank, (_, _, idx) in enumerate(bm25_ranked_indices, start=1)}
        bm25_score_map = {idx: (b_score, overlap) for b_score, overlap, idx in bm25_ranked_indices}

        vec_ranked = sorted(vec_scores.items(), key=lambda x: (-x[1], self.chunks[x[0]].chunk_id))
        vec_rank_map = {idx: rank for rank, (idx, _) in enumerate(vec_ranked[:100], start=1)}

        candidate_set = set(bm25_rank_map) | set(vec_rank_map)
        fused: list[tuple[float, float, int, int]] = []
        for idx in candidate_set:
            rrf = 0.0
            if idx in bm25_rank_map:
                rrf += 1.0 / (self.rrf_k + bm25_rank_map[idx])
            if idx in vec_rank_map:
                rrf += 1.0 / (self.rrf_k + vec_rank_map[idx])
            b_score, overlap = bm25_score_map.get(idx, (0.0, 0))
            fused.append((rrf, b_score, overlap, idx))

        fused.sort(key=lambda x: (-x[0], -x[1], self.chunks[x[3]].chunk_id))

        results: list[RetrievedChunk] = []
        seen_articles: Counter[str] = Counter()
        for rrf, b_score, overlap, idx in fused:
            chunk = self.chunks[idx]
            if seen_articles[chunk.rel_path] >= 2:
                continue
            seen_articles[chunk.rel_path] += 1
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(b_score if b_score > 0 else rrf * 100.0, 4),
                    bm25_score=round(b_score, 4),
                    token_overlap=overlap,
                )
            )
            if len(results) >= top_k:
                break

        top_score = bm25_pool.top_score if bm25_pool.chunks else (results[0].score if results else 0.0)
        unique_q = len(set(query_terms))
        top_overlap = results[0].token_overlap if results else 0
        query_coverage = round(top_overlap / unique_q, 4) if unique_q > 0 else 0.0

        return RetrievalResult(
            chunks=results,
            inferred_domain=bm25_pool.inferred_domain,
            domain_scores=bm25_pool.domain_scores,
            top_score=round(top_score, 4),
            score_margin=bm25_pool.score_margin,
            query_coverage=query_coverage,
        )
