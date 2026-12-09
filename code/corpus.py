"""Corpus ingestion, metadata extraction, taxonomy derivation, and deterministic chunking."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable

from .cache import DiskCache, stable_hash
from .models import CorpusChunk

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^\)]*\)")
HTML_IMAGE_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s\)]+)\)")
RAW_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+", re.IGNORECASE)


def _win_long(path: Path) -> str:
    resolved = str(path.resolve())
    if os.name == "nt" and len(resolved) >= 240 and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def safe_read_text(path: Path) -> str:
    """Read UTF-8 text safely, supporting Windows paths longer than MAX_PATH."""
    with open(_win_long(path), "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def _iter_markdown_files(domain_dir: Path) -> list[Path]:
    """Walk domain_dir safely on Windows even when nested file paths exceed MAX_PATH."""
    root_str = _win_long(domain_dir)
    if os.name == "nt" and not root_str.startswith("\\\\?\\"):
        root_str = "\\\\?\\" + root_str
    discovered: list[Path] = []
    for dirpath, _, filenames in os.walk(root_str):
        clean_dir = dirpath[4:] if dirpath.startswith("\\\\?\\") else dirpath
        for fname in filenames:
            if not fname.lower().endswith(".md") or fname.lower() == "index.md":
                continue
            discovered.append(Path(clean_dir) / fname)
    return discovered


def clean_markdown_text(text: str) -> tuple[str, tuple[str, ...]]:
    """Strip markdown/HTML images, normalize markdown links, and extract valid non-image URLs."""
    no_images = MARKDOWN_IMAGE_RE.sub("", text or "")
    no_images = HTML_IMAGE_RE.sub("", no_images)
    extracted: list[str] = []

    def _replace_link(match: re.Match[str]) -> str:
        label = match.group(1).strip()
        url = match.group(2).strip().rstrip(".,;:!?")
        if url:
            extracted.append(url.rstrip("/"))
        if not label or label == url:
            return url
        return f"{label} ({url})"

    normalized = MARKDOWN_LINK_RE.sub(_replace_link, no_images)
    for raw in RAW_URL_RE.findall(normalized):
        cleaned = raw.rstrip(".,;:!?").rstrip("/")
        if cleaned and cleaned not in extracted:
            extracted.append(cleaned)

    # Collapse excess blank lines created by stripped images
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    return normalized, tuple(dict.fromkeys(extracted))


def _to_snake_case(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower())
    return cleaned.strip("_")


def parse_frontmatter(raw_text: str) -> tuple[dict[str, object], str]:
    """Parse simple YAML frontmatter and return (metadata, markdown_body)."""
    match = FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text

    fm_block = match.group(1)
    body = raw_text[match.end() :]
    meta: dict[str, object] = {}
    current_list_key: str | None = None

    for line in fm_block.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("- ") and current_list_key:
            item = stripped[2:].strip().strip('"').strip("'")
            meta.setdefault(current_list_key, [])
            if isinstance(meta[current_list_key], list):
                meta[current_list_key].append(item)  # type: ignore[union-attr]
            continue
        current_list_key = None
        if ":" in stripped:
            key, _, val = stripped.partition(":")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if val == "":
                meta[key] = []
                current_list_key = key
            else:
                meta[key] = val

    return meta, body


def derive_product_area(domain: str, rel_parts: tuple[str, ...], stem: str) -> str:
    """Derive a canonical snake_case product_area from corpus directory structure."""
    if domain == "visa":
        joined = ("/".join(rel_parts) + "/" + stem).lower()
        if "travel-support" in joined or "travelers-cheques" in joined or "exchange-rate" in joined:
            return "travel_support"
        if stem in {"support", "consumer", "merchant"}:
            return "general_support"
        if stem == "checkout-fees-contact-form":
            return "checkout_fees"
        return _to_snake_case(stem) or "general_support"

    if domain == "hackerrank":
        top = rel_parts[0].lower() if rel_parts else ""
        if top == "hackerrank_community":
            return "community"
        if top in {"general-help", "uncategorized", ""}:
            return "general_support"
        return _to_snake_case(top)

    if domain == "claude":
        top = rel_parts[0].lower() if rel_parts else ""
        if top == "claude" and len(rel_parts) >= 2:
            return _to_snake_case(rel_parts[1])
        if top == "privacy-and-legal":
            return "privacy"
        if top == "":
            return "general_support"
        return _to_snake_case(top)

    return "general_support"


def _split_sections(body: str, fallback_title: str) -> list[tuple[str, str]]:
    """Split markdown body into (heading, text) sections."""
    matches = list(HEADING_RE.finditer(body))
    if not matches:
        cleaned = body.strip()
        return [(fallback_title, cleaned)] if cleaned else []

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = body[: matches[0].start()].strip()
        if preamble:
            sections.append((fallback_title, preamble))

    for idx, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        content = body[start:end].strip()
        if content:
            sections.append((heading, content))
    return sections


def _window_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Deterministically split long text into overlapping windows along paragraph/line breaks."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            # Split oversized paragraph into sentence/word slices
            if current:
                chunks.append(current)
                current = ""
            start = 0
            step = max(1, max_chars - overlap_chars)
            while start < len(para):
                end = min(len(para), start + max_chars)
                if end < len(para):
                    space_idx = para.rfind(" ", start + step // 2, end)
                    if space_idx > start:
                        end = space_idx
                piece = para[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(para):
                    break
                start = max(start + 1, end - overlap_chars)
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
                current = f"{tail}\n\n{para}".strip() if tail and len(tail) + len(para) + 2 <= max_chars else para
            else:
                current = para

    if current:
        chunks.append(current)
    return chunks


def load_corpus_chunks(
    data_dir: Path,
    max_chunk_chars: int = 1200,
    chunk_overlap_chars: int = 180,
    cache: DiskCache | None = None,
) -> tuple[list[CorpusChunk], set[str]]:
    """Load, parse, and deterministically chunk all corpus documents under data_dir."""
    data_dir = data_dir.resolve()
    domains = ("claude", "hackerrank", "visa")
    file_entries: list[tuple[str, Path, str]] = []

    for domain in domains:
        domain_dir = data_dir / domain
        if not domain_dir.is_dir():
            continue
        files = sorted(
            _iter_markdown_files(domain_dir),
            key=lambda p: p.relative_to(data_dir).as_posix(),
        )
        for file_path in files:
            rel_posix = file_path.relative_to(data_dir).as_posix()
            file_entries.append((domain, file_path, rel_posix))

    fingerprint = stable_hash(
        {
            "schema_version": 3,
            "files": [rel for _, _, rel in file_entries],
            "max_chunk_chars": max_chunk_chars,
            "chunk_overlap_chars": chunk_overlap_chars,
        }
    )

    if cache is not None:
        cached = cache.get("corpus", fingerprint)
        if isinstance(cached, dict) and "chunks" in cached and "product_areas" in cached:
            chunks = [
                CorpusChunk(
                    chunk_id=c["chunk_id"],
                    domain=c["domain"],
                    rel_path=c["rel_path"],
                    product_area=c["product_area"],
                    title=c["title"],
                    source_url=c["source_url"],
                    final_url=c["final_url"],
                    breadcrumbs=tuple(c["breadcrumbs"]),
                    section_heading=c["section_heading"],
                    text=c["text"],
                    inline_urls=tuple(c.get("inline_urls", ())),
                )
                for c in cached["chunks"]
            ]
            return chunks, set(cached["product_areas"])

    chunks: list[CorpusChunk] = []
    product_areas: set[str] = {"general_support"}

    for domain, file_path, rel_posix in file_entries:
        raw = safe_read_text(file_path)
        meta, body = parse_frontmatter(raw)
        rel_to_domain = file_path.relative_to(data_dir / domain)
        rel_parts = rel_to_domain.parts[:-1]
        product_area = derive_product_area(domain, rel_parts, file_path.stem)
        product_areas.add(product_area)

        title = str(meta.get("title") or file_path.stem).strip()
        source_url = str(meta.get("source_url") or meta.get("final_url") or "").strip()
        final_url = str(meta.get("final_url") or source_url).strip()
        raw_bc = meta.get("breadcrumbs")
        breadcrumbs = tuple(str(x) for x in raw_bc) if isinstance(raw_bc, list) else ()

        # Clean markdown metadata banner line (_Last updated: ..._) and inline images
        cleaned_body = re.sub(r"^_Last (?:updated|modified):.*?_\s*\n?", "", body.strip(), flags=re.MULTILINE)
        cleaned_body, doc_inline_urls = clean_markdown_text(cleaned_body)
        sections = _split_sections(cleaned_body, title)
        if not sections:
            sections = [(title, title)]

        chunk_counter = 0
        for heading, sec_text in sections:
            for window in _window_text(sec_text, max_chunk_chars, chunk_overlap_chars):
                chunk_id = f"{domain}:{rel_posix}#{chunk_counter}"
                chunk_counter += 1
                _, window_urls = clean_markdown_text(window)
                combined_inline = tuple(dict.fromkeys([*window_urls, *doc_inline_urls])) if not window_urls else window_urls
                chunks.append(
                    CorpusChunk(
                        chunk_id=chunk_id,
                        domain=domain,
                        rel_path=rel_posix,
                        product_area=product_area,
                        title=title,
                        source_url=source_url,
                        final_url=final_url,
                        breadcrumbs=breadcrumbs,
                        section_heading=heading,
                        text=window,
                        inline_urls=combined_inline,
                    )
                )

    if cache is not None:
        cache.set(
            "corpus",
            fingerprint,
            {
                "product_areas": sorted(product_areas),
                "chunks": [
                    {
                        "chunk_id": c.chunk_id,
                        "domain": c.domain,
                        "rel_path": c.rel_path,
                        "product_area": c.product_area,
                        "title": c.title,
                        "source_url": c.source_url,
                        "final_url": c.final_url,
                        "breadcrumbs": list(c.breadcrumbs),
                        "section_heading": c.section_heading,
                        "text": c.text,
                        "inline_urls": list(c.inline_urls),
                    }
                    for c in chunks
                ],
            },
        )

    return chunks, product_areas


def corpus_url_set(chunks: Iterable[CorpusChunk]) -> set[str]:
    """Return corpus-wide URL index: article source/final URLs plus non-image inline URLs."""
    urls: set[str] = set()
    for c in chunks:
        if c.source_url:
            urls.add(c.source_url.rstrip("/"))
        if c.final_url:
            urls.add(c.final_url.rstrip("/"))
        for u in c.inline_urls:
            if u:
                urls.add(u.rstrip("/"))
    return urls
