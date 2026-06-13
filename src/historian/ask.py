"""Assemble documentation context and answer questions with the LLM."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from historian.ai import HISTORIAN_SYSTEM, _complete

# Keyword overlap ranking keeps prompts small without a vector DB.
# Embeddings / semantic retrieval are a future upgrade.
DEFAULT_ASK_CONTEXT_CHAR_BUDGET = 24_000
NOT_COVERED_PHRASE = "not covered in the docs — try running read on a wider range"
_TOKEN_PATTERN = re.compile(r"[a-z0-9]{3,}")


@dataclass(frozen=True)
class ContextChunk:
    source: str
    text: str

    @property
    def size(self) -> int:
        return len(self.source) + len(self.text) + 32


def _question_tokens(question: str) -> set[str]:
    return set(_TOKEN_PATTERN.findall(question.lower()))


def score_chunk(question: str, chunk: ContextChunk) -> int:
    tokens = _question_tokens(question)
    if not tokens:
        return 0
    haystack = f"{chunk.source} {chunk.text}".lower()
    return sum(1 for token in tokens if token in haystack)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def _cache_summary_lines(cache_dir: Path) -> list[ContextChunk]:
    if not cache_dir.is_dir():
        return []

    chunks: list[ContextChunk] = []
    for cache_file in sorted(cache_dir.glob("*.json")):
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue

        sha = str(data.get("sha", cache_file.stem))
        short_sha = sha[:7]
        headline = str(data.get("headline", "")).strip()
        meaning = str(data.get("meaning", "")).strip()
        if not headline and not meaning:
            continue

        line = f"`{short_sha}` {headline}"
        if meaning:
            line = f"{line}. {meaning}"
        chunks.append(ContextChunk(source=f"cache:{short_sha}", text=line))
    return chunks


def collect_context_chunks(
    repo: Path,
    *,
    fdd_path: Path | None = None,
) -> list[ContextChunk]:
    """Gather documentation and cached commit summaries for Q&A."""
    docs_dir = repo / "docs"
    chunks: list[ContextChunk] = []

    fdd = fdd_path or docs_dir / "FDD.md"
    if fdd.is_file():
        chunks.append(ContextChunk(source=str(fdd.relative_to(repo)), text=_read_text(fdd)))

    modules_dir = docs_dir / "modules"
    if modules_dir.is_dir():
        for module_path in sorted(modules_dir.glob("*.md")):
            rel = module_path.relative_to(repo)
            chunks.append(ContextChunk(source=str(rel), text=_read_text(module_path)))

    chapters_dir = docs_dir / "chapters"
    if chapters_dir.is_dir():
        chapter_paths = sorted(
            chapters_dir.glob("*.md"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )[:3]
        for chapter_path in chapter_paths:
            rel = chapter_path.relative_to(repo)
            chunks.append(ContextChunk(source=str(rel), text=_read_text(chapter_path)))

    chunks.extend(_cache_summary_lines(repo / ".historian-cache"))
    return chunks


def trim_context_to_budget(
    chunks: list[ContextChunk],
    question: str,
    budget: int,
) -> list[ContextChunk]:
    """Keep the highest-scoring chunks when context exceeds the budget."""
    if budget <= 0:
        return []

    total = sum(chunk.size for chunk in chunks)
    if total <= budget:
        return list(chunks)

    ranked = sorted(
        chunks,
        key=lambda chunk: (score_chunk(question, chunk), -chunk.size),
        reverse=True,
    )
    kept: list[ContextChunk] = []
    used = 0
    for chunk in ranked:
        if used + chunk.size <= budget:
            kept.append(chunk)
            used += chunk.size
    return kept


def assemble_context_markdown(chunks: list[ContextChunk]) -> str:
    if not chunks:
        return "(no documentation context available)"
    parts = [f"### Source: {chunk.source}\n\n{chunk.text}" for chunk in chunks]
    return "\n\n".join(parts)


def _ask_prompt(question: str, context_md: str) -> str:
    return (
        "Answer the user's question using ONLY the documentation context below.\n"
        "Rules:\n"
        "- Cite commit short-SHAs inline with backticks when referencing cached commits.\n"
        "- Cite doc filenames inline when referencing documentation sections "
        "(for example docs/modules/src_historian.md).\n"
        "- When the context includes module docs or cached commits, cite at least one "
        "docs/modules/*.md file and one commit short-SHA when answering.\n"
        "- Do not invent facts that are not supported by the context.\n"
        f'- If the context does not contain enough information, reply with exactly: '
        f'"{NOT_COVERED_PHRASE}"\n'
        "- Write in clear prose for a terminal audience.\n\n"
        f"Question:\n{question.strip()}\n\n"
        f"Documentation context:\n{context_md}"
    )


def ask_docs(
    question: str,
    repo: Path,
    *,
    fdd_path: Path | None = None,
    budget: int = DEFAULT_ASK_CONTEXT_CHAR_BUDGET,
) -> str:
    """Answer a question from repo docs and cached commit summaries."""
    chunks = collect_context_chunks(repo, fdd_path=fdd_path)
    selected = trim_context_to_budget(chunks, question, budget)
    context_md = assemble_context_markdown(selected)
    return _complete(
        _ask_prompt(question, context_md),
        HISTORIAN_SYSTEM,
        max_tokens=2048,
        json_mode=False,
    ).strip()
