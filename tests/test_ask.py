"""Tests for historian ask (documentation Q&A)."""

from __future__ import annotations

import json
from pathlib import Path

import git
import pytest
from click.testing import CliRunner

from historian.ask import (
    NOT_COVERED_PHRASE,
    ContextChunk,
    assemble_context_markdown,
    ask_docs,
    collect_context_chunks,
    score_chunk,
    trim_context_to_budget,
)
from historian.cli import main


def _init_repo(path: Path) -> None:
    repo = git.Repo.init(path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test Author")
        cfg.set_value("user", "email", "test@example.com")
    readme = path / "README.md"
    readme.write_text("# demo\n", encoding="utf-8")
    repo.index.add(["README.md"])
    repo.index.commit("Initial commit")


def _write_repo_docs(repo: Path) -> None:
    docs = repo / "docs"
    (docs / "modules").mkdir(parents=True)
    (docs / "chapters").mkdir(parents=True)
    (docs / "FDD.md").write_text("# FDD\n\n## Caching\n\nUses disk cache.\n", encoding="utf-8")
    (docs / "modules" / "cache.md").write_text(
        "# Module: cache\n\nStores summaries in `.historian-cache/`.\n",
        encoding="utf-8",
    )
    (docs / "modules" / "auth.md").write_text(
        "# Module: auth\n\nHandles login sessions.\n",
        encoding="utf-8",
    )
    (docs / "chapters" / "chapter_one.md").write_text("# Chapter one\n", encoding="utf-8")
    (docs / "chapters" / "chapter_two.md").write_text("# Chapter two\n", encoding="utf-8")
    (docs / "chapters" / "chapter_three.md").write_text("# Chapter three\n", encoding="utf-8")
    (docs / "chapters" / "chapter_four.md").write_text("# Chapter four\n", encoding="utf-8")
    cache_dir = repo / ".historian-cache"
    cache_dir.mkdir()
    (cache_dir / "abc123456789012345678901234567890abcd12.json").write_text(
        json.dumps(
            {
                "sha": "abc123456789012345678901234567890abcd12",
                "headline": "Add disk cache for commit summaries",
                "meaning": "Summaries are stored under .historian-cache to avoid repeat LLM calls.",
            }
        ),
        encoding="utf-8",
    )


def test_collect_context_chunks_includes_all_sources(tmp_path: Path) -> None:
    _write_repo_docs(tmp_path)

    chunks = collect_context_chunks(tmp_path)
    sources = {chunk.source for chunk in chunks}

    assert "docs/FDD.md" in sources
    assert "docs/modules/auth.md" in sources
    assert "docs/modules/cache.md" in sources
    assert "docs/chapters/chapter_four.md" in sources
    assert "docs/chapters/chapter_one.md" not in sources
    assert "cache:abc1234" in sources


def test_score_chunk_prefers_keyword_overlap() -> None:
    relevant = ContextChunk(source="docs/modules/cache.md", text="Disk caching stores summaries.")
    irrelevant = ContextChunk(source="docs/modules/auth.md", text="Login sessions and tokens.")

    assert score_chunk("how does caching work?", relevant) > score_chunk(
        "how does caching work?",
        irrelevant,
    )


def test_trim_context_to_budget_keeps_relevant_chunks() -> None:
    chunks = [
        ContextChunk("docs/modules/auth.md", "Authentication and login sessions for users."),
        ContextChunk("docs/modules/cache.md", "Disk caching stores commit summaries on disk."),
        ContextChunk("cache:abc1234", "Add disk cache for commit summaries."),
    ]

    trimmed = trim_context_to_budget(chunks, "how does caching work?", budget=120)
    sources = {chunk.source for chunk in trimmed}

    assert "docs/modules/cache.md" in sources or "cache:abc1234" in sources
    assert "docs/modules/auth.md" not in sources
    assert len(trimmed) < len(chunks)


def test_assemble_context_markdown_lists_sources() -> None:
    md = assemble_context_markdown(
        [ContextChunk(source="docs/FDD.md", text="Overview text")]
    )
    assert "### Source: docs/FDD.md" in md
    assert "Overview text" in md


def test_ask_docs_not_covered_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_repo_docs(tmp_path)

    def fake_complete(prompt: str, *_args: object, **_kwargs: object) -> str:
        assert "how does quantum routing work?" in prompt
        return NOT_COVERED_PHRASE

    monkeypatch.setattr("historian.ask._complete", fake_complete)

    answer = ask_docs("how does quantum routing work?", tmp_path, budget=10_000)
    assert answer == NOT_COVERED_PHRASE


def test_ask_docs_uses_llm_with_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_repo_docs(tmp_path)
    seen: dict[str, str] = {}

    def fake_complete(prompt: str, *_args: object, **_kwargs: object) -> str:
        seen["prompt"] = prompt
        return (
            "Caching stores commit summaries on disk (`abc1234`), "
            "as described in `docs/modules/cache.md`."
        )

    monkeypatch.setattr("historian.ask._complete", fake_complete)

    answer = ask_docs("how does caching work?", tmp_path, budget=10_000)

    assert "abc1234" in answer
    assert "docs/modules/cache.md" in answer
    assert "cache:abc1234" in seen["prompt"]


def test_ask_cli_prints_markdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _init_repo(tmp_path)
    _write_repo_docs(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(
        "historian.cli.ask_docs",
        lambda *_args, **_kwargs: "See `docs/modules/cache.md` and commit `abc1234`.",
    )

    runner = CliRunner()
    result = runner.invoke(
        main,
        ["ask", "--repo", str(tmp_path), "how does caching work?"],
    )

    assert result.exit_code == 0
    assert "docs/modules/cache.md" in result.output
    assert "abc1234" in result.output
