"""CLI error-handling tests."""

from __future__ import annotations

from pathlib import Path

import git
import pytest
from click.testing import CliRunner

from historian.cli import _resolve_repo_path, main


def _init_repo(path: Path) -> git.Repo:
    repo = git.Repo.init(path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test Author")
        cfg.set_value("user", "email", "test@example.com")
    readme = path / "README.md"
    readme.write_text("# demo\n", encoding="utf-8")
    repo.index.add(["README.md"])
    repo.index.commit("Initial commit")
    return repo


def test_read_missing_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo(tmp_path)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")

    runner = CliRunner()
    result = runner.invoke(main, ["read", "--repo", str(repo.working_dir), "--from", "HEAD~1"])
    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY" in result.output


def test_read_missing_groq_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "")

    runner = CliRunner()
    result = runner.invoke(main, ["read", "--repo", str(repo.working_dir), "--from", "HEAD~1"])
    assert result.exit_code == 1
    assert "GROQ_API_KEY" in result.output


def test_read_invalid_ref(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    runner = CliRunner()
    result = runner.invoke(
        main,
        ["read", "--repo", str(repo.working_dir), "--from", "not-a-ref", "--to", "HEAD"],
    )
    assert result.exit_code == 1
    assert "Could not resolve ref" in result.output


def test_record_caches_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import historian.ai as ai
    from historian.git_extractor import CommitRecord
    from datetime import datetime, timezone

    repo = _init_repo(tmp_path)
    commit = CommitRecord(
        sha="a" * 40,
        author="Test <t@e.com>",
        date=datetime.now(timezone.utc),
        message="Feature work",
        files_changed=["app.py"],
        diff_text="+change",
        file_groups={"other": ["app.py"]},
    )
    monkeypatch.setattr(ai, "CACHE_DIR", tmp_path / ".historian-cache")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(
        "historian.cli.extract_commit",
        lambda _repo, _sha: commit,
    )

    def _fake_summarize(_commit: CommitRecord, **kwargs: object) -> dict:
        cache_dir = tmp_path / ".historian-cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "sha": commit.sha,
            "headline": "Ship feature",
            "meaning": "Does things",
            "change_type": "feature",
            "risk": "low",
            "affected_areas": [],
            "file_groups": commit.file_groups,
        }
        (cache_dir / f"{commit.sha}.json").write_text('{"headline": "Ship feature"}', encoding="utf-8")
        return summary

    monkeypatch.setattr("historian.cli.summarize_commit", _fake_summarize)

    runner = CliRunner()
    result = runner.invoke(
        main,
        ["record", "--repo", str(repo.working_dir), "--sha", commit.sha, "--no-commit"],
    )
    assert result.exit_code == 0
    cache_file = tmp_path / ".historian-cache" / f"{commit.sha}.json"
    assert cache_file.exists()
    assert "Ship feature" in result.output


def test_onboard_writes_start_here(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    docs = Path(repo.working_dir) / "docs"
    (docs / "modules").mkdir(parents=True)
    (docs / "chapters").mkdir(parents=True)
    (docs / "FDD.md").write_text("# Functional Design Document\n\n## Overview\n\nHello.\n", encoding="utf-8")
    (docs / "modules" / "auth.md").write_text("# Module: auth\n", encoding="utf-8")
    (docs / "chapters" / "changes_v1_to_v2.md").write_text("# Chapter\n", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(main, ["onboard", "--repo", str(repo.working_dir)])
    assert result.exit_code == 0
    start_here = docs / "START_HERE.md"
    assert start_here.exists()
    content = start_here.read_text(encoding="utf-8")
    assert "# START HERE" in content
    assert "auth.md" in content
    assert "changes_v1_to_v2.md" in content


def test_resolve_repo_path_relative_to_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    doc = repo / "docs" / "FDD.md"
    doc.parent.mkdir(parents=True)
    doc.write_text("# FDD\n", encoding="utf-8")

    resolved = _resolve_repo_path(Path("docs/FDD.md"), repo)
    assert resolved == doc.resolve()


def test_read_aborts_when_token_budget_exceeded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _init_repo(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("LLM_DAILY_TOKEN_BUDGET", "1")

    monkeypatch.setattr(
        "historian.cli.extract_commits",
        lambda *_args, **_kwargs: [
            __import__("historian.git_extractor", fromlist=["CommitRecord"]).CommitRecord(
                sha="c" * 40,
                author="Test <t@e.com>",
                date=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
                message="Big change",
                files_changed=["src/App.java"],
                diff_text="x" * 5000,
                file_groups={"java": ["src/App.java"]},
                noise=False,
            )
        ],
    )
    monkeypatch.setattr("historian.cli.click.confirm", lambda *args, **kwargs: False)

    runner = CliRunner()
    result = runner.invoke(
        main,
        ["read", "--repo", str(repo.working_dir), "--from", "HEAD", "--to", "HEAD"],
    )
    assert result.exit_code == 1
    assert "LLM_DAILY_TOKEN_BUDGET" in result.output


def test_read_skips_token_prompt_with_yes_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _init_repo(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("LLM_DAILY_TOKEN_BUDGET", "1")

    monkeypatch.setattr(
        "historian.cli.extract_commits",
        lambda *_args, **_kwargs: [
            __import__("historian.git_extractor", fromlist=["CommitRecord"]).CommitRecord(
                sha="d" * 40,
                author="Test <t@e.com>",
                date=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
                message="Big change",
                files_changed=["src/App.java"],
                diff_text="x" * 5000,
                file_groups={"java": ["src/App.java"]},
                noise=False,
            )
        ],
    )
    monkeypatch.setattr(
        "historian.cli.run_read_pipeline",
        lambda *args, **kwargs: (
            tmp_path / "docs" / "chapters" / "changes.md",
            "# Release",
            [],
        ),
    )

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "read",
            "--repo",
            str(repo.working_dir),
            "--from",
            "HEAD",
            "--to",
            "HEAD",
            "--yes",
        ],
    )
    assert result.exit_code == 0
