"""CLI error-handling tests."""

from __future__ import annotations

from pathlib import Path

import git
import pytest
from click.testing import CliRunner

from historian.cli import main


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
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")

    runner = CliRunner()
    result = runner.invoke(main, ["read", "--repo", str(repo.working_dir), "--from", "HEAD~1"])
    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY" in result.output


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
