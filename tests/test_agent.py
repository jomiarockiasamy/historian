"""Tests for historian agent dispatch and status reporting."""

from __future__ import annotations

import json
import re
from pathlib import Path

import git
import pytest
from click.testing import CliRunner

from historian.agent import (
    AgentContext,
    AgentMode,
    detect_agent_context,
    resolve_previous_tag,
    run_agent,
)
from historian.agent_config import AgentConfig
from historian.ai import DailyQuotaExceededError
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


def test_detect_agent_context_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    ctx = detect_agent_context()
    assert ctx.ci_mode == AgentMode.LOCAL


def test_detect_agent_context_merged_pr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    event = {
        "pull_request": {
            "merged": True,
            "number": 42,
            "merge_commit_sha": "abc123456789012345678901234567890abcd12",
        }
    }
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event), encoding="utf-8")

    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_REPOSITORY", "acme/widget")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))

    ctx = detect_agent_context()
    assert ctx.ci_mode == AgentMode.PR_MERGE
    assert ctx.repo_slug == "acme/widget"
    assert ctx.pr_number == 42
    assert ctx.merge_commit_sha == "abc123456789012345678901234567890abcd12"


def test_detect_agent_context_tag_push(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REF", "refs/tags/v1.2.0")
    monkeypatch.setenv("GITHUB_REF_NAME", "v1.2.0")

    ctx = detect_agent_context()
    assert ctx.ci_mode == AgentMode.TAG_PUSH
    assert ctx.tag == "v1.2.0"


def test_run_agent_local_prints_status(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    docs = tmp_path / "docs" / "chapters"
    docs.mkdir(parents=True)
    (docs / "release.md").write_text("# Release\n", encoding="utf-8")
    (tmp_path / "docs" / "drift_report.md").write_text(
        "| Section | Status | Reason | Evidence commits |\n"
        "| --- | --- | --- | --- |\n"
        "| Auth | 🟢 | ok | — |\n",
        encoding="utf-8",
    )
    cache = tmp_path / ".historian-cache"
    cache.mkdir()
    sha = "a" * 40
    (cache / f"{sha}.json").write_text(
        json.dumps(
            {
                "sha": sha,
                "risk": "high",
                "confidence": "low",
                "headline": "Unclear change",
            }
        ),
        encoding="utf-8",
    )

    from io import StringIO

    from rich.console import Console

    buffer = StringIO()
    test_console = Console(file=buffer, force_terminal=True, width=120)
    import historian.agent as agent_module

    original = agent_module.console
    agent_module.console = test_console
    try:
        run_agent(tmp_path, AgentConfig(mode="editor"), AgentContext(ci_mode=AgentMode.LOCAL))
    finally:
        agent_module.console = original

    output = buffer.getvalue()
    assert "Historian agent status" in output
    assert "editor" in output
    assert "Unanswered questions: 1" in output
    assert "Quota:" in output


def test_run_agent_pr_merge_quota_exits_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _init_repo(tmp_path)

    def raise_quota(*_args: object, **_kwargs: object) -> None:
        raise DailyQuotaExceededError(2)

    monkeypatch.setattr("historian.agent.run_record_agent", raise_quota)

    from io import StringIO

    from rich.console import Console

    buffer = StringIO()
    test_console = Console(file=buffer, force_terminal=True, width=120)
    import historian.agent as agent_module

    original = agent_module.console
    agent_module.console = test_console
    try:
        run_agent(
            tmp_path,
            AgentConfig(mode="editor"),
            AgentContext(
                ci_mode=AgentMode.PR_MERGE,
                repo_slug="acme/widget",
                pr_number=7,
                merge_commit_sha="abc123456789012345678901234567890abcd12",
            ),
        )
    finally:
        agent_module.console = original

    output = re.sub(r"\s+", " ", buffer.getvalue())
    assert "daily token quota reached" in output
    assert "next release run instead" in output


def test_run_agent_tag_push_quota_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _init_repo(tmp_path)
    cache = tmp_path / ".historian-cache"
    cache.mkdir()
    (cache / ("a" * 40 + ".json")).write_text("{}", encoding="utf-8")
    (cache / ("b" * 40 + ".json")).write_text("{}", encoding="utf-8")

    def raise_quota(*_args: object, **_kwargs: object) -> None:
        raise DailyQuotaExceededError(2)

    monkeypatch.setattr("historian.agent.resolve_previous_tag", lambda *_a, **_k: "v1.0.0")
    monkeypatch.setattr("historian.agent.run_release_agent", raise_quota)

    with pytest.raises(SystemExit) as exc_info:
        run_agent(
            tmp_path,
            AgentConfig(mode="editor"),
            AgentContext(ci_mode=AgentMode.TAG_PUSH, tag="v1.2.0"),
        )
    assert exc_info.value.code == 1


def test_agent_cli_pr_merge_quota_exits_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _init_repo(tmp_path)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_REPOSITORY", "acme/widget")
    event = {
        "pull_request": {
            "merged": True,
            "number": 3,
            "merge_commit_sha": "abc123456789012345678901234567890abcd12",
        }
    }
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event), encoding="utf-8")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def raise_quota(*_args: object, **_kwargs: object) -> None:
        raise DailyQuotaExceededError(0)

    monkeypatch.setattr("historian.agent.run_record_agent", raise_quota)

    runner = CliRunner()
    result = runner.invoke(main, ["agent", "--repo", str(tmp_path)])

    assert result.exit_code == 0
    output = re.sub(r"\s+", " ", result.output)
    assert "daily token quota reached" in output
    assert "next release run instead" in output


def test_agent_cli_tag_push_quota_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _init_repo(tmp_path)
    cache = tmp_path / ".historian-cache"
    cache.mkdir()
    (cache / ("c" * 40 + ".json")).write_text("{}", encoding="utf-8")

    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REF", "refs/tags/v1.2.0")
    monkeypatch.setenv("GITHUB_REF_NAME", "v1.2.0")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def raise_quota(*_args: object, **_kwargs: object) -> None:
        raise DailyQuotaExceededError(1)

    monkeypatch.setattr("historian.agent.resolve_previous_tag", lambda *_a, **_k: "v1.0.0")
    monkeypatch.setattr("historian.agent.run_release_agent", raise_quota)

    runner = CliRunner()
    result = runner.invoke(main, ["agent", "--repo", str(tmp_path)])

    assert result.exit_code == 1
    assert "1 commit(s) already cached" in result.output
    assert "re-run this job later to resume from cache" in result.output


def test_run_agent_dispatches_record_on_pr_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _init_repo(tmp_path)
    calls: list[str] = []

    monkeypatch.setattr(
        "historian.agent.run_record_agent",
        lambda *_args, **_kwargs: calls.append("record"),
    )

    run_agent(
        tmp_path,
        AgentConfig(mode="editor"),
        AgentContext(
            ci_mode=AgentMode.PR_MERGE,
            repo_slug="acme/widget",
            pr_number=7,
            merge_commit_sha="abc123456789012345678901234567890abcd12",
        ),
    )
    assert calls == ["record"]


def test_run_agent_dispatches_release_on_tag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _init_repo(tmp_path)
    calls: list[str] = []

    monkeypatch.setattr(
        "historian.agent.resolve_previous_tag",
        lambda *_args, **_kwargs: "v1.0.0",
    )
    monkeypatch.setattr(
        "historian.agent.run_release_agent",
        lambda *_args, **_kwargs: calls.append("release"),
    )

    run_agent(
        tmp_path,
        AgentConfig(mode="editor"),
        AgentContext(ci_mode=AgentMode.TAG_PUSH, tag="v1.2.0"),
    )
    assert calls == ["release"]


def test_agent_cli_local_status(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    (tmp_path / "docs" / "chapters").mkdir(parents=True)
    (tmp_path / "docs" / "chapters" / "x.md").write_text("# X\n", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(main, ["agent", "--repo", str(tmp_path)])

    assert result.exit_code == 0
    assert "Historian agent status" in result.output


def test_resolve_previous_tag_falls_back_to_root(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    root = resolve_previous_tag(Path(repo.working_dir), "v9.9.9")
    assert len(root) >= 7
