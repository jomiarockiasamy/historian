"""Tests for historian.agent_config."""

from __future__ import annotations

from pathlib import Path

import git
import pytest
from click.testing import CliRunner

from historian.agent_config import (
    CONFIG_FILENAME,
    AgentConfig,
    config_template,
    load_agent_config,
)
from historian.cli import _resolve_fdd_path, _resolve_path_filters, main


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


def test_load_agent_config_defaults_when_missing(tmp_path: Path) -> None:
    config = load_agent_config(tmp_path)

    assert config == AgentConfig()


def test_load_agent_config_parses_yaml(tmp_path: Path) -> None:
    (tmp_path / CONFIG_FILENAME).write_text(
        """
mode: editor
paths:
  - src/main/
  - webapp/
fdd: design/FDD.md
slack_webhook: https://hooks.slack.com/example
""".strip(),
        encoding="utf-8",
    )

    config = load_agent_config(tmp_path)

    assert config.mode == "editor"
    assert config.paths == ["src/main/", "webapp/"]
    assert config.fdd == "design/FDD.md"
    assert config.slack_webhook == "https://hooks.slack.com/example"


def test_load_agent_config_invalid_mode_raises(tmp_path: Path) -> None:
    (tmp_path / CONFIG_FILENAME).write_text("mode: autonomous\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid agent mode 'autonomous'"):
        load_agent_config(tmp_path)


def test_resolve_path_filters_cli_overrides_config() -> None:
    agent = AgentConfig(paths=["src/main/"])

    assert _resolve_path_filters((), agent) == ["src/main/"]
    assert _resolve_path_filters(("src/other/",), agent) == ["src/other/"]


def test_resolve_fdd_path_cli_overrides_config(tmp_path: Path) -> None:
    agent = AgentConfig(fdd="docs/FDD.md")
    repo = tmp_path / "repo"
    repo.mkdir()
    custom = repo / "design" / "custom.md"
    custom.parent.mkdir(parents=True)
    custom.write_text("# Custom FDD\n", encoding="utf-8")

    from_config = _resolve_fdd_path(None, agent, repo)
    from_cli = _resolve_fdd_path(Path("design/custom.md"), agent, repo)

    assert from_config == (repo / "docs" / "FDD.md").resolve()
    assert from_cli == custom.resolve()


def test_init_writes_template(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    runner = CliRunner()

    result = runner.invoke(main, ["init", "--repo", str(repo.working_dir)])

    assert result.exit_code == 0
    config_path = Path(repo.working_dir) / CONFIG_FILENAME
    assert config_path.exists()
    content = config_path.read_text(encoding="utf-8")
    assert "mode: observer" in content
    assert "observer" in result.output
    assert "editor" in result.output
    assert "librarian" in result.output
    assert content == config_template()


def test_init_refuses_overwrite_without_force(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    config_path = Path(repo.working_dir) / CONFIG_FILENAME
    config_path.write_text("mode: observer\n", encoding="utf-8")
    runner = CliRunner()

    result = runner.invoke(main, ["init", "--repo", str(repo.working_dir)])

    assert result.exit_code == 1
    assert "already exists" in result.output


def test_read_uses_config_path_filters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _init_repo(tmp_path)
    (Path(repo.working_dir) / CONFIG_FILENAME).write_text(
        "paths:\n  - src/\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    captured: dict[str, list[str]] = {}

    def fake_pipeline(*args, **kwargs):  # noqa: ANN002, ANN003
        captured["path_filters"] = kwargs.get("path_filters", [])
        chapter = Path(repo.working_dir) / "docs" / "chapters" / "x.md"
        chapter.parent.mkdir(parents=True, exist_ok=True)
        chapter.write_text("# Chapter\n", encoding="utf-8")
        return chapter, "# Release", []

    monkeypatch.setattr("historian.cli.run_read_pipeline", fake_pipeline)

    runner = CliRunner()
    result = runner.invoke(
        main,
        ["read", "--repo", str(repo.working_dir), "--from", "HEAD", "--to", "HEAD"],
    )

    assert result.exit_code == 0
    assert captured["path_filters"] == ["src/"]
