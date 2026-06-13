"""Smoke tests for historian CLI."""

from click.testing import CliRunner

from historian.cli import main


def test_help_shows_commands() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    for command in ("read", "fact-check", "onboard", "bootstrap", "record", "init", "answer", "ask", "digest", "agent", "estimate"):
        assert command in result.output


def test_read_requires_repo() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["read"])
    assert result.exit_code != 0


def test_read_invalid_repo_shows_clear_error() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["read", "--repo", "/path/does/not/exist"])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "does not exist" in result.output
