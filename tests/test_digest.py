"""Tests for Slack digest composition and dry-run."""

from __future__ import annotations

import json
from pathlib import Path

import git
import pytest
from click.testing import CliRunner

from historian.digest import (
    CommitHighlight,
    DigestContent,
    DriftCounts,
    HealingCounts,
    compose_digest,
    format_slack_message,
    post_slack_webhook,
    resolve_webhook,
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


def _write_docs(repo: Path) -> None:
    docs = repo / "docs"
    chapters = docs / "chapters"
    chapters.mkdir(parents=True)
    (chapters / "release.md").write_text(
        "# Release v1.2.0\n\n"
        "## Narrative\n\nSummary text.\n\n"
        "## Commits\n\n"
        "| SHA | Type | Risk | Headline |\n"
        "| --- | ---- | ---- | -------- |\n"
        "| `aaa1111` | feature | high | Add checkout validation |\n"
        "| `bbb2222` | fix | medium | Fix rounding bug |\n"
        "| `ccc3333` | docs | low | Update README |\n",
        encoding="utf-8",
    )
    (docs / "drift_report.md").write_text(
        "# Design Drift Report\n\n"
        "| Section | Status | Reason | Evidence commits |\n"
        "| --- | --- | --- | --- |\n"
        "| Auth | 🟢 | ok | — |\n"
        "| Payments | 🟡 | stale | `bbb2222` |\n"
        "| Legacy API | 🔴 | contradiction | `aaa1111` |\n",
        encoding="utf-8",
    )
    (docs / "drift_healing.json").write_text(
        json.dumps({"applied": 1, "proposed": 2, "escalated": 1}),
        encoding="utf-8",
    )


def test_compose_digest_reads_latest_chapter_and_drift(tmp_path: Path) -> None:
    _write_docs(tmp_path)

    content = compose_digest(tmp_path)

    assert content.headline == "Release v1.2.0"
    assert len(content.commits) == 3
    assert content.commits[0].sha == "aaa1111"
    assert content.commits[0].risk == "high"
    assert content.drift == DriftCounts(green=1, yellow=1, red=1)
    assert content.healing == HealingCounts(applied=1, proposed=2, escalated=1)


def test_format_slack_message_includes_sections() -> None:
    message = format_slack_message(
        DigestContent(
            headline="Release v1.2.0",
            commits=[
                CommitHighlight("aaa1111", "high", "Add checkout validation"),
                CommitHighlight("bbb2222", "medium", "Fix rounding bug"),
            ],
            drift=DriftCounts(green=1, yellow=1, red=1),
            healing=HealingCounts(applied=1, proposed=2, escalated=1),
            chapter_path=None,
            drift_report_path=None,
        )
    )

    assert "Historian digest" in message
    assert "Release v1.2.0" in message
    assert "`aaa1111`" in message
    assert "🟢 1" in message
    assert "applied 1, proposed 2, escalated 1" in message


def test_resolve_webhook_prefers_cli_then_env_then_config() -> None:
    assert resolve_webhook("cli-url", "cfg-url", "env-url") == "cli-url"
    assert resolve_webhook(None, "cfg-url", "env-url") == "env-url"
    assert resolve_webhook(None, "cfg-url", None) == "cfg-url"
    assert resolve_webhook(None, "", None) == ""


def test_post_slack_webhook_posts_json(monkeypatch: pytest.MonkeyPatch) -> None:
    posted: dict[str, object] = {}

    class FakeResponse:
        status_code = 200
        text = "ok"

    def fake_post(url: str, **kwargs: object) -> FakeResponse:
        posted["url"] = url
        posted["json"] = kwargs.get("json")
        return FakeResponse()

    monkeypatch.setattr("historian.digest.requests.post", fake_post)
    post_slack_webhook("https://hooks.slack.com/services/test", "hello")

    assert posted["url"] == "https://hooks.slack.com/services/test"
    assert posted["json"] == {"text": "hello"}


def test_digest_dry_run_prints_message(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write_docs(tmp_path)

    runner = CliRunner()
    result = runner.invoke(main, ["digest", "--repo", str(tmp_path), "--dry-run"])

    assert result.exit_code == 0
    assert "Historian digest" in result.output
    assert "Release v1.2.0" in result.output
    assert "`aaa1111`" in result.output
    assert "🟢 1" in result.output
