"""Tests for historian.github_client and Scribe PR comments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import git
import pytest
from click.testing import CliRunner

from historian.github_client import (
    detect_github_actions_pr,
    format_scribe_pr_comment,
    get_pr_context,
    post_pr_comment,
)
from historian.cli import main


def test_format_scribe_pr_comment_basic() -> None:
    summary = {
        "headline": "Add login validation",
        "meaning": "Users must enter a valid email before signing in.",
        "change_type": "feature",
        "risk": "medium",
        "affected_areas": ["auth", "ui"],
    }

    body = format_scribe_pr_comment(summary)

    assert body.count("\n") + 1 <= 6
    assert "📜 **Scribe** — recorded this change" in body
    assert "**Add login validation**" in body
    assert "type: feature" in body
    assert "areas: auth, ui" in body


def test_format_scribe_pr_comment_includes_drift_warning() -> None:
    summary = {
        "headline": "Remove legacy API",
        "meaning": "Deletes deprecated endpoints.",
        "change_type": "refactor",
        "risk": "high",
        "affected_areas": ["api"],
    }

    body = format_scribe_pr_comment(summary, drift_sections=["Authentication"])

    lines = body.splitlines()
    assert len(lines) <= 6
    assert "⚠️ This appears to contradict FDD §Authentication" in body


def test_detect_github_actions_pr_from_event_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    event = {
        "pull_request": {
            "number": 42,
        }
    }
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event), encoding="utf-8")

    monkeypatch.setenv("GITHUB_REPOSITORY", "acme/widget")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))

    repo_slug, pr_number = detect_github_actions_pr()

    assert repo_slug == "acme/widget"
    assert pr_number == 42


def test_detect_github_actions_pr_prefers_explicit_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", "acme/widget")
    monkeypatch.setenv("GITHUB_PR_NUMBER", "7")

    repo_slug, pr_number = detect_github_actions_pr()

    assert repo_slug == "acme/widget"
    assert pr_number == 7


def test_get_pr_context_parses_api_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class FakeResponse:
        def __init__(self, payload: Any, status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code
            self.text = json.dumps(payload)

        def json(self) -> Any:
            return self._payload

    def fake_get(url: str, **kwargs: Any) -> FakeResponse:
        calls.append(url)
        if url.endswith("/pulls/9"):
            return FakeResponse(
                {
                    "title": "Add checkout",
                    "body": "Improves checkout flow.",
                    "user": {"login": "devuser"},
                }
            )
        if url.endswith("/issues/9/comments"):
            return FakeResponse([{"body": "Looks good overall."}])
        if url.endswith("/pulls/9/comments"):
            return FakeResponse([{"body": "Please add tests."}])
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setattr("historian.github_client.requests.get", fake_get)

    context = get_pr_context("acme/widget", 9)

    assert context["title"] == "Add checkout"
    assert "checkout flow" in context["description"]
    assert "Looks good overall." in context["review_comments"]
    assert "Please add tests." in context["review_comments"]
    assert context["author"] == "devuser"
    assert any("/pulls/9" in url for url in calls)


def test_post_pr_comment_posts_to_issues_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    posted: dict[str, Any] = {}

    class FakeResponse:
        status_code = 201
        text = ""

    def fake_post(url: str, **kwargs: Any) -> FakeResponse:
        posted["url"] = url
        posted["json"] = kwargs.get("json")
        return FakeResponse()

    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setattr("historian.github_client.requests.post", fake_post)

    post_pr_comment("acme/widget", 12, "hello")

    assert posted["url"].endswith("/repos/acme/widget/issues/12/comments")
    assert posted["json"] == {"body": "hello"}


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


def test_record_posts_scribe_comment_with_drift_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timezone

    from historian.git_extractor import CommitRecord

    repo = _init_repo(tmp_path)
    (Path(repo.working_dir) / ".historian.yml").write_text("mode: editor\n", encoding="utf-8")
    (Path(repo.working_dir) / "docs").mkdir()
    (Path(repo.working_dir) / "docs" / "FDD.md").write_text(
        "# FDD\n\n## Authentication\n\nUsers sign in.\n",
        encoding="utf-8",
    )

    commit = CommitRecord(
        sha="e" * 40,
        author="Test <t@e.com>",
        date=datetime.now(timezone.utc),
        message="Remove login",
        files_changed=["src/auth.py"],
        diff_text="-login()",
        file_groups={"other": ["src/auth.py"]},
    )

    posted: dict[str, str] = {}

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("historian.cli.extract_commit", lambda _repo, _sha: commit)
    monkeypatch.setattr(
        "historian.cli.get_pr_context",
        lambda *_args, **_kwargs: {
            "title": "Remove login",
            "description": "Drop legacy auth.",
            "review_comments": [],
        },
    )
    monkeypatch.setattr(
        "historian.cli.summarize_commit",
        lambda *_args, **_kwargs: {
            "headline": "Remove login flow",
            "meaning": "Deletes the login endpoint entirely.",
            "change_type": "refactor",
            "risk": "high",
            "affected_areas": ["auth"],
        },
    )
    monkeypatch.setattr(
        "historian.cli.check_drift",
        lambda *_args, **_kwargs: [
            {"heading": "Authentication", "status": "red", "reason": "contradiction", "evidence_commits": []}
        ],
    )
    monkeypatch.setattr(
        "historian.cli.post_pr_comment",
        lambda slug, number, body: posted.update({"slug": slug, "number": str(number), "body": body}),
    )

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "record",
            "--repo",
            str(repo.working_dir),
            "--sha",
            commit.sha,
            "--no-commit",
            "--pr",
            "5",
            "--repo-slug",
            "acme/widget",
        ],
    )

    assert result.exit_code == 0
    assert posted["slug"] == "acme/widget"
    assert posted["number"] == "5"
    assert "📜 **Scribe**" in posted["body"]
    assert "FDD §Authentication" in posted["body"]


def test_record_skips_drift_in_observer_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timezone

    from historian.git_extractor import CommitRecord

    repo = _init_repo(tmp_path)
    (Path(repo.working_dir) / ".historian.yml").write_text("mode: observer\n", encoding="utf-8")

    commit = CommitRecord(
        sha="f" * 40,
        author="Test <t@e.com>",
        date=datetime.now(timezone.utc),
        message="Change",
        files_changed=["app.py"],
        diff_text="+x",
        file_groups={"other": ["app.py"]},
    )

    posted: dict[str, str] = {}
    drift_called = {"value": False}

    def fake_drift(*_args: object, **_kwargs: object) -> list[dict[str, str]]:
        drift_called["value"] = True
        return []

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("historian.cli.extract_commit", lambda _repo, _sha: commit)
    monkeypatch.setattr(
        "historian.cli.get_pr_context",
        lambda *_args, **_kwargs: {
            "title": "Remove login",
            "description": "Drop legacy auth.",
            "review_comments": [],
        },
    )
    monkeypatch.setattr(
        "historian.cli.summarize_commit",
        lambda *_args, **_kwargs: {
            "headline": "Small change",
            "meaning": "Minor tweak.",
            "change_type": "other",
            "risk": "low",
            "affected_areas": [],
        },
    )
    monkeypatch.setattr("historian.cli.check_drift", fake_drift)
    monkeypatch.setattr(
        "historian.cli.post_pr_comment",
        lambda slug, number, body: posted.update({"body": body}),
    )

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "record",
            "--repo",
            str(repo.working_dir),
            "--sha",
            commit.sha,
            "--no-commit",
            "--pr",
            "1",
            "--repo-slug",
            "acme/widget",
        ],
    )

    assert result.exit_code == 0
    assert drift_called["value"] is False
    assert "FDD §" not in posted.get("body", "")
