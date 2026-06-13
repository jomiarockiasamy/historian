"""Tests for confidence gating, author answers, and chapter author notes."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import git
import pytest
from click.testing import CliRunner

from historian.ai import (
    _commit_prompt,
    _normalize_commit_summary,
    _release_prompt,
    append_author_answer,
    generate_commit_question,
    set_cache_dir,
)
from historian.cli import main
from historian.github_client import format_scribe_question_comment
from historian.git_extractor import CommitRecord
from historian.renderer import render_chapter


def _commit() -> CommitRecord:
    return CommitRecord(
        sha="548323d123456789012345678901234567890abcd",
        author="Test <test@example.com>",
        date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        message="add round display",
        files_changed=["src/Game.java"],
        diff_text="+roundLabel.setText(...)",
        file_groups={"java": ["src/Game.java"]},
    )


def test_commit_prompt_includes_confidence() -> None:
    prompt = _commit_prompt(_commit())
    assert '"confidence"' in prompt
    assert "ambiguous" in prompt


def test_normalize_commit_summary_includes_confidence() -> None:
    summary = _normalize_commit_summary(
        {
            "headline": "Add round display",
            "meaning": "Shows whose turn it is.",
            "change_type": "feature",
            "risk": "high",
            "confidence": "low",
            "affected_areas": ["ui"],
        },
        _commit(),
    )
    assert summary["confidence"] == "low"
    assert summary["risk"] == "high"


def test_release_prompt_includes_author_answer() -> None:
    prompt = _release_prompt(
        [
            {
                "sha": "548323d123456789012345678901234567890abcd",
                "headline": "Add round display",
                "change_type": "feature",
                "risk": "high",
                "confidence": "low",
                "author_answer": "Testers could not tell whose turn it was.",
                "answered_at": "2026-06-13T00:00:00+00:00",
            }
        ],
        "HEAD~2",
        "HEAD",
        {},
    )
    assert "Author answer" in prompt
    assert "Testers could not tell whose turn it was." in prompt


def test_append_author_answer_updates_cache(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".historian-cache"
    cache_dir.mkdir()
    commit = _commit()
    cache_file = cache_dir / f"{commit.sha}.json"
    cache_file.write_text(
        json.dumps({"sha": commit.sha, "headline": "Add round display"}),
        encoding="utf-8",
    )
    set_cache_dir(cache_dir)

    updated = append_author_answer(
        "548323d",
        "Added round display because testers could not tell whose turn it was",
    )

    assert updated["author_answer"].startswith("Added round display")
    assert updated["answered_at"]
    stored = json.loads(cache_file.read_text(encoding="utf-8"))
    assert stored["author_answer"] == updated["author_answer"]


def test_render_chapter_includes_author_notes(tmp_path: Path) -> None:
    summaries = [
        {
            "sha": "548323d123456789012345678901234567890abcd",
            "headline": "Add round display",
            "change_type": "feature",
            "risk": "high",
            "file_groups": {"java": ["src/Game.java"]},
            "author_answer": "Added round display because testers could not tell whose turn it was",
        }
    ]
    release_md = "# Release\n\nRound display improvements.\n"

    path = render_chapter(release_md, summaries, "HEAD~2", "HEAD", tmp_path)
    content = path.read_text(encoding="utf-8")

    assert "### Author notes" in content
    assert "testers could not tell whose turn it was" in content
    assert "_Author notes: Added round display because testers could not tell whose turn it was_" in content


def test_format_scribe_question_comment() -> None:
    body = format_scribe_question_comment(
        "jomiarockiasamy",
        "Why add round display buttons instead of only updating the label?",
        "548323d",
    )
    assert "@jomiarockiasamy" in body
    assert "historian answer --sha 548323d" in body


def test_generate_commit_question_uses_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "historian.ai._complete",
        lambda *_args, **_kwargs: json.dumps(
            {"question": "Why expose round state in the UI instead of the controller?"}
        ),
    )
    question = generate_commit_question(
        _commit(),
        {"headline": "Add round display", "meaning": "UI update"},
    )
    assert "round state" in question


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


def test_record_posts_question_when_high_risk_and_low_confidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _init_repo(tmp_path)
    (Path(repo.working_dir) / ".historian.yml").write_text("mode: editor\n", encoding="utf-8")

    commit = CommitRecord(
        sha="e" * 40,
        author="Test <t@e.com>",
        date=datetime.now(timezone.utc),
        message="Risky change",
        files_changed=["src/App.java"],
        diff_text="+x",
        file_groups={"java": ["src/App.java"]},
    )

    posted: list[str] = []

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("historian.cli.extract_commit", lambda _repo, _sha: commit)
    monkeypatch.setattr(
        "historian.cli.get_pr_context",
        lambda *_args, **_kwargs: {
            "title": "Risky PR",
            "description": "",
            "review_comments": [],
            "author": "devuser",
        },
    )
    monkeypatch.setattr(
        "historian.cli.summarize_commit",
        lambda *_args, **_kwargs: {
            "headline": "Unclear risky change",
            "meaning": "Hard to interpret.",
            "change_type": "feature",
            "risk": "high",
            "confidence": "low",
            "affected_areas": ["ui"],
        },
    )
    monkeypatch.setattr(
        "historian.cli.generate_commit_question",
        lambda *_args, **_kwargs: "What user problem does this risky UI change solve?",
    )
    monkeypatch.setattr(
        "historian.cli.post_pr_comment",
        lambda _slug, _number, body: posted.append(body),
    )
    monkeypatch.setattr("historian.cli.check_drift", lambda *_args, **_kwargs: [])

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
            "3",
            "--repo-slug",
            "acme/widget",
        ],
    )

    assert result.exit_code == 0
    assert len(posted) == 2
    assert "📜 **Scribe** — recorded this change" in posted[0]
    assert "question for @devuser" in posted[1]
    assert "What user problem does this risky UI change solve?" in posted[1]


def test_record_skips_question_when_confidence_high(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _init_repo(tmp_path)
    commit = CommitRecord(
        sha="f" * 40,
        author="Test <t@e.com>",
        date=datetime.now(timezone.utc),
        message="Change",
        files_changed=["app.py"],
        diff_text="+x",
        file_groups={"other": ["app.py"]},
    )

    posted: list[str] = []

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("historian.cli.extract_commit", lambda _repo, _sha: commit)
    monkeypatch.setattr(
        "historian.cli.get_pr_context",
        lambda *_args, **_kwargs: {
            "title": "PR",
            "description": "",
            "review_comments": [],
            "author": "devuser",
        },
    )
    monkeypatch.setattr(
        "historian.cli.summarize_commit",
        lambda *_args, **_kwargs: {
            "headline": "Clear change",
            "meaning": "Obvious.",
            "change_type": "feature",
            "risk": "high",
            "confidence": "high",
            "affected_areas": [],
        },
    )
    monkeypatch.setattr(
        "historian.cli.post_pr_comment",
        lambda _slug, _number, body: posted.append(body),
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
    assert len(posted) == 1


def test_answer_command_stores_text(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    cache_dir = Path(repo.working_dir) / ".historian-cache"
    cache_dir.mkdir()
    sha = "548323d123456789012345678901234567890abcd"
    (cache_dir / f"{sha}.json").write_text(
        json.dumps({"sha": sha, "headline": "Add round display"}),
        encoding="utf-8",
    )

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "answer",
            "--repo",
            str(repo.working_dir),
            "--sha",
            "548323d",
            "--text",
            "Added round display because testers could not tell whose turn it was",
        ],
    )

    assert result.exit_code == 0
    stored = json.loads((cache_dir / f"{sha}.json").read_text(encoding="utf-8"))
    assert "testers could not tell" in stored["author_answer"]
    assert stored["answered_at"]
