"""Tests for FDD drift auto-healing."""

from __future__ import annotations

from pathlib import Path

import git
import pytest
from click.testing import CliRunner

from historian.cli import main
from historian.fdd_healing import (
    HealingStats,
    apply_drift_healing,
    extract_section_body,
    replace_fdd_section,
)


def _init_repo(path: Path) -> git.Repo:
    repo = git.Repo.init(path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test Author")
        cfg.set_value("user", "email", "test@example.com")
    return repo


def _sample_fdd() -> str:
    return (
        "# Functional Design Document\n\n"
        "## Overview\n\n"
        "The game uses rock-paper-scissors rules.\n\n"
        "## Game flow\n\n"
        "Players pick a move and see the result.\n"
    )


def test_replace_fdd_section_updates_body_only() -> None:
    original = _sample_fdd()
    updated = replace_fdd_section(
        original,
        "Game flow",
        "Players pick a move, confirm, and see animated results.",
    )

    assert "animated results" in updated
    assert "rock-paper-scissors" in updated
    assert extract_section_body(updated, "Game flow") == (
        "Players pick a move, confirm, and see animated results."
    )


def test_editor_mode_applies_green_and_proposes_yellow(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    docs = Path(repo.working_dir) / "docs"
    docs.mkdir()
    fdd_path = docs / "FDD.md"
    fdd_path.write_text(_sample_fdd(), encoding="utf-8")

    drift_results = [
        {
            "heading": "Overview",
            "status": "green",
            "reason": "Minor wording update.",
            "evidence_commits": [],
            "proposed_text": "The game implements classic rock-paper-scissors rules.",
        },
        {
            "heading": "Game flow",
            "status": "yellow",
            "reason": "Missing round counter detail.",
            "evidence_commits": ["abc1234"],
            "proposed_text": "Players pick a move, play multiple rounds, and see the result.",
        },
        {
            "heading": "Auth",
            "status": "red",
            "reason": "Contradicted by removal of login.",
            "evidence_commits": ["def5678"],
            "proposed_text": "Should not be applied.",
        },
    ]

    stats = apply_drift_healing("editor", fdd_path, drift_results, Path(repo.working_dir))

    assert stats == HealingStats(applied=1, proposed=1, escalated=1)
    updated_fdd = fdd_path.read_text(encoding="utf-8")
    assert "classic rock-paper-scissors" in updated_fdd
    assert "multiple rounds" not in updated_fdd

    proposal = docs / "proposals" / "Game_flow.md"
    assert proposal.exists()
    proposal_text = proposal.read_text(encoding="utf-8")
    assert "Current text" in proposal_text
    assert "multiple rounds" in proposal_text
    assert "abc1234" in proposal_text

    backups = list((docs / ".backups").glob("FDD_*.md"))
    assert backups
    assert "rock-paper-scissors rules" in backups[0].read_text(encoding="utf-8")


def test_librarian_mode_applies_green_and_yellow(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    docs = Path(repo.working_dir) / "docs"
    docs.mkdir()
    fdd_path = docs / "FDD.md"
    fdd_path.write_text(_sample_fdd(), encoding="utf-8")

    drift_results = [
        {
            "heading": "Overview",
            "status": "green",
            "reason": "Minor wording update.",
            "evidence_commits": [],
            "proposed_text": "Classic RPS rules apply.",
        },
        {
            "heading": "Game flow",
            "status": "yellow",
            "reason": "Needs round detail.",
            "evidence_commits": ["abc1234"],
            "proposed_text": "Players play best-of-three rounds.",
        },
    ]

    stats = apply_drift_healing("librarian", fdd_path, drift_results, Path(repo.working_dir))

    assert stats == HealingStats(applied=2, proposed=0, escalated=0)
    updated_fdd = fdd_path.read_text(encoding="utf-8")
    assert "Classic RPS rules apply." in updated_fdd
    assert "best-of-three rounds" in updated_fdd
    assert not (docs / "proposals").exists()


def test_observer_mode_writes_nothing_except_counts_red(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    docs = Path(repo.working_dir) / "docs"
    docs.mkdir()
    fdd_path = docs / "FDD.md"
    original = _sample_fdd()
    fdd_path.write_text(original, encoding="utf-8")

    drift_results = [
        {
            "heading": "Overview",
            "status": "green",
            "reason": "Minor wording update.",
            "evidence_commits": [],
            "proposed_text": "Changed overview.",
        },
        {
            "heading": "Game flow",
            "status": "yellow",
            "reason": "Ambiguous.",
            "evidence_commits": [],
            "proposed_text": "Changed flow.",
        },
        {
            "heading": "Auth",
            "status": "red",
            "reason": "Contradiction.",
            "evidence_commits": ["aaa1111"],
            "proposed_text": "",
        },
    ]

    stats = apply_drift_healing("observer", fdd_path, drift_results, Path(repo.working_dir))

    assert stats == HealingStats(applied=0, proposed=0, escalated=1)
    assert fdd_path.read_text(encoding="utf-8") == original
    assert not (docs / "proposals").exists()
    assert not (docs / ".backups").exists()


def test_fact_check_prints_healing_summary_per_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _init_repo(tmp_path)
    docs = Path(repo.working_dir) / "docs"
    docs.mkdir()
    (docs / "FDD.md").write_text(_sample_fdd(), encoding="utf-8")
    (Path(repo.working_dir) / ".historian.yml").write_text("mode: editor\n", encoding="utf-8")

    drift_results = [
        {
            "heading": "Overview",
            "status": "green",
            "reason": "Minor edit.",
            "evidence_commits": [],
            "proposed_text": "Updated overview text.",
        },
        {
            "heading": "Game flow",
            "status": "yellow",
            "reason": "Gap.",
            "evidence_commits": [],
            "proposed_text": "Updated flow text.",
        },
        {
            "heading": "Security",
            "status": "red",
            "reason": "Contradiction.",
            "evidence_commits": ["bad0001"],
            "proposed_text": "",
        },
    ]

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(
        "historian.cli.run_read_pipeline",
        lambda *_args, **_kwargs: (docs / "chapter.md", "# Release\n", []),
    )
    monkeypatch.setattr("historian.cli.check_drift", lambda *_args, **_kwargs: drift_results)

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "fact-check",
            "--repo",
            str(repo.working_dir),
            "--from",
            "HEAD",
            "--to",
            "HEAD",
            "--yes",
        ],
    )

    assert result.exit_code == 1
    assert "Applied 1 fixes, proposed 1, escalated 1." in result.output
    assert (docs / "proposals" / "Game_flow.md").exists()
    assert "Updated overview text." in (docs / "FDD.md").read_text(encoding="utf-8")
