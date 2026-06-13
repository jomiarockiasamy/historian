"""Tests for historian estimate command."""

from __future__ import annotations

import json
from pathlib import Path

import git
import pytest
from click.testing import CliRunner

from historian.estimate import estimate_use_case, load_module_summaries
from historian.cli import main
from historian.renderer import render_estimate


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


def _write_docs(repo: Path) -> None:
    docs = repo / "docs"
    (docs / "modules").mkdir(parents=True)
    (docs / "FDD.md").write_text(
        "# Functional Design Document\n\n## src\n\nGame logic.\n",
        encoding="utf-8",
    )
    (docs / "modules" / "src.md").write_text(
        "# Module: src\n\n## Purpose\n\nCore game logic.\n\n"
        "## What it does\n\nManages rounds and scores.\n\n"
        "## Key files\n\n- `src/Game.java`\n",
        encoding="utf-8",
    )


def test_load_module_summaries_reads_key_files(tmp_path: Path) -> None:
    _write_docs(tmp_path)
    modules = load_module_summaries(tmp_path)
    assert len(modules) == 1
    assert modules[0]["module"] == "src"
    assert modules[0]["key_files"] == ["src/Game.java"]


def test_estimate_use_case_parses_json(monkeypatch: pytest.MonkeyPatch) -> None:
    response = json.dumps(
        {
            "affected_modules": [
                {"module": "src", "why": "Stores round state", "confidence": "high"}
            ],
            "affected_fdd_sections": ["src"],
            "likely_file_types": {"java": "GameController and history view"},
            "risks": ["UI complexity"],
            "open_questions": ["Should history persist across sessions?"],
        }
    )
    monkeypatch.setattr("historian.estimate._complete", lambda *_args, **_kwargs: response)

    result = estimate_use_case("Add score history", "# FDD\n", [])

    assert result["affected_modules"][0]["module"] == "src"
    assert result["affected_fdd_sections"] == ["src"]
    assert result["likely_file_types"]["java"] == "GameController and history view"
    assert result["open_questions"][0].startswith("Should history")


def test_render_estimate_writes_expected_sections(tmp_path: Path) -> None:
    estimate = {
        "affected_modules": [
            {"module": "src", "why": "Round history lives in game state", "confidence": "high"}
        ],
        "affected_fdd_sections": ["src"],
        "likely_file_types": {"java": "New history screen classes"},
        "risks": ["State sync with current round"],
        "open_questions": ["How many rounds to retain?"],
    }

    path = render_estimate(
        "Add a score history screen",
        estimate,
        tmp_path,
        slug="score_history",
    )
    content = path.read_text(encoding="utf-8")

    assert path.name == "estimate_score_history.md"
    assert "## Use case" in content
    assert "Add a score history screen" in content
    assert "| Module | Why | Confidence |" in content
    assert "`src`" not in content  # table uses plain module name
    assert "src" in content
    assert "## FDD sections to revisit" in content
    assert "## Likely file types" in content
    assert "## Risks" in content
    assert "## Open questions" in content
    assert "AI-generated estimate for planning purposes only" in content


def test_estimate_missing_fdd_suggests_bootstrap(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "estimate",
            "--repo",
            str(repo.working_dir),
            "--use-case",
            "Add login",
        ],
    )

    assert result.exit_code == 1
    assert "bootstrap" in result.output.lower()


def test_estimate_cli_writes_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo(tmp_path)
    _write_docs(Path(repo.working_dir))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(
        "historian.cli.estimate_use_case",
        lambda *_args, **_kwargs: {
            "affected_modules": [
                {"module": "src", "why": "Needs round history", "confidence": "high"}
            ],
            "affected_fdd_sections": ["src"],
            "likely_file_types": {"java": "GameController"},
            "risks": [],
            "open_questions": [],
        },
    )

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "estimate",
            "--repo",
            str(repo.working_dir),
            "--use-case",
            "Add score history",
        ],
    )

    assert result.exit_code == 0
    estimates = list((Path(repo.working_dir) / "docs" / "estimates").glob("estimate_*.md"))
    assert estimates
