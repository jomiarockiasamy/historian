"""Tests for historian.ai with mocked LLM providers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from historian.ai import (
    DailyQuotaExceededError,
    _complete,
    _is_daily_quota_error,
    _parse_json_response,
    _reset_clients_for_tests,
    _strip_json_fences,
    check_drift,
    summarize_commit,
)
from historian.config import get_llm_max_concurrent, get_llm_model, get_llm_provider
from historian.git_extractor import CommitRecord


def _commit(sha: str = "abc123def456", message: str = "Add login flow") -> CommitRecord:
    return CommitRecord(
        sha=sha,
        author="Test <test@example.com>",
        date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        message=message,
        files_changed=["src/App.java"],
        diff_text="--- a/src/App.java\n+++ b/src/App.java\n@@ -1 +1 @@\n+login();",
        file_groups={"java": ["src/App.java"]},
    )


@pytest.fixture(autouse=True)
def reset_clients() -> None:
    _reset_clients_for_tests()


@pytest.fixture
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import historian.ai as ai

    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(ai, "CACHE_DIR", cache_dir)
    return cache_dir


def test_strip_json_fences() -> None:
    raw = '```json\n{"headline": "Ship feature"}\n```'
    assert _parse_json_response(raw)["headline"] == "Ship feature"
    assert _strip_json_fences(raw) == '{"headline": "Ship feature"}'


def test_summarize_commit_retries_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    isolated_cache: Path,
) -> None:
    valid = json.dumps(
        {
            "headline": "Add login flow",
            "meaning": "Users can authenticate.",
            "change_type": "feature",
            "risk": "medium",
            "affected_areas": ["auth"],
        }
    )
    responses = ["not-json", valid]

    def fake_complete(
        prompt: str,
        system: str = "",
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        del prompt, system, max_tokens, json_mode
        return responses.pop(0)

    monkeypatch.setattr("historian.ai._complete", fake_complete)

    result = summarize_commit(_commit())

    assert result["headline"] == "Add login flow"
    assert result["change_type"] == "feature"
    assert len(responses) == 0
    assert (isolated_cache / "abc123def456.json").exists()


def test_summarize_commit_fallback_on_parse_failure(
    monkeypatch: pytest.MonkeyPatch,
    isolated_cache: Path,
) -> None:
    monkeypatch.setattr(
        "historian.ai._complete",
        lambda prompt, system="", max_tokens=1024, json_mode=False: "still-not-json",
    )

    result = summarize_commit(_commit(message="Fix checkout bug"))

    assert result["headline"] == "Fix checkout bug"
    assert result["change_type"] == "other"
    assert result["risk"] == "low"


def test_summarize_commit_cache_hit_skips_api(
    monkeypatch: pytest.MonkeyPatch,
    isolated_cache: Path,
) -> None:
    cached = {
        "sha": "abc123def456",
        "headline": "Cached headline",
        "meaning": "Cached meaning",
        "change_type": "fix",
        "risk": "low",
        "affected_areas": ["billing"],
        "file_groups": {"java": ["src/App.java"]},
    }
    isolated_cache.mkdir(parents=True, exist_ok=True)
    (isolated_cache / "abc123def456.json").write_text(json.dumps(cached), encoding="utf-8")

    calls = 0

    def fake_complete(
        prompt: str,
        system: str = "",
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        del prompt, system, max_tokens, json_mode
        nonlocal calls
        calls += 1
        return '{"headline": "Should not be used"}'

    monkeypatch.setattr("historian.ai._complete", fake_complete)

    result = summarize_commit(_commit())

    assert result["headline"] == "Cached headline"
    assert calls == 0


def test_summarize_commit_no_cache_refetches(
    monkeypatch: pytest.MonkeyPatch,
    isolated_cache: Path,
) -> None:
    from typing import Any

    commit = _commit()
    isolated_cache.mkdir(parents=True, exist_ok=True)
    (isolated_cache / f"{commit.sha}.json").write_text(
        json.dumps({"headline": "Cached headline", "sha": commit.sha}),
        encoding="utf-8",
    )
    calls = {"count": 0}

    def fake_fetch(target: CommitRecord) -> dict[str, Any]:
        calls["count"] += 1
        assert target.sha == commit.sha
        return {
            "sha": commit.sha,
            "date": "2024-01-01",
            "headline": "Fresh headline",
            "meaning": "Fresh meaning",
            "change_type": "feature",
            "risk": "low",
            "affected_areas": [],
            "file_groups": target.file_groups,
        }

    monkeypatch.setattr("historian.ai._fetch_commit_summary", fake_fetch)
    result = summarize_commit(commit, use_cache=False)
    assert calls["count"] == 1
    assert result["headline"] == "Fresh headline"


def test_complete_routes_to_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    called: dict[str, object] = {}

    def fake_anthropic(
        prompt: str,
        system: str,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        called["provider"] = "anthropic"
        called["json_mode"] = json_mode
        return "anthropic-response"

    monkeypatch.setattr("historian.ai._complete_anthropic_sync", fake_anthropic)
    monkeypatch.setattr(
        "historian.ai._complete_groq_sync",
        lambda *args: (_ for _ in ()).throw(AssertionError("groq should not be called")),
    )

    assert _complete("hello", "system-msg", json_mode=True) == "anthropic-response"
    assert called["provider"] == "anthropic"
    assert called["json_mode"] is True


def test_complete_routes_to_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    called: dict[str, object] = {}

    def fake_groq(
        prompt: str,
        system: str,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        called["provider"] = "groq"
        called["json_mode"] = json_mode
        return "groq-response"

    monkeypatch.setattr("historian.ai._complete_groq_sync", fake_groq)
    monkeypatch.setattr(
        "historian.ai._complete_anthropic_sync",
        lambda *args: (_ for _ in ()).throw(AssertionError("anthropic should not be called")),
    )

    assert _complete("hello", "system-msg", json_mode=True) == "groq-response"
    assert called["provider"] == "groq"
    assert called["json_mode"] is True


def test_llm_provider_defaults_to_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert get_llm_provider() == "anthropic"


def test_llm_max_concurrent_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MAX_CONCURRENT", "2")
    assert get_llm_max_concurrent() == 2


def test_llm_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "custom-model")
    assert get_llm_model() == "custom-model"


def test_is_daily_quota_error_detects_daily_limit() -> None:
    exc = Exception("Rate limit reached: tokens per day exceeded for this project")
    assert _is_daily_quota_error(exc) is True


def test_daily_quota_error_message() -> None:
    err = DailyQuotaExceededError(3)
    assert "3 commit(s) already cached" in str(err)


def test_complete_raises_daily_quota_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")

    def fake_groq(*args: object, **kwargs: object) -> str:
        raise Exception("tokens per day quota exceeded")

    monkeypatch.setattr("historian.ai._complete_groq_sync", fake_groq)

    with pytest.raises(DailyQuotaExceededError):
        _complete("hello")


def test_check_drift_parses_sections_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    design_doc = (
        "# Functional Design Document\n\n## Overview\n\nHigh-level draft.\n\n"
        "## src\n\nCore game logic.\n"
    )
    release_md = "# Release\n\nAdded round display buttons in commit 548323d."
    response = json.dumps(
        {
            "sections": [
                {
                    "heading": "Overview",
                    "status": "green",
                    "reason": "Release changes do not contradict the overview.",
                    "evidence_commits": [],
                },
                {
                    "heading": "src",
                    "status": "green",
                    "reason": "Game UI changes align with the src module purpose.",
                    "evidence_commits": ["548323d"],
                },
            ]
        }
    )

    monkeypatch.setattr("historian.ai._complete", lambda *args, **kwargs: response)
    results = check_drift(design_doc, release_md)

    assert len(results) == 2
    assert all(item["status"] == "green" for item in results)
    assert results[1]["evidence_commits"] == ["548323d"]
