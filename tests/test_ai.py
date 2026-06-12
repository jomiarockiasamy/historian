"""Tests for historian.ai with mocked Anthropic client."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from historian.ai import (
    CACHE_DIR,
    _parse_json_response,
    _strip_json_fences,
    summarize_commit,
)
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


class FakeTextBlock:
    type = "text"

    def __init__(self, text: str) -> None:
        self.text = text


class FakeMessages:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls = 0

    def create(self, **kwargs: object) -> SimpleNamespace:
        text = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return SimpleNamespace(content=[FakeTextBlock(text)])


class FakeClient:
    def __init__(self, responses: list[str]) -> None:
        self.messages = FakeMessages(responses)


@pytest.fixture(autouse=True)
def reset_client(monkeypatch: pytest.MonkeyPatch) -> None:
    import historian.ai as ai

    monkeypatch.setattr(ai, "_sync_client", None)
    monkeypatch.setattr(ai, "_async_client", None)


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
    import historian.ai as ai

    valid = json.dumps(
        {
            "headline": "Add login flow",
            "meaning": "Users can authenticate.",
            "change_type": "feature",
            "risk": "medium",
            "affected_areas": ["auth"],
        }
    )
    client = FakeClient(["not-json", valid])
    monkeypatch.setattr(ai, "_get_sync_client", lambda: client)

    result = summarize_commit(_commit())

    assert result["headline"] == "Add login flow"
    assert result["change_type"] == "feature"
    assert client.messages.calls == 2
    assert (isolated_cache / "abc123def456.json").exists()


def test_summarize_commit_fallback_on_parse_failure(
    monkeypatch: pytest.MonkeyPatch,
    isolated_cache: Path,
) -> None:
    import historian.ai as ai

    client = FakeClient(["still-not-json", "also-not-json"])
    monkeypatch.setattr(ai, "_get_sync_client", lambda: client)

    result = summarize_commit(_commit(message="Fix checkout bug"))

    assert result["headline"] == "Fix checkout bug"
    assert result["change_type"] == "other"
    assert result["risk"] == "low"
    assert client.messages.calls == 2


def test_summarize_commit_cache_hit_skips_api(
    monkeypatch: pytest.MonkeyPatch,
    isolated_cache: Path,
) -> None:
    import historian.ai as ai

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

    client = FakeClient(['{"headline": "Should not be used"}'])
    monkeypatch.setattr(ai, "_get_sync_client", lambda: client)

    result = summarize_commit(_commit())

    assert result["headline"] == "Cached headline"
    assert client.messages.calls == 0
